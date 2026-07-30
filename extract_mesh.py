import torch
from scene import Scene
import os
from os import makedirs
from gaussian_renderer import integrate
import random
from tqdm import tqdm
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
import numpy as np
import trimesh
from tetranerf.utils.extension import cpp
from utils.robust_field import StreamingLowerQuantile, camera_frustum_mask
from utils.tetmesh import marching_tetrahedra

@torch.no_grad()
def evaluate_alpha(
    points,
    views,
    gaussians,
    pipeline,
    background,
    kernel_size,
    return_color=False,
    aggregation="hard_min",
    quantile=0.2,
    min_valid_views=2,
    visibility_gate="frustum",
    near=0.02,
    far=1e6,
    report=False,
):
    """Evaluate the GOF field with legacy or robust view aggregation.

    ``hard_min`` deliberately keeps the original update order and strict
    color-selection comparison.  ``quantile`` uses a memory-bounded lower
    empirical quantile over finite observations, optionally gated by each
    camera frustum.  Points with too few gated observations fall back to the
    finite all-view hard minimum.
    """

    if aggregation not in ("hard_min", "quantile"):
        raise ValueError("unknown opacity aggregation: {}".format(aggregation))
    if visibility_gate not in ("none", "frustum"):
        raise ValueError("unknown visibility gate: {}".format(visibility_gate))
    if len(views) == 0:
        raise ValueError("at least one view is required")

    final_alpha = torch.ones(
        (points.shape[0]), dtype=torch.float32, device=points.device
    )
    if return_color:
        final_color = torch.ones(
            (points.shape[0], 3),
            dtype=torch.float32,
            device=points.device,
        )

    if aggregation == "hard_min":
        for view in tqdm(views, desc="Rendering progress"):
            ret = integrate(points, view, gaussians, pipeline, background, kernel_size=kernel_size)
            alpha_integrated = ret["alpha_integrated"]
            if return_color:
                color_integrated = ret["color_integrated"]
                final_color = torch.where((alpha_integrated < final_alpha).reshape(-1, 1), color_integrated, final_color)
            final_alpha = torch.min(final_alpha, alpha_integrated)
    else:
        aggregator = StreamingLowerQuantile(
            max_views=len(views),
            q=quantile,
            min_valid_views=min_valid_views,
        )
        for view in tqdm(views, desc="Rendering progress"):
            ret = integrate(
                points,
                view,
                gaussians,
                pipeline,
                background,
                kernel_size=kernel_size,
            )
            alpha_integrated = ret["alpha_integrated"]
            visibility = None
            if visibility_gate == "frustum":
                visibility = camera_frustum_mask(
                    points, view, near=near, far=far
                )
            color_integrated = (
                ret["color_integrated"] if return_color else None
            )
            aggregator.update(
                alpha_integrated,
                visibility=visibility,
                colors=color_integrated,
            )

        result = aggregator.finalize()
        final_alpha = torch.nan_to_num(
            result.selected, nan=1.0, posinf=1.0, neginf=0.0
        )
        if return_color:
            final_color = torch.nan_to_num(
                result.selected_color,
                nan=1.0,
                posinf=1.0,
                neginf=0.0,
            )
        if report and result.valid_counts.numel() > 0:
            counts = result.valid_counts.float()
            fallback_count = int(result.used_fallback.sum().item())
            print(
                "robust opacity aggregation: q={:g}, valid views "
                "min/median/max={:g}/{:g}/{:g}, fallback={}/{}".format(
                    quantile,
                    counts.min().item(),
                    counts.median().item(),
                    counts.max().item(),
                    fallback_count,
                    counts.numel(),
                )
            )

    field = 1 - final_alpha
    if return_color:
        return field, final_color
    return field


# Backward-compatible alias for external scripts that imported the original
# misspelled helper.
evaluage_alpha = evaluate_alpha


def _mesh_stem(aggregation, quantile):
    if aggregation == "hard_min":
        return "mesh_binary_search"
    quantile_tag = ("{:g}".format(quantile)).replace("-", "m").replace(".", "p")
    return "mesh_quantile_q{}".format(quantile_tag)


@torch.no_grad()
def marching_tetrahedra_with_binary_search(
    model_path,
    name,
    iteration,
    views,
    gaussians,
    pipeline,
    background,
    kernel_size,
    filter_mesh: bool,
    texture_mesh: bool,
    near: float,
    far: float,
    opacity_aggregation="hard_min",
    opacity_quantile=0.2,
    min_valid_views=2,
    visibility_gate="frustum",
):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "fusion")

    makedirs(render_path, exist_ok=True)
    
    # generate tetra points here
    points, points_scale = gaussians.get_tetra_points(views, near, far)
    print(
        f"tetra points after frustum culling: {points.shape[0]} "
        f"(near={near:g}, far={far:g})"
    )
    cells_path = os.path.join(
        render_path,
        f"cells_near_{near:g}_far_{far:g}.pt",
    )
    # Cache topology per depth range: changing near/far changes point indices.
    if os.path.exists(cells_path):
        print(f"load existing cells: {cells_path}")
        cells = torch.load(cells_path)
    else:
        print(f"create cells and save: {cells_path}")
        cells = cpp.triangulate(points)
        torch.save(cells, cells_path)
    
    field_options = {
        "aggregation": opacity_aggregation,
        "quantile": opacity_quantile,
        "min_valid_views": min_valid_views,
        "visibility_gate": visibility_gate,
        "near": near,
        "far": far,
    }
    print(
        "opacity aggregation: mode={}, q={:g}, visibility={}, "
        "min_valid_views={}".format(
            opacity_aggregation,
            opacity_quantile,
            visibility_gate,
            min_valid_views,
        )
    )

    # evaluate alpha
    alpha = evaluate_alpha(
        points,
        views,
        gaussians,
        pipeline,
        background,
        kernel_size,
        report=True,
        **field_options
    )

    vertices = points.cuda()[None]
    tets = cells.cuda().long()

    print(vertices.shape, tets.shape, alpha.shape)
    def alpha_to_sdf(alpha):    
        sdf = alpha - 0.5
        sdf = sdf[None]
        return sdf
    
    sdf = alpha_to_sdf(alpha)
    
    torch.cuda.empty_cache()
    verts_list, scale_list, faces_list, _ = marching_tetrahedra(vertices, tets, sdf, points_scale[None])
    torch.cuda.empty_cache()
    
    end_points, end_sdf = verts_list[0]
    end_scales = scale_list[0]
    
    faces=faces_list[0].cpu().numpy()
    points = (end_points[:, 0, :] + end_points[:, 1, :]) / 2.
        
    left_points = end_points[:, 0, :]
    right_points = end_points[:, 1, :]
    left_sdf = end_sdf[:, 0, :]
    right_sdf = end_sdf[:, 1, :]
    left_scale = end_scales[:, 0, 0]
    right_scale = end_scales[:, 1, 0]
    distance = torch.norm(left_points - right_points, dim=-1)
    scale = left_scale + right_scale
    
    n_binary_steps = 8
    for step in range(n_binary_steps):
        print("binary search in step {}".format(step))
        mid_points = (left_points + right_points) / 2
        alpha = evaluate_alpha(
            mid_points,
            views,
            gaussians,
            pipeline,
            background,
            kernel_size,
            **field_options
        )
        mid_sdf = alpha_to_sdf(alpha).reshape(-1, 1)
        
        ind_low = ((mid_sdf < 0) & (left_sdf < 0)) | ((mid_sdf > 0) & (left_sdf > 0))

        left_sdf[ind_low] = mid_sdf[ind_low]
        right_sdf[~ind_low] = mid_sdf[~ind_low]
        left_points[ind_low.flatten()] = mid_points[ind_low.flatten()]
        right_points[~ind_low.flatten()] = mid_points[~ind_low.flatten()]
    
        points = (left_points + right_points) / 2
        if step not in [7]:
            continue
        
        if texture_mesh:
            _, color = evaluate_alpha(
                points,
                views,
                gaussians,
                pipeline,
                background,
                kernel_size,
                return_color=True,
                **field_options
            )
            vertex_colors=(color.cpu().numpy() * 255).astype(np.uint8)
        else:
            vertex_colors=None
        mesh = trimesh.Trimesh(vertices=points.cpu().numpy(), faces=faces, vertex_colors=vertex_colors, process=False)
        
        # filter
        if filter_mesh:
            mask = (distance <= scale).cpu().numpy()
            face_mask = mask[faces].all(axis=1)
            mesh.update_vertices(mask)
            mesh.update_faces(face_mask)
        
        mesh_filename = "{}_{}.ply".format(
            _mesh_stem(opacity_aggregation, opacity_quantile), step
        )
        mesh_path = os.path.join(render_path, mesh_filename)
        mesh.export(mesh_path)
        print("exported mesh: {}".format(mesh_path))

    # linear interpolation
    # right_sdf *= -1
    # points = (left_points * left_sdf + right_points * right_sdf) / (left_sdf + right_sdf)
    # mesh = trimesh.Trimesh(vertices=points.cpu().numpy(), faces=faces)
    # mesh.export(os.path.join(render_path, f"mesh_binary_search_interp.ply"))
    

def extract_mesh(
    dataset: ModelParams,
    iteration: int,
    pipeline: PipelineParams,
    filter_mesh: bool,
    texture_mesh: bool,
    near: float,
    far: float,
    opacity_aggregation="hard_min",
    opacity_quantile=0.2,
    min_valid_views=2,
    visibility_gate="frustum",
):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
        
        gaussians.load_ply(os.path.join(dataset.model_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        kernel_size = dataset.kernel_size
        
        cams = scene.getTrainCameras()
        marching_tetrahedra_with_binary_search(
            dataset.model_path,
            "test",
            iteration,
            cams,
            gaussians,
            pipeline,
            background,
            kernel_size,
            filter_mesh,
            texture_mesh,
            near,
            far,
            opacity_aggregation=opacity_aggregation,
            opacity_quantile=opacity_quantile,
            min_valid_views=min_valid_views,
            visibility_gate=visibility_gate,
        )

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--filter_mesh", action="store_true")
    parser.add_argument("--texture_mesh", action="store_true")
    parser.add_argument("--near", default=0.02, type=float)
    parser.add_argument("--far", default=1e6, type=float)
    parser.add_argument(
        "--opacity-aggregation",
        choices=("hard_min", "quantile"),
        default="hard_min",
    )
    parser.add_argument("--opacity-quantile", default=0.2, type=float)
    parser.add_argument("--min-valid-views", default=2, type=int)
    parser.add_argument(
        "--visibility-gate",
        choices=("none", "frustum"),
        default="frustum",
    )
    
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)
    
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))
    
    if not 0.0 <= args.opacity_quantile <= 1.0:
        raise ValueError("--opacity-quantile must be in [0, 1]")
    if args.min_valid_views < 1:
        raise ValueError("--min-valid-views must be positive")
    if not args.near < args.far:
        raise ValueError("--near must be smaller than --far")

    extract_mesh(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.filter_mesh,
        args.texture_mesh,
        args.near,
        args.far,
        opacity_aggregation=args.opacity_aggregation,
        opacity_quantile=args.opacity_quantile,
        min_valid_views=args.min_valid_views,
        visibility_gate=args.visibility_gate,
    )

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
from utils.root_refinement import (
    canonical_edge_reverse_mask,
    interpolate_bracket_endpoints,
    refine_root_brackets,
    select_root_brackets,
)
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


def _mesh_stem(aggregation, quantile, root_subdivisions=1):
    if aggregation == "hard_min":
        stem = "mesh_binary_search"
    else:
        quantile_tag = ("{:g}".format(quantile)).replace("-", "m").replace(".", "p")
        stem = "mesh_quantile_q{}".format(quantile_tag)
    if root_subdivisions > 1:
        stem = "{}_sub{}".format(stem, root_subdivisions)
    return stem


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
    root_subdivisions=1,
    binary_steps=8,
):
    if root_subdivisions < 1:
        raise ValueError("root_subdivisions must be positive")
    if binary_steps < 1:
        raise ValueError("binary_steps must be positive")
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
    left_scale = end_scales[:, 0, 0]
    right_scale = end_scales[:, 1, 0]
    distance = torch.norm(end_points[:, 0, :] - end_points[:, 1, :], dim=-1)
    scale = left_scale + right_scale
    root_valid_mask = torch.ones(
        end_points.shape[0], dtype=torch.bool, device=end_points.device
    )

    if end_points.shape[0] == 0:
        points = end_points[:, 0, :]
        print("root refinement skipped: no active tetrahedral edges")
    elif root_subdivisions > 1:
        reverse_edges = canonical_edge_reverse_mask(end_points)
        reverse_shape = (end_points.shape[0], 1, 1)
        edge_points = torch.where(
            reverse_edges.reshape(reverse_shape),
            end_points.flip(1),
            end_points,
        )
        edge_sdf = torch.where(
            reverse_edges.reshape(reverse_shape),
            end_sdf.flip(1),
            end_sdf,
        )
        print(
            "root bracket pre-sampling: {} subdivisions ({} internal samples)".format(
                root_subdivisions, root_subdivisions - 1
            )
        )
        sampled_sdf = [edge_sdf[:, 0, 0]]
        edge_delta = edge_points[:, 1, :] - edge_points[:, 0, :]
        for subdivision in range(1, root_subdivisions):
            fraction = float(subdivision) / float(root_subdivisions)
            sample_points = edge_points[:, 0, :] + fraction * edge_delta
            sample_alpha = evaluate_alpha(
                sample_points,
                views,
                gaussians,
                pipeline,
                background,
                kernel_size,
                **field_options
            )
            sampled_sdf.append(sample_alpha - 0.5)
        sampled_sdf.append(edge_sdf[:, 1, 0])
        sampled_sdf = torch.stack(sampled_sdf, dim=1)

        selection = select_root_brackets(sampled_sdf)
        bracket_points = interpolate_bracket_endpoints(
            edge_points,
            selection.bracket_indices,
            root_subdivisions,
        )
        bracket_sdf = sampled_sdf.gather(1, selection.bracket_indices).unsqueeze(-1)
        left_points = bracket_points[:, 0, :]
        right_points = bracket_points[:, 1, :]
        left_sdf = bracket_sdf[:, 0, :]
        right_sdf = bracket_sdf[:, 1, :]

        def evaluate_signed(sample_points):
            sample_alpha = evaluate_alpha(
                sample_points,
                views,
                gaussians,
                pipeline,
                background,
                kernel_size,
                **field_options
            )
            return sample_alpha - 0.5

        refinement = refine_root_brackets(
            left_points,
            right_points,
            left_sdf,
            right_sdf,
            evaluate_signed,
            binary_steps,
        )
        points = refinement.points
        root_valid_mask = ~(
            refinement.unbracketed | refinement.nonfinite_midpoints
        )

        edge_count = selection.bracket_count.numel()
        multiple_count = int(selection.multiple_brackets.sum().item())
        fallback_count = int(selection.no_bracket.sum().item())
        exact_count = int(refinement.exact_roots.sum().item())
        unbracketed_count = int(refinement.unbracketed.sum().item())
        nonfinite_count = int(refinement.nonfinite_midpoints.sum().item())
        max_brackets = (
            int(selection.bracket_count.max().item()) if edge_count else 0
        )
        print(
            "root bracket diagnostics: multiple={}/{}, fallback={}/{}, "
            "exact={}/{}, unbracketed={}/{}, nonfinite_midpoint={}/{}, "
            "max_candidates={}".format(
                multiple_count,
                edge_count,
                fallback_count,
                edge_count,
                exact_count,
                edge_count,
                unbracketed_count,
                edge_count,
                nonfinite_count,
                edge_count,
                max_brackets,
            )
        )
    else:
        # Keep the original views and in-place bisection path exactly when
        # subdivision is disabled, including its memory footprint.
        left_points = end_points[:, 0, :]
        right_points = end_points[:, 1, :]
        left_sdf = end_sdf[:, 0, :]
        right_sdf = end_sdf[:, 1, :]
        for step in range(binary_steps):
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

    if texture_mesh and points.shape[0] > 0:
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

    # Reject numerically invalid root vertices even when geometric filtering
    # is disabled; otherwise their incident faces would contain pseudo-roots.
    mask = root_valid_mask
    if filter_mesh:
        mask = mask & (distance <= scale)
    if filter_mesh or not bool(root_valid_mask.all().item()):
        mask = mask.cpu().numpy()
        face_mask = mask[faces].all(axis=1)
        mesh.update_vertices(mask)
        mesh.update_faces(face_mask)

    mesh_filename = "{}_{}.ply".format(
        _mesh_stem(
            opacity_aggregation,
            opacity_quantile,
            root_subdivisions,
        ),
        binary_steps - 1,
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
    root_subdivisions=1,
    binary_steps=8,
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
            root_subdivisions=root_subdivisions,
            binary_steps=binary_steps,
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
    parser.add_argument("--root-subdivisions", default=1, type=int)
    parser.add_argument("--binary-steps", default=8, type=int)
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
    if args.root_subdivisions < 1:
        raise ValueError("--root-subdivisions must be positive")
    if args.binary_steps < 1:
        raise ValueError("--binary-steps must be positive")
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
        root_subdivisions=args.root_subdivisions,
        binary_steps=args.binary_steps,
    )

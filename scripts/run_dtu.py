"""Run the DTU training, mesh extraction, TSDF, and evaluation pipeline."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

DEFAULT_SCENES = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
DEFAULT_CHECKPOINTS = [1000, 3000, 5000, 7000, 10000, 15000, 20000, 25000, 30000]


def mesh_filename(
    opacity_aggregation,
    opacity_quantile,
    root_subdivisions=1,
    binary_steps=8,
):
    if opacity_aggregation == "hard_min":
        stem = "mesh_binary_search"
    else:
        quantile_tag = ("{:g}".format(opacity_quantile)).replace("-", "m").replace(".", "p")
        stem = "mesh_quantile_q{}".format(quantile_tag)
    if root_subdivisions > 1:
        stem = "{}_sub{}".format(stem, root_subdivisions)
    return "{}_{}.ply".format(stem, binary_steps - 1)


def evaluation_output_dir(model, iteration, extracted_mesh):
    """Keep evaluator artifacts separate from extraction and legacy TSDF."""

    return (
        Path(model)
        / "test"
        / "ours_{}".format(iteration)
        / "evaluation"
        / Path(extracted_mesh).stem
    )


def build_evaluation_command(
    model,
    iteration,
    extracted_mesh,
    eval_out_dir,
    scan_id,
    python_executable=None,
):
    if python_executable is None:
        python_executable = sys.executable
    return [
        python_executable,
        "evaluate_dtu_mesh.py",
        "-m",
        str(model),
        "--iteration",
        str(iteration),
        "--mesh-path",
        str(extracted_mesh),
        "--eval-out-dir",
        str(eval_out_dir),
        "--scan_id",
        str(scan_id),
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", type=int, default=DEFAULT_SCENES)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--output-dir", default="exp_dtu/release")
    parser.add_argument("--mesh-near", type=float, default=0.2)
    parser.add_argument("--mesh-far", type=float, default=3.0)
    parser.add_argument(
        "--opacity-aggregation",
        choices=("hard_min", "quantile"),
        default="hard_min",
    )
    parser.add_argument("--opacity-quantile", type=float, default=0.2)
    parser.add_argument("--min-valid-views", type=int, default=2)
    parser.add_argument("--root-subdivisions", type=int, default=1)
    parser.add_argument("--binary-steps", type=int, default=8)
    parser.add_argument(
        "--visibility-gate",
        choices=("none", "frustum"),
        default="frustum",
    )
    filter_mesh = parser.add_mutually_exclusive_group()
    filter_mesh.add_argument(
        "--filter-mesh",
        dest="filter_mesh",
        action="store_true",
    )
    filter_mesh.add_argument(
        "--no-filter-mesh",
        dest="filter_mesh",
        action="store_false",
    )
    parser.set_defaults(filter_mesh=True)
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-mesh", action="store_true")
    parser.add_argument("--skip-tsdf", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--checkpoint-iterations",
        nargs="+",
        type=int,
        default=DEFAULT_CHECKPOINTS,
    )
    return parser.parse_args()


def require_path(path: Path, description: str):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def run_step(name, command, gpu, dry_run):
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "4",
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        }
    )
    command_text = " ".join(shlex.quote(str(part)) for part in command)
    print(f"\n[{name}] {command_text}", flush=True)
    if not dry_run:
        subprocess.run(command, check=True, env=env)


def run_scene(gpu, scene, args):
    source = Path(f"DTU_mask/scan{scene}")
    model = Path(args.output_dir) / f"scan{scene}"
    final_point_cloud = model / "point_cloud/iteration_30000/point_cloud.ply"
    extracted_mesh = model / "test/ours_30000/fusion" / mesh_filename(
        args.opacity_aggregation,
        args.opacity_quantile,
        args.root_subdivisions,
        args.binary_steps,
    )
    eval_out_dir = evaluation_output_dir(
        model, 30000, extracted_mesh
    )

    print(f"\nStarting DTU scan{scene} on GPU {gpu}", flush=True)

    if not args.skip_training:
        require_path(source, f"DTU scan{scene} source")
        command = [
            sys.executable,
            "train.py",
            "-s",
            str(source),
            "-m",
            str(model),
            "-r",
            str(args.factor),
            "--use_decoupled_appearance",
            "--lambda_distortion",
            "1000",
            "--checkpoint_iterations",
            *map(str, args.checkpoint_iterations),
        ]
        run_step("train", command, gpu, args.dry_run)
    elif not args.dry_run:
        require_path(final_point_cloud, "trained point cloud")

    if not args.skip_mesh:
        command = [
            sys.executable,
            "extract_mesh.py",
            "-m",
            str(model),
            "--iteration",
            "30000",
            "--near",
            str(args.mesh_near),
            "--far",
            str(args.mesh_far),
            "--opacity-aggregation",
            args.opacity_aggregation,
            "--opacity-quantile",
            str(args.opacity_quantile),
            "--min-valid-views",
            str(args.min_valid_views),
            "--visibility-gate",
            args.visibility_gate,
            "--root-subdivisions",
            str(args.root_subdivisions),
            "--binary-steps",
            str(args.binary_steps),
        ]
        if args.filter_mesh:
            command.append("--filter_mesh")
        run_step("mesh", command, gpu, args.dry_run)
    elif not args.dry_run:
        require_path(extracted_mesh, "extracted mesh")

    if not args.skip_tsdf:
        command = [
            sys.executable,
            "extract_mesh_tsdf.py",
            "-m",
            str(model),
            "--iteration",
            "30000",
        ]
        run_step("tsdf", command, gpu, args.dry_run)

    if not args.skip_evaluation:
        if not args.dry_run:
            require_path(extracted_mesh, "extracted mesh")
        command = build_evaluation_command(
            model=model,
            iteration=30000,
            extracted_mesh=extracted_mesh,
            eval_out_dir=eval_out_dir,
            scan_id=scene,
        )
        run_step("evaluate", command, gpu, args.dry_run)

    print(f"\nFinished DTU scan{scene} on GPU {gpu}", flush=True)


def resolve_gpus(args):
    import GPUtil

    if args.gpus:
        return args.gpus
    available = GPUtil.getAvailable(order="first", limit=10)
    if not available:
        raise RuntimeError(
            "No GPU detected by GPUtil. Under WSL, pass an explicit GPU, e.g. --gpus 0."
        )
    return available


def main():
    args = parse_args()
    if not 0 < args.mesh_near < args.mesh_far:
        raise ValueError("--mesh-near and --mesh-far must satisfy 0 < near < far")
    if not 0.0 <= args.opacity_quantile <= 1.0:
        raise ValueError("--opacity-quantile must be in [0, 1]")
    if args.min_valid_views < 1:
        raise ValueError("--min-valid-views must be positive")
    if args.root_subdivisions < 1:
        raise ValueError("--root-subdivisions must be positive")
    if args.binary_steps < 1:
        raise ValueError("--binary-steps must be positive")
    gpus = resolve_gpus(args)
    if len(gpus) != 1 and len(args.scenes) > 1:
        raise ValueError(
            "This robust runner currently requires one GPU for multi-scene execution."
        )

    for index, scene in enumerate(args.scenes):
        run_scene(gpus[index % len(gpus)], scene, args)

    print("\nAll jobs have been processed.", flush=True)


if __name__ == "__main__":
    main()

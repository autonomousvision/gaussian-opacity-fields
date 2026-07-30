import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import evaluate_dtu_mesh
from scripts import run_dtu


def _option(command, flag):
    return command[command.index(flag) + 1]


class EvaluationPathTest(unittest.TestCase):
    def test_legacy_defaults_are_unchanged(self):
        model = "exp_dtu/release/scan24"
        paths = evaluate_dtu_mesh.resolve_evaluation_paths(model, 30000)

        legacy_dir = "exp_dtu/release/scan24/test/ours_30000/tsdf"
        self.assertEqual(paths.mesh_path, legacy_dir + "/tsdf.ply")
        self.assertEqual(paths.out_dir, legacy_dir)
        self.assertEqual(
            paths.culled_mesh_path, legacy_dir + "/tsdf_culled.ply"
        )
        self.assertEqual(
            paths.aligned_mesh_path, legacy_dir + "/tsdf_aligned.ply"
        )
        self.assertEqual(
            evaluate_dtu_mesh.resolve_scan_id(model), "24"
        )

    def test_custom_mesh_output_scan_and_evaluator_command(self):
        paths = evaluate_dtu_mesh.resolve_evaluation_paths(
            "models/scan24",
            30000,
            mesh_path="artifacts/candidate.obj",
            eval_out_dir="metrics/robust-q02",
        )
        self.assertEqual(paths.mesh_path, "artifacts/candidate.obj")
        self.assertEqual(paths.out_dir, "metrics/robust-q02")
        self.assertEqual(
            paths.culled_mesh_path,
            "metrics/robust-q02/candidate_culled.ply",
        )
        self.assertEqual(
            paths.aligned_mesh_path,
            "metrics/robust-q02/candidate_aligned.ply",
        )
        scan = evaluate_dtu_mesh.resolve_scan_id(
            "models/scan24", scan_id=118
        )
        command = evaluate_dtu_mesh.build_dtu_eval_command(
            paths.aligned_mesh_path,
            scan,
            "DTU/official",
            paths.out_dir,
            python_executable="python-test",
        )
        self.assertEqual(command[:2], ["python-test", "dtu_eval/eval.py"])
        self.assertEqual(_option(command, "--data"), paths.aligned_mesh_path)
        self.assertEqual(_option(command, "--scan"), "118")
        self.assertEqual(_option(command, "--dataset_dir"), "DTU/official")
        self.assertEqual(_option(command, "--vis_out_dir"), paths.out_dir)


class RunnerEvaluationCommandTest(unittest.TestCase):
    def test_run_scene_evaluates_extracted_mesh_in_separate_directory(self):
        args = SimpleNamespace(
            output_dir="exp_dtu/release",
            opacity_aggregation="quantile",
            opacity_quantile=0.2,
            root_subdivisions=2,
            binary_steps=8,
            skip_training=True,
            skip_mesh=True,
            skip_tsdf=True,
            skip_evaluation=False,
            dry_run=True,
        )
        with mock.patch.object(run_dtu, "run_step") as run_step:
            with contextlib.redirect_stdout(io.StringIO()):
                run_dtu.run_scene(gpu=0, scene=24, args=args)

        run_step.assert_called_once()
        name, command, gpu, dry_run = run_step.call_args[0]
        self.assertEqual(name, "evaluate")
        self.assertEqual(gpu, 0)
        self.assertTrue(dry_run)

        model = Path("exp_dtu/release/scan24")
        expected_mesh = (
            model
            / "test/ours_30000/fusion"
            / "mesh_quantile_q0p2_sub2_7.ply"
        )
        expected_out = (
            model
            / "test/ours_30000/evaluation"
            / "mesh_quantile_q0p2_sub2_7"
        )
        self.assertEqual(_option(command, "-m"), str(model))
        self.assertEqual(_option(command, "--mesh-path"), str(expected_mesh))
        self.assertEqual(_option(command, "--eval-out-dir"), str(expected_out))
        self.assertEqual(_option(command, "--scan_id"), "24")
        self.assertNotIn("tsdf.ply", " ".join(command))


if __name__ == "__main__":
    unittest.main()

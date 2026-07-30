import unittest

import torch

import extract_mesh


class _View(object):
    def __init__(self, index):
        self.index = index


class EvaluateAlphaTest(unittest.TestCase):
    def setUp(self):
        self.original_integrate = extract_mesh.integrate
        self.original_frustum = extract_mesh.camera_frustum_mask

    def tearDown(self):
        extract_mesh.integrate = self.original_integrate
        extract_mesh.camera_frustum_mask = self.original_frustum

    def _install_samples(self, values, colors, visibility=None):
        def fake_integrate(
            points,
            view,
            gaussians,
            pipeline,
            background,
            kernel_size,
        ):
            return {
                "alpha_integrated": values[view.index].to(points.device),
                "color_integrated": colors[view.index].to(points.device),
            }

        extract_mesh.integrate = fake_integrate
        if visibility is None:
            def unexpected_frustum(*args, **kwargs):
                raise AssertionError("legacy hard_min must not query frustums")

            extract_mesh.camera_frustum_mask = unexpected_frustum
        else:
            def fake_frustum(points, view, near, far):
                return visibility[view.index].to(points.device)

            extract_mesh.camera_frustum_mask = fake_frustum

    def test_hard_min_preserves_values_and_first_minimum_color(self):
        values = torch.tensor(
            [[0.4, 0.8], [0.2, 0.9], [0.2, 0.5]]
        )
        colors = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
                [[2.0, 0.0, 0.0], [2.0, 0.0, 1.0]],
            ]
        )
        self._install_samples(values, colors)

        field, selected_color = extract_mesh.evaluate_alpha(
            torch.zeros(2, 3),
            [_View(0), _View(1), _View(2)],
            None,
            None,
            None,
            0.1,
            return_color=True,
            aggregation="hard_min",
        )

        torch.testing.assert_close(field, torch.tensor([0.8, 0.5]))
        torch.testing.assert_close(
            selected_color, torch.stack((colors[1, 0], colors[2, 1]))
        )

    def test_quantile_uses_visibility_and_per_point_fallback(self):
        values = torch.tensor(
            [[0.01, 0.7], [0.2, 0.6], [0.3, 0.5], [0.4, 0.4]]
        )
        visibility = torch.tensor(
            [[False, True], [True, False], [True, False], [True, False]]
        )
        colors = torch.zeros(4, 2, 3)
        self._install_samples(values, colors, visibility=visibility)

        field = extract_mesh.evaluate_alpha(
            torch.zeros(2, 3),
            [_View(0), _View(1), _View(2), _View(3)],
            None,
            None,
            None,
            0.1,
            aggregation="quantile",
            quantile=0.5,
            min_valid_views=2,
            visibility_gate="frustum",
        )

        # Point 0 selects the lower median of visible [0.2, 0.3, 0.4].
        # Point 1 has one visible observation and falls back to all-view min.
        torch.testing.assert_close(field, torch.tensor([0.7, 0.6]))


class MeshStemTest(unittest.TestCase):
    def test_default_stems_preserve_existing_names(self):
        self.assertEqual(
            extract_mesh._mesh_stem("hard_min", 0.2),
            "mesh_binary_search",
        )
        self.assertEqual(
            extract_mesh._mesh_stem("quantile", 0.2),
            "mesh_quantile_q0p2",
        )

    def test_subdivision_stem_is_distinct(self):
        self.assertEqual(
            extract_mesh._mesh_stem("quantile", 0.2, 4),
            "mesh_quantile_q0p2_sub4",
        )


if __name__ == "__main__":
    unittest.main()

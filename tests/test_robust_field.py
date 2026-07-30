import math
import unittest

import torch

from utils.robust_field import (
    StreamingLowerQuantile,
    camera_frustum_mask,
    frustum_mask,
    visibility_gated_lower_quantile,
)


def _test_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


def _brute_force(values, visibility, q, min_valid_views):
    values_cpu = values.detach().cpu()
    visibility_cpu = visibility.detach().cpu().to(torch.bool)
    output = torch.empty(values_cpu.shape[1:], dtype=values_cpu.dtype)
    counts = torch.empty(values_cpu.shape[1:], dtype=torch.long)
    fallback = torch.empty(values_cpu.shape[1:], dtype=torch.bool)

    for point_index in range(values_cpu.shape[1]):
        finite_values = []
        valid_values = []
        for view_index in range(values_cpu.shape[0]):
            value = float(values_cpu[view_index, point_index])
            if math.isfinite(value):
                finite_values.append(value)
                if bool(visibility_cpu[view_index, point_index]):
                    valid_values.append(value)
        counts[point_index] = len(valid_values)
        fallback[point_index] = len(valid_values) < min_valid_views
        if len(valid_values) >= min_valid_views:
            valid_values.sort()
            rank = int(math.floor(q * (len(valid_values) - 1)))
            output[point_index] = valid_values[rank]
        elif finite_values:
            output[point_index] = min(finite_values)
        else:
            output[point_index] = float("nan")
    return output, counts, fallback


class _Camera(object):
    def __init__(
        self,
        width,
        height,
        focal_x,
        focal_y,
        znear,
        zfar,
        transform=None,
    ):
        self.image_width = width
        self.image_height = height
        self.focal_x = focal_x
        self.focal_y = focal_y
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = (
            torch.eye(4) if transform is None else transform
        )


class StreamingLowerQuantileTest(unittest.TestCase):
    def assertTensorEqual(self, actual, expected):
        actual_cpu = actual.detach().cpu()
        expected_cpu = expected.detach().cpu()
        self.assertTrue(
            torch.equal(actual_cpu, expected_cpu),
            msg="actual={} expected={}".format(actual_cpu, expected_cpu),
        )

    def test_matches_brute_force_with_per_point_counts(self):
        generator = torch.Generator().manual_seed(1234)
        values_cpu = torch.randn(9, 17, generator=generator)
        visibility_cpu = (
            torch.rand(9, 17, generator=generator) > 0.35
        )
        values_cpu[0, 0] = float("nan")
        values_cpu[1, 3] = float("inf")
        values_cpu[2, 5] = -float("inf")
        visibility_cpu[:, 16] = False
        q = 0.35
        min_valid_views = 2
        expected, expected_counts, expected_fallback = _brute_force(
            values_cpu, visibility_cpu, q, min_valid_views
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                values = values_cpu.to(device)
                visibility = visibility_cpu.to(device)
                aggregator = StreamingLowerQuantile(
                    max_views=values.shape[0],
                    q=q,
                    min_valid_views=min_valid_views,
                )
                for view_index in range(values.shape[0]):
                    aggregator.update(
                        values[view_index], visibility[view_index]
                    )
                result = aggregator.finalize()

                self.assertEqual(aggregator.candidate_capacity, 3)
                self.assertEqual(
                    tuple(aggregator.retained_candidates.shape), (3, 17)
                )
                finite = torch.isfinite(expected)
                self.assertTensorEqual(
                    result.selected.detach().cpu()[finite], expected[finite]
                )
                self.assertTensorEqual(
                    torch.isnan(result.selected.detach().cpu()),
                    torch.isnan(expected),
                )
                self.assertTensorEqual(
                    result.valid_counts, expected_counts
                )
                self.assertTensorEqual(
                    result.used_fallback, expected_fallback
                )

                wrapped = visibility_gated_lower_quantile(
                    values,
                    visibility,
                    q=q,
                    min_valid_views=min_valid_views,
                )
                self.assertTensorEqual(wrapped.selected, result.selected)

    def test_q_zero_is_visibility_gated_hard_min(self):
        values_cpu = torch.tensor(
            [
                [0.5, 5.0],
                [-10.0, 3.0],
                [0.2, 4.0],
                [0.7, 2.0],
            ]
        )
        visibility_cpu = torch.tensor(
            [
                [True, True],
                [False, True],
                [True, True],
                [True, True],
            ]
        )
        for device in _test_devices():
            with self.subTest(device=str(device)):
                aggregator = StreamingLowerQuantile(4, q=0.0)
                for view_index in range(4):
                    aggregator.update(
                        values_cpu[view_index].to(device),
                        visibility_cpu[view_index].to(device),
                    )
                result = aggregator.finalize()
                self.assertEqual(aggregator.candidate_capacity, 1)
                self.assertTensorEqual(
                    result.selected, torch.tensor([0.2, 2.0])
                )
                self.assertTensorEqual(
                    result.used_fallback, torch.tensor([False, False])
                )

    def test_visibility_and_quantile_reject_contaminated_views(self):
        values = torch.tensor(
            [[-100.0], [0.2], [0.3], [0.4], [100.0]]
        )
        visibility = torch.tensor(
            [[False], [True], [True], [True], [True]]
        )
        result = visibility_gated_lower_quantile(
            values, visibility, q=0.5
        )
        self.assertTensorEqual(result.selected, torch.tensor([0.3]))
        self.assertTensorEqual(result.valid_counts, torch.tensor([4]))
        self.assertTensorEqual(
            result.used_fallback, torch.tensor([False])
        )

    def test_fallback_uses_all_finite_views_and_excludes_nonfinite(self):
        values_cpu = torch.tensor(
            [
                [0.9, 5.0, float("inf"), float("nan")],
                [0.2, 4.0, 7.0, float("inf")],
                [0.5, -3.0, float("nan"), -float("inf")],
                [0.4, 2.0, 6.0, float("nan")],
                [0.3, 1.0, 5.0, float("inf")],
            ]
        )
        visibility_cpu = torch.tensor(
            [
                [True, True, False, True],
                [True, True, False, True],
                [True, False, False, True],
                [True, False, False, True],
                [True, False, True, True],
            ]
        )
        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = visibility_gated_lower_quantile(
                    values_cpu.to(device),
                    visibility_cpu.to(device),
                    q=0.5,
                    min_valid_views=3,
                )
                self.assertTensorEqual(
                    result.valid_counts, torch.tensor([5, 2, 1, 0])
                )
                self.assertTensorEqual(
                    result.used_fallback,
                    torch.tensor([False, True, True, True]),
                )
                self.assertTensorEqual(
                    result.selected[:3], torch.tensor([0.4, -3.0, 5.0])
                )
                self.assertTrue(
                    bool(torch.isnan(result.selected[3]).detach().cpu())
                )

    def test_rgb_stays_aligned_for_quantile_and_fallback(self):
        values_cpu = torch.tensor(
            [
                [0.8, 4.0],
                [0.2, 3.0],
                [0.5, 2.0],
                [0.3, 1.0],
            ]
        )
        visibility_cpu = torch.tensor(
            [
                [True, True],
                [True, False],
                [True, False],
                [True, False],
            ]
        )
        colors_cpu = torch.empty(4, 2, 3)
        for view_index in range(4):
            for point_index in range(2):
                colors_cpu[view_index, point_index] = torch.tensor(
                    [
                        float(view_index),
                        float(point_index),
                        float(10 * view_index + point_index),
                    ]
                )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = visibility_gated_lower_quantile(
                    values_cpu.to(device),
                    visibility_cpu.to(device),
                    q=0.75,
                    min_valid_views=2,
                    colors=colors_cpu.to(device),
                )
                self.assertTensorEqual(
                    result.selected, torch.tensor([0.5, 1.0])
                )
                expected_colors = torch.stack(
                    (colors_cpu[2, 0], colors_cpu[3, 1])
                )
                self.assertTensorEqual(
                    result.selected_color, expected_colors
                )
                self.assertTensorEqual(
                    result.used_fallback, torch.tensor([False, True])
                )


class CameraFrustumMaskTest(unittest.TestCase):
    def assertTensorEqual(self, actual, expected):
        self.assertTrue(
            torch.equal(actual.detach().cpu(), expected.detach().cpu()),
            msg="actual={} expected={}".format(actual, expected),
        )

    def test_per_camera_geometry_depth_and_row_vector_transform(self):
        narrow = _Camera(
            width=5,
            height=5,
            focal_x=2.0,
            focal_y=2.0,
            znear=1.0,
            zfar=3.0,
        )
        translated_transform = torch.eye(4)
        translated_transform[3, 0] = -4.0
        wide = _Camera(
            width=20,
            height=10,
            focal_x=6.0,
            focal_y=3.0,
            znear=1.0,
            zfar=5.0,
            transform=translated_transform,
        )
        points_cpu = torch.tensor(
            [
                [4.0, 0.0, 2.0],
                [0.0, 0.0, 0.5],
                [4.0, 0.0, 4.0],
                [0.0, 3.0, 2.0],
                [float("nan"), 0.0, 2.0],
            ]
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                points = points_cpu.to(device)
                narrow.world_view_transform = (
                    narrow.world_view_transform.to(device)
                )
                wide.world_view_transform = (
                    wide.world_view_transform.to(device)
                )
                self.assertTensorEqual(
                    camera_frustum_mask(points, narrow, chunk_size=2),
                    torch.tensor([False, False, False, False, False]),
                )
                self.assertTensorEqual(
                    camera_frustum_mask(points, wide, chunk_size=2),
                    torch.tensor([True, False, True, False, False]),
                )
                self.assertTensorEqual(
                    frustum_mask(
                        points, [narrow, wide], chunk_size=2
                    ),
                    torch.tensor([True, False, True, False, False]),
                )
                self.assertTensorEqual(
                    camera_frustum_mask(
                        points, wide, near=1.0, far=3.0
                    ),
                    torch.tensor([True, False, False, False, False]),
                )


if __name__ == "__main__":
    unittest.main()

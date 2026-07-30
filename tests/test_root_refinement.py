import unittest

import torch

from utils.root_refinement import (
    bracket_indices_to_t,
    canonical_edge_reverse_mask,
    interpolate_bracket_endpoints,
    refine_root_brackets,
    select_root_brackets,
)


def _test_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    return devices


class RootBracketSelectionTest(unittest.TestCase):
    def assertTensorEqual(self, actual, expected):
        actual_cpu = actual.detach().cpu()
        expected_cpu = expected.detach().cpu()
        self.assertTrue(
            torch.equal(actual_cpu, expected_cpu),
            msg="actual={} expected={}".format(actual_cpu, expected_cpu),
        )

    def test_subdivisions_one_preserves_full_edges_or_exact_roots(self):
        values_cpu = torch.tensor(
            [
                [-1.0, 2.0],
                [1.0, 2.0],
                [0.0, 2.0],
                [-3.0, 0.0],
                [0.0, 0.0],
                [float("nan"), 1.0],
                [-float("inf"), float("inf")],
            ]
        )
        expected_indices = torch.tensor(
            [
                [0, 1],
                [0, 1],
                [0, 0],
                [1, 1],
                [0, 0],
                [0, 1],
                [0, 1],
            ]
        )
        expected_counts = torch.tensor([1, 0, 1, 1, 1, 0, 0])
        expected_no_bracket = torch.tensor(
            [False, True, False, False, False, True, True]
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = select_root_brackets(values_cpu.to(device))
                self.assertTensorEqual(
                    result.bracket_indices, expected_indices
                )
                self.assertTensorEqual(
                    result.bracket_count, expected_counts
                )
                self.assertTensorEqual(
                    result.no_bracket, expected_no_bracket
                )
                self.assertTensorEqual(
                    result.multiple_brackets,
                    torch.zeros(values_cpu.shape[0], dtype=torch.bool),
                )

                edge_endpoints = torch.arange(
                    2 * values_cpu.shape[0] * 3,
                    dtype=torch.float32,
                    device=device,
                ).reshape(values_cpu.shape[0], 2, 3)
                refined = interpolate_bracket_endpoints(
                    edge_endpoints,
                    result.bracket_indices,
                    subdivisions=1,
                )
                expected_refined = edge_endpoints.clone()
                expected_refined[2, 1] = edge_endpoints[2, 0]
                expected_refined[3, 0] = edge_endpoints[3, 1]
                expected_refined[4, 1] = edge_endpoints[4, 0]
                self.assertTensorEqual(refined, expected_refined)

    def test_finds_single_finite_adjacent_bracket(self):
        values_cpu = torch.tensor(
            [
                [-3.0, -2.0, -0.5, 1.0, 4.0],
                [4.0, 2.0, 0.0, 3.0, 5.0],
            ]
        )
        expected = torch.tensor([[2, 3], [2, 2]])

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = select_root_brackets(values_cpu.to(device))
                self.assertTensorEqual(result.bracket_indices, expected)
                self.assertTensorEqual(
                    result.bracket_count, torch.tensor([1, 1])
                )
                self.assertTensorEqual(
                    result.multiple_brackets,
                    torch.tensor([False, False]),
                )
                self.assertTensorEqual(
                    result.no_bracket, torch.tensor([False, False])
                )

    def test_multiple_roots_follow_original_linear_root_estimate(self):
        values_cpu = torch.tensor(
            [
                [-1.0, 1.0, -1.0, 3.0],
                [-3.0, 1.0, -1.0, 1.0],
            ]
        )
        expected = torch.tensor([[0, 1], [2, 3]])

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = select_root_brackets(values_cpu.to(device))
                self.assertTensorEqual(result.bracket_indices, expected)
                self.assertTensorEqual(
                    result.bracket_count, torch.tensor([3, 3])
                )
                self.assertTensorEqual(
                    result.multiple_brackets,
                    torch.tensor([True, True]),
                )

    def test_zero_endpoints_and_center_ties_are_deterministic(self):
        values_cpu = torch.tensor(
            [
                [0.0, -1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0, 0.0],
                [-1.0, 1.0, 1.0, -1.0],
                [0.0, 1.0, 1.0, 0.0],
            ]
        )
        expected = torch.tensor(
                [
                    [0, 0],
                    [3, 3],
                    [0, 1],
                    [0, 0],
            ]
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = select_root_brackets(values_cpu.to(device))
                self.assertTensorEqual(result.bracket_indices, expected)
                self.assertTensorEqual(
                    result.multiple_brackets,
                    torch.tensor([True, True, True, True]),
                )
                self.assertTensorEqual(
                    result.no_bracket,
                    torch.tensor([False, False, False, False]),
                )

    def test_nonfinite_samples_are_excluded_and_fallback_is_full_edge(self):
        values_cpu = torch.tensor(
            [
                [float("nan"), -1.0, 1.0, float("nan")],
                [-1.0, float("nan"), float("nan"), 1.0],
                [1.0, 2.0, 3.0, 4.0],
                [
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                ],
                [float("inf"), 0.0, float("nan"), -float("inf")],
            ]
        )
        expected = torch.tensor(
            [
                [1, 2],
                [0, 3],
                [0, 3],
                [0, 3],
                [1, 1],
            ]
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                result = select_root_brackets(values_cpu.to(device))
                self.assertTensorEqual(result.bracket_indices, expected)
                self.assertTensorEqual(
                    result.bracket_count, torch.tensor([1, 0, 0, 0, 1])
                )
                self.assertTensorEqual(
                    result.no_bracket,
                    torch.tensor([False, True, True, True, False]),
                )

    def test_empty_edge_batch_is_supported(self):
        result = select_root_brackets(torch.empty(0, 5))
        self.assertEqual(tuple(result.bracket_indices.shape), (0, 2))
        self.assertEqual(tuple(result.bracket_count.shape), (0,))
        self.assertEqual(tuple(result.multiple_brackets.shape), (0,))
        self.assertEqual(tuple(result.no_bracket.shape), (0,))
        self.assertEqual(tuple(result.exact_root.shape), (0,))

    def test_invalid_signed_values_are_rejected(self):
        with self.assertRaises(TypeError):
            select_root_brackets([[1.0, -1.0]])
        with self.assertRaises(ValueError):
            select_root_brackets(torch.ones(3))
        with self.assertRaises(ValueError):
            select_root_brackets(torch.ones(2, 1))
        with self.assertRaises(TypeError):
            select_root_brackets(torch.ones(2, 3, dtype=torch.long))


class BracketInterpolationTest(unittest.TestCase):
    def assertTensorClose(self, actual, expected):
        self.assertTrue(
            torch.allclose(
                actual.detach().cpu(),
                expected.detach().cpu(),
                rtol=1e-6,
                atol=1e-6,
            ),
            msg="actual={} expected={}".format(
                actual.detach().cpu(), expected.detach().cpu()
            ),
        )

    def test_indices_convert_to_expected_parameters(self):
        indices = torch.tensor([[1, 2], [0, 4]], dtype=torch.long)
        actual = bracket_indices_to_t(
            indices, subdivisions=4, dtype=torch.float64
        )
        expected = torch.tensor(
            [[0.25, 0.5], [0.0, 1.0]], dtype=torch.float64
        )
        self.assertTensorClose(actual, expected)
        self.assertEqual(actual.dtype, torch.float64)

    def test_vector_endpoints_are_interpolated_and_keep_gradients(self):
        endpoints_cpu = torch.tensor(
            [
                [[0.0, 0.0], [8.0, 4.0]],
                [[-4.0, 2.0], [4.0, 10.0]],
            ]
        )
        indices_cpu = torch.tensor([[1, 2], [0, 4]])
        expected = torch.tensor(
            [
                [[2.0, 1.0], [4.0, 2.0]],
                [[-4.0, 2.0], [4.0, 10.0]],
            ]
        )

        for device in _test_devices():
            with self.subTest(device=str(device)):
                endpoints = (
                    endpoints_cpu.to(device).detach().requires_grad_(True)
                )
                actual = interpolate_bracket_endpoints(
                    endpoints,
                    indices_cpu.to(device),
                    subdivisions=4,
                )
                self.assertTensorClose(actual, expected)
                actual.sum().backward()
                self.assertIsNotNone(endpoints.grad)
                self.assertTrue(
                    bool(torch.isfinite(endpoints.grad).all().item())
                )

    def test_scalar_edge_values_are_supported(self):
        endpoints = torch.tensor([[0.0, 8.0], [-2.0, 2.0]])
        indices = torch.tensor([[1, 2], [0, 4]])
        actual = interpolate_bracket_endpoints(
            endpoints, indices, subdivisions=4
        )
        expected = torch.tensor([[2.0, 4.0], [-2.0, 2.0]])
        self.assertTensorClose(actual, expected)

    def test_invalid_brackets_and_endpoints_are_rejected(self):
        endpoints = torch.zeros(2, 2, 3)
        with self.assertRaises(TypeError):
            bracket_indices_to_t(
                torch.tensor([[0.0, 1.0]]), subdivisions=1
            )
        with self.assertRaises(ValueError):
            bracket_indices_to_t(
                torch.tensor([[0, 2]]), subdivisions=1
            )
        with self.assertRaises(ValueError):
            bracket_indices_to_t(
                torch.tensor([[0, 2]]), subdivisions=3
            )
        with self.assertRaises(ValueError):
            interpolate_bracket_endpoints(
                endpoints,
                torch.tensor([[0, 1]]),
                subdivisions=1,
            )
        with self.assertRaises(TypeError):
            interpolate_bracket_endpoints(
                torch.zeros(2, 2, 3, dtype=torch.long),
                torch.tensor([[0, 1], [0, 1]]),
                subdivisions=1,
            )
            with self.assertRaises(ValueError):
                bracket_indices_to_t(
                    torch.tensor([[0, 1]]), subdivisions=0
                )


class CanonicalEdgeOrderTest(unittest.TestCase):
    def test_multi_root_tie_is_invariant_to_edge_direction(self):
        endpoints = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        values = torch.tensor([[-1.0, 1.0, -1.0, 1.0]])

        selected_brackets = []
        for candidate_points, candidate_values in (
            (endpoints, values),
            (endpoints.flip(1), values.flip(1)),
        ):
            reverse = canonical_edge_reverse_mask(candidate_points)
            canonical_points = torch.where(
                reverse.reshape(-1, 1, 1),
                candidate_points.flip(1),
                candidate_points,
            )
            canonical_values = torch.where(
                reverse.reshape(-1, 1),
                candidate_values.flip(1),
                candidate_values,
            )
            selection = select_root_brackets(canonical_values)
            selected_brackets.append(
                interpolate_bracket_endpoints(
                    canonical_points,
                    selection.bracket_indices,
                    subdivisions=3,
                )
            )

        torch.testing.assert_close(selected_brackets[0], selected_brackets[1])


class SafeRootRefinementTest(unittest.TestCase):
    def test_exact_and_unbracketed_edges_do_not_call_field(self):
        left_points = torch.zeros(3, 1)
        right_points = torch.ones(3, 1)
        left_values = torch.tensor([0.0, 1.0, float("nan")])
        right_values = torch.tensor([1.0, 2.0, -1.0])

        def unexpected_field(_):
            raise AssertionError("no edge is eligible for bisection")

        result = refine_root_brackets(
            left_points,
            right_points,
            left_values,
            right_values,
            unexpected_field,
            steps=8,
        )
        torch.testing.assert_close(
            result.points[:, 0], torch.tensor([0.0, 0.5, 0.5])
        )
        self.assertTrue(
            torch.equal(result.exact_roots, torch.tensor([True, False, False]))
        )
        self.assertTrue(
            torch.equal(result.unbracketed, torch.tensor([False, True, True]))
        )

    def test_nonfinite_midpoint_uses_current_secant(self):
        def nonfinite_field(points):
            return torch.full(
                (points.shape[0],),
                float("nan"),
                device=points.device,
            )

        result = refine_root_brackets(
            torch.tensor([[0.0]]),
            torch.tensor([[1.0]]),
            torch.tensor([-0.25]),
            torch.tensor([0.75]),
            nonfinite_field,
            steps=8,
        )
        torch.testing.assert_close(result.points, torch.tensor([[0.25]]))
        self.assertTrue(bool(result.nonfinite_midpoints.item()))
        self.assertFalse(bool(result.unbracketed.item()))

    def test_bisection_root_error_and_exact_midpoint(self):
        quadratic = refine_root_brackets(
            torch.tensor([[0.0]]),
            torch.tensor([[1.0]]),
            torch.tensor([-0.09]),
            torch.tensor([0.91]),
            lambda points: points[:, 0].square() - 0.09,
            steps=14,
        )
        self.assertLess(abs(quadratic.points.item() - 0.3), 1.0 / 16384.0)

        exact = refine_root_brackets(
            torch.tensor([[0.0]]),
            torch.tensor([[1.0]]),
            torch.tensor([-0.5]),
            torch.tensor([0.5]),
            lambda points: points[:, 0] - 0.5,
            steps=8,
        )
        self.assertEqual(exact.points.item(), 0.5)
        self.assertTrue(bool(exact.exact_roots.item()))

    def test_three_root_samples_select_and_preserve_exact_middle_root(self):
        samples = torch.linspace(0.0, 1.0, 5)
        values = (samples - 0.2) * (samples - 0.5) * (samples - 0.8)
        selection = select_root_brackets(values.unsqueeze(0))
        self.assertEqual(selection.bracket_count.item(), 3)
        self.assertTrue(bool(selection.multiple_brackets.item()))
        self.assertTrue(bool(selection.exact_root.item()))

        endpoints = torch.tensor([[[0.0], [1.0]]])
        bracket_points = interpolate_bracket_endpoints(
            endpoints,
            selection.bracket_indices,
            subdivisions=4,
        )
        bracket_values = values.unsqueeze(0).gather(
            1, selection.bracket_indices
        )
        result = refine_root_brackets(
            bracket_points[:, 0],
            bracket_points[:, 1],
            bracket_values[:, 0],
            bracket_values[:, 1],
            lambda points: (points[:, 0] - 0.2)
            * (points[:, 0] - 0.5)
            * (points[:, 0] - 0.8),
            steps=8,
        )
        self.assertEqual(result.points.item(), 0.5)
        self.assertTrue(bool(result.exact_roots.item()))


if __name__ == "__main__":
    unittest.main()

"""Utilities for selecting a single root bracket along sampled edges.

The Marching Tetrahedra topology assigns one surface vertex to each active
edge.  Subdivision can reveal more than one zero crossing on an edge, but the
topology still needs a deterministic single bracket.  This module selects the
crossing whose bracket center is closest to the root predicted by the original
two edge endpoints.
"""

from typing import NamedTuple

import torch


__all__ = [
    "RootBracketSelection",
    "RootRefinementResult",
    "bracket_indices_to_t",
    "canonical_edge_reverse_mask",
    "interpolate_bracket_endpoints",
    "refine_root_brackets",
    "select_root_brackets",
]


class RootBracketSelection(NamedTuple):
    """Selected brackets and per-edge diagnostics.

    Attributes:
        bracket_indices: Long tensor of shape ``[E, 2]``.  A valid finite
            bracket contains adjacent sample indices; an exact sampled root
            uses the repeated index ``[i, i]``.  An edge without a finite root
            candidate deterministically falls back to ``[0, S]``.
        bracket_count: Number of distinct finite root candidates per edge.
            A contiguous run of exact-zero samples counts once.
        multiple_brackets: Boolean mask for edges with more than one candidate.
        no_bracket: Boolean mask for edges that used the full-edge fallback.
        exact_root: Boolean mask for edges whose selected candidate is an
            exact sampled zero.
    """

    bracket_indices: torch.Tensor
    bracket_count: torch.Tensor
    multiple_brackets: torch.Tensor
    no_bracket: torch.Tensor
    exact_root: torch.Tensor


class RootRefinementResult(NamedTuple):
    """Safe bisection output and per-edge failure diagnostics."""

    points: torch.Tensor
    exact_roots: torch.Tensor
    unbracketed: torch.Tensor
    nonfinite_midpoints: torch.Tensor


def _validate_subdivisions(subdivisions):
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, int):
        raise TypeError("subdivisions must be an integer")
    if subdivisions < 1:
        raise ValueError("subdivisions must be at least 1")


def _validate_bracket_indices(bracket_indices, subdivisions):
    _validate_subdivisions(subdivisions)
    if not isinstance(bracket_indices, torch.Tensor):
        raise TypeError("bracket_indices must be a torch.Tensor")
    if bracket_indices.ndim != 2 or bracket_indices.shape[1] != 2:
        raise ValueError("bracket_indices must have shape [E, 2]")
    integer_dtypes = (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    )
    if bracket_indices.dtype not in integer_dtypes:
        raise TypeError("bracket_indices must use an integer dtype")
    if bracket_indices.numel() == 0:
        return

    left = bracket_indices[:, 0]
    right = bracket_indices[:, 1]
    out_of_bounds = (
        (left < 0)
        | (right < 0)
        | (left > subdivisions)
        | (right > subdivisions)
    )
    if bool(torch.any(out_of_bounds).item()):
        raise ValueError("bracket indices must lie in [0, subdivisions]")

    adjacent = right == left + 1
    exact_root = right == left
    full_edge_fallback = (left == 0) & (right == subdivisions)
    if bool(torch.any(~(adjacent | exact_root | full_edge_fallback)).item()):
        raise ValueError(
            "each bracket must be adjacent, an exact [i, i] root, or the "
            "full-edge [0, S] fallback"
        )


def select_root_brackets(signed_values):
    """Select one deterministic zero bracket for each sampled edge.

    Args:
        signed_values: Floating tensor of shape ``[E, S + 1]`` containing
            signed field values sampled at equally spaced parameters from zero
            through one.

    Returns:
        :class:`RootBracketSelection`.

    A segment is a candidate when both of its values are finite and have
    strictly opposite signs.  Finite exact-zero samples are separate
    candidates, so a zero shared by two segments is counted only once.

    When several candidates exist, the selected segment center is closest to
    ``s0 / (s0 - s1)``, the root estimate from the original edge endpoints.
    If that estimate is undefined or non-finite, the edge midpoint is used as
    the deterministic reference.  Ties select the lower segment index.

    When no finite candidate exists, the result falls back to the complete
    sampled edge ``[0, S]``.  The caller must validate that fallback before
    refinement; :func:`refine_root_brackets` does so explicitly.
    """

    if not isinstance(signed_values, torch.Tensor):
        raise TypeError("signed_values must be a torch.Tensor")
    if signed_values.ndim != 2:
        raise ValueError("signed_values must have shape [E, S + 1]")
    if signed_values.shape[1] < 2:
        raise ValueError("signed_values must contain at least two samples")
    if not torch.is_floating_point(signed_values):
        raise TypeError("signed_values must use a floating-point dtype")

    subdivisions = signed_values.shape[1] - 1
    left_values = signed_values[:, :-1]
    right_values = signed_values[:, 1:]

    finite_values = torch.isfinite(signed_values)
    finite_pairs = finite_values[:, :-1] & finite_values[:, 1:]
    strict_crossings = finite_pairs & (
        ((left_values < 0) & (right_values > 0))
        | ((left_values > 0) & (right_values < 0))
    )
    exact_samples = finite_values & (signed_values == 0)
    exact_run_starts = exact_samples.clone()
    exact_run_starts[:, 1:] &= ~exact_samples[:, :-1]

    bracket_count = strict_crossings.sum(dim=1) + exact_run_starts.sum(dim=1)
    no_bracket = bracket_count == 0
    multiple_brackets = bracket_count > 1

    endpoint_left = signed_values[:, 0]
    endpoint_right = signed_values[:, -1]
    denominator = endpoint_left - endpoint_right
    valid_estimate = (
        torch.isfinite(endpoint_left)
        & torch.isfinite(endpoint_right)
        & torch.isfinite(denominator)
        & (denominator != 0)
    )
    safe_denominator = torch.where(
        valid_estimate, denominator, torch.ones_like(denominator)
    )
    linear_estimate = endpoint_left / safe_denominator
    reference_t = torch.where(
        valid_estimate,
        linear_estimate,
        torch.full_like(linear_estimate, 0.5),
    ).clamp(0.0, 1.0)

    segment_indices = torch.arange(
        subdivisions,
        dtype=signed_values.dtype,
        device=signed_values.device,
    )
    segment_centers = (segment_indices + 0.5) / float(subdivisions)
    segment_distances = torch.abs(
        segment_centers.unsqueeze(0) - reference_t.unsqueeze(1)
    )
    segment_distances = torch.where(
        strict_crossings,
        segment_distances,
        torch.full_like(segment_distances, float("inf")),
    )
    selected_segment = torch.argmin(segment_distances, dim=1)
    best_segment_distance = segment_distances.gather(
        1, selected_segment.unsqueeze(1)
    ).squeeze(1)

    sample_parameters = torch.arange(
        subdivisions + 1,
        dtype=signed_values.dtype,
        device=signed_values.device,
    ) / float(subdivisions)
    exact_distances = torch.abs(
        sample_parameters.unsqueeze(0) - reference_t.unsqueeze(1)
    )
    exact_distances = torch.where(
        exact_samples,
        exact_distances,
        torch.full_like(exact_distances, float("inf")),
    )
    selected_exact = torch.argmin(exact_distances, dim=1)
    best_exact_distance = exact_distances.gather(
        1, selected_exact.unsqueeze(1)
    ).squeeze(1)
    choose_exact = best_exact_distance <= best_segment_distance

    selected_left = torch.where(
        choose_exact, selected_exact, selected_segment
    )
    selected_right = torch.where(
        choose_exact, selected_exact, selected_segment + 1
    )

    selected_left = torch.where(
        no_bracket, torch.zeros_like(selected_left), selected_left
    )
    selected_right = torch.where(
        no_bracket,
        torch.full_like(selected_left, subdivisions),
        selected_right,
    )
    bracket_indices = torch.stack((selected_left, selected_right), dim=1)

    return RootBracketSelection(
        bracket_indices=bracket_indices,
        bracket_count=bracket_count,
        multiple_brackets=multiple_brackets,
        no_bracket=no_bracket,
        exact_root=choose_exact & ~no_bracket,
    )


def bracket_indices_to_t(bracket_indices, subdivisions, dtype=None):
    """Convert integer bracket indices to left and right edge parameters.

    Args:
        bracket_indices: Integer tensor of shape ``[E, 2]``.
        subdivisions: Number of equal segments ``S`` along each edge.
        dtype: Optional floating output dtype.  The PyTorch default floating
            dtype is used when omitted.

    Returns:
        Floating tensor of shape ``[E, 2]`` in the closed interval ``[0, 1]``.
    """

    _validate_bracket_indices(bracket_indices, subdivisions)
    if dtype is None:
        dtype = torch.get_default_dtype()
    probe = torch.empty((), dtype=dtype)
    if not torch.is_floating_point(probe):
        raise TypeError("dtype must be a floating-point torch dtype")
    return bracket_indices.to(dtype=dtype) / float(subdivisions)


def interpolate_bracket_endpoints(
    edge_endpoints,
    bracket_indices,
    subdivisions,
):
    """Linearly interpolate original edge endpoints at bracket parameters.

    Args:
        edge_endpoints: Floating tensor with shape ``[E, 2, ...]``.
        bracket_indices: Integer tensor with shape ``[E, 2]``.
        subdivisions: Number of equal segments ``S`` along each edge.

    Returns:
        Tensor with shape ``[E, 2, ...]``.  Index one selects the left/right
        bracket endpoint and all trailing dimensions are preserved.
    """

    if not isinstance(edge_endpoints, torch.Tensor):
        raise TypeError("edge_endpoints must be a torch.Tensor")
    if edge_endpoints.ndim < 2 or edge_endpoints.shape[1] != 2:
        raise ValueError("edge_endpoints must have shape [E, 2, ...]")
    if not torch.is_floating_point(edge_endpoints):
        raise TypeError("edge_endpoints must use a floating-point dtype")
    _validate_bracket_indices(bracket_indices, subdivisions)
    if edge_endpoints.shape[0] != bracket_indices.shape[0]:
        raise ValueError(
            "edge_endpoints and bracket_indices must have the same edge count"
        )
    if edge_endpoints.device != bracket_indices.device:
        raise ValueError(
            "edge_endpoints and bracket_indices must be on the same device"
        )

    parameters = bracket_indices_to_t(
        bracket_indices,
        subdivisions,
        dtype=edge_endpoints.dtype,
    )
    weight_shape = (
        edge_endpoints.shape[0],
        2,
    ) + (1,) * (edge_endpoints.ndim - 2)
    weights = parameters.reshape(weight_shape)
    start = edge_endpoints[:, 0].unsqueeze(1)
    delta = (edge_endpoints[:, 1] - edge_endpoints[:, 0]).unsqueeze(1)
    return start + weights * delta


def canonical_edge_reverse_mask(edge_endpoints):
    """Return the edges whose endpoints are not in lexicographic order.

    Canonicalizing sampled edges before tie-breaking makes an equal-distance
    multi-root choice invariant to the arbitrary orientation emitted by
    Marching Tetrahedra.
    """

    if not isinstance(edge_endpoints, torch.Tensor):
        raise TypeError("edge_endpoints must be a torch.Tensor")
    if edge_endpoints.ndim < 2 or edge_endpoints.shape[1] != 2:
        raise ValueError("edge_endpoints must have shape [E, 2, ...]")
    if not torch.is_floating_point(edge_endpoints):
        raise TypeError("edge_endpoints must use a floating-point dtype")
    if edge_endpoints.shape[0] == 0:
        return torch.zeros(
            0, dtype=torch.bool, device=edge_endpoints.device
        )
    if not bool(torch.isfinite(edge_endpoints).all().item()):
        raise ValueError("edge_endpoints must be finite")

    flattened = edge_endpoints.reshape(edge_endpoints.shape[0], 2, -1)
    reverse = torch.zeros(
        edge_endpoints.shape[0],
        dtype=torch.bool,
        device=edge_endpoints.device,
    )
    undecided = torch.ones_like(reverse)
    for coordinate in range(flattened.shape[2]):
        left = flattened[:, 0, coordinate]
        right = flattened[:, 1, coordinate]
        reverse |= undecided & (left > right)
        undecided &= left == right
    return reverse


def _flatten_edge_values(values, edge_count, name):
    if not isinstance(values, torch.Tensor):
        raise TypeError("{} must be a torch.Tensor".format(name))
    if values.shape == (edge_count,):
        flattened = values
    elif values.shape == (edge_count, 1):
        flattened = values[:, 0]
    else:
        raise ValueError("{} must have shape [E] or [E, 1]".format(name))
    if not torch.is_floating_point(flattened):
        raise TypeError("{} must use a floating-point dtype".format(name))
    return flattened


def _secant_points(left_points, right_points, left_values, right_values):
    denominator = left_values - right_values
    valid = (
        torch.isfinite(left_values)
        & torch.isfinite(right_values)
        & torch.isfinite(denominator)
        & (denominator != 0)
    )
    safe_denominator = torch.where(
        valid, denominator, torch.ones_like(denominator)
    )
    parameters = left_values / safe_denominator
    parameters = torch.where(
        valid, parameters, torch.full_like(parameters, 0.5)
    ).clamp(0.0, 1.0)
    weight_shape = (left_points.shape[0],) + (1,) * (
        left_points.ndim - 1
    )
    weights = parameters.reshape(weight_shape)
    return left_points + weights * (right_points - left_points)


def refine_root_brackets(
    left_points,
    right_points,
    left_values,
    right_values,
    evaluate_signed,
    steps,
):
    """Refine only finite, sign-changing brackets with guarded bisection.

    Exact endpoint roots are returned without evaluating the field.  Edges
    whose endpoints do not form a finite bracket stay at their midpoint and
    are marked ``unbracketed``.  A non-finite midpoint evaluation terminates
    that edge at its current secant estimate instead of silently corrupting
    the bracket.
    """

    if not isinstance(left_points, torch.Tensor) or not isinstance(
        right_points, torch.Tensor
    ):
        raise TypeError("left_points and right_points must be tensors")
    if left_points.shape != right_points.shape or left_points.ndim < 1:
        raise ValueError("left_points and right_points must share shape [E, ...]")
    if not torch.is_floating_point(left_points) or not torch.is_floating_point(
        right_points
    ):
        raise TypeError("root points must use floating-point dtypes")
    if left_points.device != right_points.device:
        raise ValueError("root points must be on the same device")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps < 1:
        raise ValueError("steps must be positive")
    if not callable(evaluate_signed):
        raise TypeError("evaluate_signed must be callable")

    edge_count = left_points.shape[0]
    left_values = _flatten_edge_values(
        left_values, edge_count, "left_values"
    )
    right_values = _flatten_edge_values(
        right_values, edge_count, "right_values"
    )
    if left_values.device != left_points.device or right_values.device != left_points.device:
        raise ValueError("root points and values must be on the same device")

    left_points = left_points.clone()
    right_points = right_points.clone()
    left_values = left_values.clone()
    right_values = right_values.clone()
    points = (left_points + right_points) / 2

    finite_endpoints = torch.isfinite(left_values) & torch.isfinite(right_values)
    left_exact = finite_endpoints & (left_values == 0)
    right_exact = finite_endpoints & (right_values == 0)
    exact_roots = left_exact | right_exact
    right_only = right_exact & ~left_exact
    points[left_exact] = left_points[left_exact]
    points[right_only] = right_points[right_only]

    sign_change = finite_endpoints & (
        ((left_values < 0) & (right_values > 0))
        | ((left_values > 0) & (right_values < 0))
    )
    active = sign_change & ~exact_roots
    unbracketed = ~(sign_change | exact_roots)
    nonfinite_midpoints = torch.zeros_like(active)

    for _ in range(steps):
        if not bool(active.any().item()):
            break

        active_indices = torch.nonzero(active, as_tuple=False).flatten()
        mid_points = (
            left_points[active_indices] + right_points[active_indices]
        ) / 2
        mid_values = evaluate_signed(mid_points)
        mid_values = _flatten_edge_values(
            mid_values, active_indices.numel(), "evaluate_signed output"
        )
        if mid_values.device != left_points.device:
            raise ValueError("evaluate_signed output must stay on the input device")

        finite_midpoints = torch.isfinite(mid_values)
        if bool((~finite_midpoints).any().item()):
            failed_indices = active_indices[~finite_midpoints]
            points[failed_indices] = _secant_points(
                left_points[failed_indices],
                right_points[failed_indices],
                left_values[failed_indices],
                right_values[failed_indices],
            )
            nonfinite_midpoints[failed_indices] = True
            active[failed_indices] = False

        exact_midpoints = finite_midpoints & (mid_values == 0)
        if bool(exact_midpoints.any().item()):
            resolved_indices = active_indices[exact_midpoints]
            points[resolved_indices] = mid_points[exact_midpoints]
            exact_roots[resolved_indices] = True
            active[resolved_indices] = False

        refinable = finite_midpoints & ~exact_midpoints
        if not bool(refinable.any().item()):
            continue
        refinable_indices = active_indices[refinable]
        refinable_points = mid_points[refinable]
        refinable_values = mid_values[refinable]
        same_as_left = (
            ((refinable_values < 0) & (left_values[refinable_indices] < 0))
            | ((refinable_values > 0) & (left_values[refinable_indices] > 0))
        )
        update_left = refinable_indices[same_as_left]
        update_right = refinable_indices[~same_as_left]
        left_points[update_left] = refinable_points[same_as_left]
        left_values[update_left] = refinable_values[same_as_left]
        right_points[update_right] = refinable_points[~same_as_left]
        right_values[update_right] = refinable_values[~same_as_left]
        points[refinable_indices] = (
            left_points[refinable_indices] + right_points[refinable_indices]
        ) / 2

    return RootRefinementResult(
        points=points,
        exact_roots=exact_roots,
        unbracketed=unbracketed,
        nonfinite_midpoints=nonfinite_midpoints,
    )

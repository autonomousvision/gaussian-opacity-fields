"""Memory-bounded robust aggregation and camera-frustum helpers.

The field aggregator is intended for mesh extraction, where evaluating every
point in every view can make a ``[num_views, num_points]`` tensor prohibitively
large.  :class:`StreamingLowerQuantile` consumes one view at a time and retains
only the smallest values that can possibly be selected by the requested
empirical quantile.

This module deliberately depends only on PyTorch.  In particular, it does not
import ``scene.cameras`` (whose construction is CUDA-specific in GOF), so the
helpers can also be exercised on CPU.
"""

import math
from typing import NamedTuple, Optional

import torch


class RobustFieldResult(NamedTuple):
    """Result returned by :meth:`StreamingLowerQuantile.finalize`.

    ``selected_color`` is ``None`` when RGB values were not supplied.  A point
    uses the fallback when it has fewer than ``min_valid_views`` finite,
    visible observations.  The fallback is the hard minimum over *all* finite
    observations for that point, including observations outside the visibility
    gate.
    """

    selected: torch.Tensor
    selected_color: Optional[torch.Tensor]
    valid_counts: torch.Tensor
    used_fallback: torch.Tensor


class StreamingLowerQuantile(object):
    """Exact visibility-gated lower empirical quantile, updated view by view.

    Args:
        max_views: Maximum number of calls to :meth:`update`.
        q: Quantile in ``[0, 1]``.  For ``n`` valid observations, selection uses
            the exact rank ``floor(q * (n - 1))`` after ascending sort.
        min_valid_views: Minimum number of finite, visible observations needed
            to use the quantile.  Otherwise the all-view finite hard minimum is
            returned.

    State is initialized lazily from the first value tensor.  Only

    ``K = 1 + floor(q * (max_views - 1))``

    candidates per point are retained.  RGB tensors, when supplied, must have
    shape ``values.shape + (3,)`` and are kept aligned with their candidates.
    Either every update must provide RGB values or none may do so.
    """

    def __init__(self, max_views, q, min_valid_views=1):
        if isinstance(max_views, bool) or not isinstance(max_views, int):
            raise TypeError("max_views must be an integer")
        if max_views < 1:
            raise ValueError("max_views must be at least 1")
        try:
            q = float(q)
        except (TypeError, ValueError):
            raise TypeError("q must be a real number")
        if not math.isfinite(q) or q < 0.0 or q > 1.0:
            raise ValueError("q must be finite and in [0, 1]")
        if isinstance(min_valid_views, bool) or not isinstance(
            min_valid_views, int
        ):
            raise TypeError("min_valid_views must be an integer")
        if min_valid_views < 1:
            raise ValueError("min_valid_views must be at least 1")

        self.max_views = max_views
        self.q = q
        self.min_valid_views = min_valid_views
        self.candidate_capacity = 1 + int(
            math.floor(q * (max_views - 1))
        )

        self.num_updates = 0
        self._point_shape = None
        self._tracks_color = None
        self._candidates = None
        self._candidate_colors = None
        self._valid_counts = None
        self._fallback_values = None
        self._fallback_colors = None

    @property
    def retained_candidates(self):
        """Candidate tensor of shape ``[K] + point_shape``, or ``None``."""

        return self._candidates

    def _initialize(self, values, colors):
        self._point_shape = tuple(values.shape)
        self._tracks_color = colors is not None

        candidate_shape = (self.candidate_capacity,) + self._point_shape
        self._candidates = torch.full(
            candidate_shape,
            float("inf"),
            dtype=values.dtype,
            device=values.device,
        )
        self._valid_counts = torch.zeros(
            self._point_shape, dtype=torch.long, device=values.device
        )
        self._fallback_values = torch.full_like(values, float("inf"))

        if self._tracks_color:
            color_shape = candidate_shape + (3,)
            self._candidate_colors = torch.zeros(
                color_shape, dtype=colors.dtype, device=colors.device
            )
            self._fallback_colors = torch.zeros_like(colors)

    def _validate_update(self, values, visibility, colors):
        if not isinstance(values, torch.Tensor):
            raise TypeError("values must be a torch.Tensor")
        if not torch.is_floating_point(values):
            raise TypeError("values must have a floating-point dtype")
        if self.num_updates >= self.max_views:
            raise RuntimeError("received more updates than max_views")

        if visibility is not None:
            if not isinstance(visibility, torch.Tensor):
                raise TypeError("visibility must be a torch.Tensor or None")
            if tuple(visibility.shape) != tuple(values.shape):
                raise ValueError("visibility must have the same shape as values")

        if colors is not None:
            if not isinstance(colors, torch.Tensor):
                raise TypeError("colors must be a torch.Tensor or None")
            if not torch.is_floating_point(colors):
                raise TypeError("colors must have a floating-point dtype")
            if tuple(colors.shape) != tuple(values.shape) + (3,):
                raise ValueError("colors must have shape values.shape + (3,)")
            if colors.device != values.device:
                raise ValueError("colors and values must be on the same device")

        if self._point_shape is not None:
            if tuple(values.shape) != self._point_shape:
                raise ValueError("all value tensors must have the same shape")
            if values.device != self._candidates.device:
                raise ValueError("all value tensors must be on the same device")
            if values.dtype != self._candidates.dtype:
                raise ValueError("all value tensors must have the same dtype")
            if (colors is not None) != self._tracks_color:
                raise ValueError(
                    "colors must be supplied either for every update or none"
                )
            if colors is not None:
                if colors.dtype != self._candidate_colors.dtype:
                    raise ValueError(
                        "all color tensors must have the same dtype"
                    )

    @torch.no_grad()
    def update(self, values, visibility=None, colors=None):
        """Consume observations from one view and return ``self``.

        A quantile observation is valid only when it is visible and its scalar
        value is finite.  Independently, every finite scalar value participates
        in the hard-min fallback, even when ``visibility`` is false.
        """

        self._validate_update(values, visibility, colors)
        if self._point_shape is None:
            self._initialize(values, colors)

        finite = torch.isfinite(values)
        if visibility is None:
            visible = torch.ones_like(finite)
        else:
            visible = visibility.to(device=values.device, dtype=torch.bool)
        valid = finite & visible

        fallback_update = finite & (values < self._fallback_values)
        self._fallback_values = torch.where(
            fallback_update, values, self._fallback_values
        )
        if self._tracks_color:
            self._fallback_colors = torch.where(
                fallback_update.unsqueeze(-1),
                colors,
                self._fallback_colors,
            )

        incoming = torch.where(
            valid, values, torch.full_like(values, float("inf"))
        )
        combined = torch.cat(
            (self._candidates, incoming.unsqueeze(0)), dim=0
        )
        candidates, candidate_indices = torch.topk(
            combined,
            k=self.candidate_capacity,
            dim=0,
            largest=False,
            sorted=True,
        )
        self._candidates = candidates

        if self._tracks_color:
            combined_colors = torch.cat(
                (self._candidate_colors, colors.unsqueeze(0)), dim=0
            )
            color_indices = candidate_indices.unsqueeze(-1).expand(
                tuple(candidate_indices.shape) + (3,)
            )
            self._candidate_colors = torch.gather(
                combined_colors, 0, color_indices
            )

        self._valid_counts = self._valid_counts + valid.to(torch.long)
        self.num_updates += 1
        return self

    @torch.no_grad()
    def finalize(self):
        """Select the per-point quantile or hard-min fallback."""

        if self._point_shape is None:
            raise RuntimeError("at least one update is required")

        rank = torch.floor(
            (self._valid_counts.to(torch.float64) - 1.0) * self.q
        ).to(torch.long)
        rank = rank.clamp(min=0, max=self.candidate_capacity - 1)
        gather_index = rank.unsqueeze(0)
        quantile_values = torch.gather(
            self._candidates, 0, gather_index
        ).squeeze(0)

        used_fallback = self._valid_counts < self.min_valid_views
        selected = torch.where(
            used_fallback, self._fallback_values, quantile_values
        )
        fallback_exists = torch.isfinite(self._fallback_values)
        missing = used_fallback & ~fallback_exists
        selected = torch.where(
            missing, torch.full_like(selected, float("nan")), selected
        )

        selected_color = None
        if self._tracks_color:
            color_index = gather_index.unsqueeze(-1).expand(
                tuple(gather_index.shape) + (3,)
            )
            quantile_colors = torch.gather(
                self._candidate_colors, 0, color_index
            ).squeeze(0)
            selected_color = torch.where(
                used_fallback.unsqueeze(-1),
                self._fallback_colors,
                quantile_colors,
            )
            selected_color = torch.where(
                missing.unsqueeze(-1),
                torch.full_like(selected_color, float("nan")),
                selected_color,
            )

        return RobustFieldResult(
            selected=selected,
            selected_color=selected_color,
            valid_counts=self._valid_counts.clone(),
            used_fallback=used_fallback,
        )


def visibility_gated_lower_quantile(
    values,
    visibility,
    q,
    min_valid_views=1,
    colors=None,
):
    """Convenience wrapper for view-major tensors.

    Args:
        values: Tensor shaped ``[num_views] + point_shape``.
        visibility: Boolean-compatible tensor with the same shape, or ``None``
            to mark every observation visible.
        q: Empirical lower-quantile parameter.
        min_valid_views: Minimum valid-view count before fallback.
        colors: Optional tensor shaped
            ``[num_views] + point_shape + [3]``.
    """

    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor")
    if values.dim() < 1 or values.shape[0] < 1:
        raise ValueError("values must contain at least one view")
    if visibility is not None:
        if not isinstance(visibility, torch.Tensor):
            raise TypeError("visibility must be a torch.Tensor or None")
        if tuple(visibility.shape) != tuple(values.shape):
            raise ValueError("visibility must have the same shape as values")
    if colors is not None:
        if not isinstance(colors, torch.Tensor):
            raise TypeError("colors must be a torch.Tensor or None")
        if tuple(colors.shape) != tuple(values.shape) + (3,):
            raise ValueError(
                "colors must have shape values.shape + (3,)"
            )

    aggregator = StreamingLowerQuantile(
        max_views=values.shape[0],
        q=q,
        min_valid_views=min_valid_views,
    )
    for view_index in range(values.shape[0]):
        view_visibility = (
            None if visibility is None else visibility[view_index]
        )
        view_colors = None if colors is None else colors[view_index]
        aggregator.update(
            values[view_index],
            visibility=view_visibility,
            colors=view_colors,
        )
    return aggregator.finalize()


def _camera_number(camera, name):
    value = getattr(camera, name)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("camera.{} must be scalar".format(name))
        value = value.item()
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("camera.{} must be finite".format(name))
    return value


def _camera_focal(camera, focal_name, fov_name, size):
    if hasattr(camera, focal_name):
        focal = _camera_number(camera, focal_name)
    elif hasattr(camera, fov_name):
        fov = _camera_number(camera, fov_name)
        focal = size / (2.0 * math.tan(fov / 2.0))
    else:
        raise AttributeError(
            "camera must define {} or {}".format(focal_name, fov_name)
        )
    if focal <= 0.0:
        raise ValueError("camera.{} must be positive".format(focal_name))
    return focal


@torch.no_grad()
def camera_frustum_mask(points, camera, near=None, far=None, chunk_size=None):
    """Return the mask of points inside one camera's image frustum.

    GOF stores ``Camera.world_view_transform`` transposed for row-vector use.
    Consequently, homogeneous world points are transformed as
    ``points_h @ world_view_transform``.

    The camera's own image height, width and focal lengths are always used.
    When ``near`` or ``far`` is ``None``, the corresponding ``camera.znear`` or
    ``camera.zfar`` value is used.
    """

    if not isinstance(points, torch.Tensor):
        raise TypeError("points must be a torch.Tensor")
    if not torch.is_floating_point(points):
        raise TypeError("points must have a floating-point dtype")
    if points.dim() != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [num_points, 3]")

    width = _camera_number(camera, "image_width")
    height = _camera_number(camera, "image_height")
    if width < 1.0 or height < 1.0:
        raise ValueError("camera image dimensions must be positive")
    focal_x = _camera_focal(camera, "focal_x", "FoVx", width)
    focal_y = _camera_focal(camera, "focal_y", "FoVy", height)

    if near is None:
        near = _camera_number(camera, "znear")
    else:
        near = float(near)
    if far is None:
        far = _camera_number(camera, "zfar")
    else:
        far = float(far)
    if not math.isfinite(near) or not math.isfinite(far):
        raise ValueError("near and far must be finite")
    if near > far:
        raise ValueError("near must not exceed far")

    if chunk_size is None:
        chunk_size = max(1, points.shape[0])
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer or None")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    transform = torch.as_tensor(
        camera.world_view_transform,
        dtype=points.dtype,
        device=points.device,
    )
    if tuple(transform.shape) != (4, 4):
        raise ValueError("camera.world_view_transform must have shape [4, 4]")

    mask = torch.empty(
        points.shape[0], dtype=torch.bool, device=points.device
    )
    for start in range(0, points.shape[0], chunk_size):
        end = min(start + chunk_size, points.shape[0])
        point_chunk = points[start:end]
        homogeneous = torch.cat(
            (point_chunk, torch.ones_like(point_chunk[:, :1])), dim=1
        )
        camera_points = torch.matmul(homogeneous, transform)[:, :3]

        x = camera_points[:, 0]
        y = camera_points[:, 1]
        depth = camera_points[:, 2]
        u = x / depth * focal_x + width / 2.0
        v = y / depth * focal_y + height / 2.0
        finite = torch.isfinite(camera_points).all(dim=1)
        finite = finite & torch.isfinite(u) & torch.isfinite(v)
        mask[start:end] = (
            finite
            & (depth >= near)
            & (depth <= far)
            & (u >= 0.0)
            & (u <= width - 1.0)
            & (v >= 0.0)
            & (v <= height - 1.0)
        )
    return mask


@torch.no_grad()
def frustum_mask(
    points,
    cameras,
    near=None,
    far=None,
    chunk_size=200_000,
):
    """Return the union of per-camera masks, processing points in chunks.

    At most one ``chunk_size`` slice is projected into one camera at a time;
    no ``[num_cameras, num_points, ...]`` intermediate is constructed.
    """

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    cameras = tuple(cameras)
    mask = torch.zeros(
        points.shape[0], dtype=torch.bool, device=points.device
    )
    for start in range(0, points.shape[0], chunk_size):
        end = min(start + chunk_size, points.shape[0])
        point_chunk = points[start:end]
        chunk_mask = torch.zeros(
            point_chunk.shape[0],
            dtype=torch.bool,
            device=points.device,
        )
        for camera in cameras:
            chunk_mask |= camera_frustum_mask(
                point_chunk,
                camera,
                near=near,
                far=far,
            )
        mask[start:end] = chunk_mask
    return mask


# Descriptive alias for callers that prefer the operation over implementation
# detail in the type name.
VisibilityGatedLowerQuantile = StreamingLowerQuantile


__all__ = [
    "RobustFieldResult",
    "StreamingLowerQuantile",
    "VisibilityGatedLowerQuantile",
    "visibility_gated_lower_quantile",
    "camera_frustum_mask",
    "frustum_mask",
]

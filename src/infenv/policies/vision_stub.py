"""Backward-compatible alias for the pixel stub policy."""

from __future__ import annotations

from infenv.policies.pixel_policy import PixelStubPolicy


class VisionStubPolicy(PixelStubPolicy):
    """Alias retained for older call sites and tests."""

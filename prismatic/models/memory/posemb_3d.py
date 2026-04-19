"""
3D sinusoidal positional embeddings (temporal + spatial h/w).

Ported from MME-VLA-Suite (JAX) to PyTorch/NumPy.
Reference: MME-VLA-Suite/src/mme_vla_suite/shared/posemb_3d.py

Spatial indices follow Qwen-2.5VL M-RoPE convention:
  - 16x16 grid: indices 0..16 (patch boundaries)
  - 8x8 pooled:  centers at 1,3,5,...,15
  - 4x4 pooled:  centers at 2,6,10,14
  - 2x2 pooled:  centers at 4,12
"""

import numpy as np
import einops


class PosEmb3D:
    """Generates sinusoidal 3D positional embeddings with temporal and spatial (h, w) components.

    The embedding dimension is split into 3 equal parts (each with sin+cos):
      - temporal: dim//3 (dim//6 for sin, dim//6 for cos)
      - spatial_h: dim//3
      - spatial_w: dim//3

    Args:
        dim: Total embedding dimension. Must be divisible by 6.
        temporal_base: Base for temporal frequency bands.
        spatial_base: Base for spatial frequency bands.
    """

    def __init__(self, dim: int = 768, temporal_base: int = 10_000, spatial_base: int = 1_000):
        self.dim = dim
        assert dim % 6 == 0, "dim must be divisible by 6"
        width = dim // 6

        omega = np.arange(width, dtype=np.float64) / (width - 1)
        self.temporal_omega = 1.0 / (temporal_base ** omega)
        self.spatial_omega = 1.0 / (spatial_base ** omega)

        # Pre-compute spatial embeddings for different pool sizes
        self.spatial_pe8x8 = self._compute_spatial_pe(grid_size=8, stride=2, offset=1)
        self.spatial_pe4x4 = self._compute_spatial_pe(grid_size=4, stride=4, offset=2)
        self.spatial_pe2x2 = self._compute_spatial_pe(grid_size=2, stride=8, offset=4)

        # Pre-compute temporal PE (expandable)
        self._temporal_pe = self._compute_temporal_pe(max_length=2048)

    def _compute_spatial_pe(self, grid_size: int, stride: int, offset: int) -> np.ndarray:
        """Compute spatial PE for a given grid size.

        Returns: (grid_size*grid_size, dim//3*2) array.
        """
        y, x = np.mgrid[:grid_size, :grid_size]
        y = stride * y + offset
        x = stride * x + offset
        y_enc = np.einsum("m,d->md", y.flatten().astype(np.float64), self.spatial_omega)
        x_enc = np.einsum("m,d->md", x.flatten().astype(np.float64), self.spatial_omega)
        spatial_pe = np.concatenate(
            [np.sin(y_enc), np.cos(y_enc), np.sin(x_enc), np.cos(x_enc)], axis=-1
        )
        return spatial_pe.astype(np.float32)

    def _compute_temporal_pe(self, max_length: int = 2048) -> np.ndarray:
        """Compute temporal PE for positions 0..max_length-1.

        Returns: (max_length, dim//3) array.
        """
        pos = np.arange(max_length, dtype=np.float64)
        sinusoid_input = np.einsum("m,d->md", pos, self.temporal_omega)
        temporal_pe = np.concatenate(
            [np.sin(sinusoid_input), np.cos(sinusoid_input)], axis=-1
        )
        return temporal_pe.astype(np.float32)

    @property
    def temporal_pe(self) -> np.ndarray:
        return self._temporal_pe

    def _ensure_temporal_length(self, max_pos: int):
        """Expand temporal PE cache if needed."""
        if max_pos >= self._temporal_pe.shape[0]:
            self._temporal_pe = self._compute_temporal_pe(max_pos * 2)

    def __call__(self, pos: np.ndarray, spatial_size: int) -> np.ndarray:
        """Generate 3D positional embeddings.

        Args:
            pos: 1D array of temporal positions (frame indices), shape (T,).
            spatial_size: Spatial resolution (8, 4, or 2).

        Returns:
            3D positional embeddings of shape (T, spatial_size*spatial_size, dim).
        """
        max_pos = int(pos.max()) + 1
        self._ensure_temporal_length(max_pos)

        assert spatial_size in [8, 4, 2], "spatial_size must be 8, 4, or 2"

        if spatial_size == 8:
            spatial_pe = self.spatial_pe8x8
        elif spatial_size == 4:
            spatial_pe = self.spatial_pe4x4
        else:
            spatial_pe = self.spatial_pe2x2

        temporal_pe = self._temporal_pe[pos]  # (T, dim//3)
        temporal_pe_repeat = einops.repeat(
            temporal_pe, "t d -> t hw d", hw=spatial_size * spatial_size
        )
        spatial_pe_repeat = einops.repeat(
            spatial_pe, "hw d -> t hw d", t=pos.shape[0]
        )
        pe_3d = np.concatenate([temporal_pe_repeat, spatial_pe_repeat], axis=-1)
        return pe_3d


def precompute_pos_emb_dict(pos_emb_dim: int = 768, max_steps: int = 4096, num_views: int = 1) -> dict:
    """Precompute positional embeddings for all spatial resolutions and temporal positions.

    Args:
        pos_emb_dim: Dimension of positional embeddings (must be divisible by 6).
        max_steps: Maximum number of timesteps.
        num_views: Number of camera views.

    Returns:
        Dict with keys "8x8", "4x4", "2x2", each mapping to
        (max_steps * num_views, num_patches, pos_emb_dim) arrays.
    """
    pos_embedder = PosEmb3D(dim=pos_emb_dim)
    ranges = np.arange(max_steps * num_views)
    return {
        "8x8": pos_embedder(ranges, 8),
        "4x4": pos_embedder(ranges, 4),
        "2x2": pos_embedder(ranges, 2),
    }

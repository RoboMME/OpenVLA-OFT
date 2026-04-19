"""
Memory feature encoder: fuses visual features with positional embeddings via MLP.

Ported from MME-VLA-Suite (JAX/Flax) to PyTorch:
  - FeatureEncoder: projects pos_emb, concatenates with image_emb, then projects to output_dim

Reference: MME-VLA-Suite/src/mme_vla_suite/models/representation/mem_encoder.py

Pipeline:
    image_emb (vision_dim)  ──────────────────────┐
                                                   ├── concat ──→ Linear(vision_dim + pos_hidden_dim, output_dim)
    pos_emb (pos_emb_dim) → Linear + SiLU → (pos_hidden_dim) ──┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryFeatureEncoder(nn.Module):
    """Fuses raw vision backbone features with 3D positional embeddings and projects to LLM dim.

    Args:
        vision_dim: Dimension of raw vision backbone output (e.g., 2176 for OpenVLA fused backbone).
        pos_emb_dim: Dimension of 3D positional embeddings (e.g., 768).
        pos_hidden_dim: Output dimension of positional projection (e.g., 768).
        output_dim: Target dimension matching LLM hidden size (e.g., 4096).
        use_pos_emb: Whether to use positional embeddings. If False, only projects image_emb.
    """

    def __init__(
        self,
        vision_dim: int = 2176,
        pos_emb_dim: int = 768,
        pos_hidden_dim: int = 768,
        output_dim: int = 4096,
        use_pos_emb: bool = True,
    ):
        super().__init__()
        self.use_pos_emb = use_pos_emb

        input_dim = vision_dim
        if use_pos_emb:
            self.pos_proj = nn.Linear(pos_emb_dim, pos_hidden_dim, bias=False)
            input_dim += pos_hidden_dim

        self.encoder = nn.Linear(input_dim, output_dim, bias=True)

    def forward(
        self,
        image_emb: torch.Tensor,
        pos_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode memory features.

        Args:
            image_emb: Raw vision backbone features (..., vision_dim).
            pos_emb: 3D positional embeddings (..., pos_emb_dim). Required if use_pos_emb=True.

        Returns:
            Encoded memory tokens (..., output_dim).
        """
        x = image_emb
        if self.use_pos_emb and pos_emb is not None:
            pos_features = F.silu(self.pos_proj(pos_emb))
            x = torch.cat([x, pos_features], dim=-1)
        return self.encoder(x)

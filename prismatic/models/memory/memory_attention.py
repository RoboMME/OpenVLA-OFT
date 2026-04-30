"""
Memory modulation modules for memory-augmented OpenVLA.

Ported from MME-VLA-Suite (JAX/Flax) to PyTorch:
  - MemoryRMSNorm: FiLM-style modulation via RMSNorm with learned scale/shift
  - MemoryAttention: Cross-attention where action tokens query memory tokens

Reference: MME-VLA-Suite/src/mme_vla_suite/models/integration/history_gemma.py
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class SimpleRMSNorm(nn.Module):
    """Standard RMSNorm with learned scale. Used for pre-attention norms (q_norm, k_norm)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_float = x.float()
        var = x_float.pow(2).mean(dim=-1, keepdim=True)
        normed = x_float * torch.rsqrt(var + self.eps)
        return normed.to(dtype) * (1 + self.scale)


class FiLMRMSNorm(nn.Module):
    """Pure FiLM modulation: y = x * (1 + scale) + shift, where scale/shift come from `cond`.

    The CALLER is responsible for normalizing `x` first (e.g. via the original
    LlamaRMSNorm so that the pretrained per-channel scale is preserved). With
    zero-init on `cond_proj`, this module is EXACT IDENTITY at step 0:
        scale = 0, shift = 0  →  y = x
    so wrapping a pretrained model adds no perturbation at start (AdaLN-Zero
    pattern from DiT). The cond_proj gradients are non-zero from step 1 onward
    because mem_attn (its upstream) keeps its standard Kaiming init, so the
    learning signal flows through `mem_mod_vec → cond_proj` even though the
    output is multiplicatively gated by zero.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.cond_proj = nn.Linear(dim, dim * 2, bias=False)
        # Zero-init → guarantees identity at step 0. The model boots up matching
        # the no-memory baseline; FiLM can only IMPROVE from there as cond_proj learns.
        nn.init.zeros_(self.cond_proj.weight)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Pure FiLM — assumes `x` is already normalized by the caller
        modulation = self.cond_proj(cond)  # (B, T, 2*D)
        scale, shift = modulation.chunk(2, dim=-1)
        return x * (1 + scale) + shift


# Keep backward-compatible alias
MemoryRMSNorm = FiLMRMSNorm


def _apply_rope_torch(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings (RoPE) to input tensor.

    Args:
        x: (B, T, num_heads, head_dim)
        positions: (B, T) integer positions
    Returns:
        Tensor with RoPE applied, same shape as x.
    """
    head_dim = x.shape[-1]
    assert head_dim % 2 == 0

    # Compute frequency bands
    freq_exponent = (2.0 / head_dim) * torch.arange(head_dim // 2, dtype=torch.float32, device=x.device)
    timescale = 10000.0 ** freq_exponent  # (head_dim/2,)

    # Compute angles: positions / timescale
    positions_float = positions.float()  # (B, T)
    sinusoid_inp = positions_float.unsqueeze(-1) / timescale.unsqueeze(0).unsqueeze(0)  # (B, T, head_dim/2)
    sin = sinusoid_inp.sin().unsqueeze(2)  # (B, T, 1, head_dim/2)
    cos = sinusoid_inp.cos().unsqueeze(2)  # (B, T, 1, head_dim/2)

    # Split x into even/odd
    x1 = x[..., 0::2]  # (B, T, H, head_dim/2)
    x2 = x[..., 1::2]  # (B, T, H, head_dim/2)

    # Apply rotation
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos

    # Interleave back
    out = torch.stack([out1, out2], dim=-1)  # (B, T, H, head_dim/2, 2)
    return out.reshape(x.shape)


class MemoryAttention(nn.Module):
    """Cross-attention for memory modulation.

    Action sequence tokens (query) attend to memory tokens (key/value).
    Uses grouped query attention (GQA) with RoPE positional encoding.

    This produces a modulation vector that is then used by MemoryRMSNorm
    to modulate the hidden states before the FFN in each LLaMA layer.
    """

    def __init__(self, width: int = 4096, num_heads: int = 4, num_kv_heads: int = 1, head_dim: int = 256):
        super().__init__()
        self.width = width
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_heads // num_kv_heads

        # Pre-attention RMSNorm (no FiLM conditioning needed)
        self.q_norm = SimpleRMSNorm(width)
        self.k_norm = SimpleRMSNorm(width)

        # Q projection: (width) -> (num_heads * head_dim)
        self.q_proj = nn.Linear(width, num_heads * head_dim, bias=False)
        nn.init.normal_(self.q_proj.weight, std=math.sqrt(2.0 / (width + head_dim)))

        # K, V projections: (width) -> (num_kv_heads * head_dim) each
        self.k_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        nn.init.normal_(self.k_proj.weight, std=math.sqrt(2.0 / (width + head_dim)))
        self.v_proj = nn.Linear(width, num_kv_heads * head_dim, bias=False)
        nn.init.normal_(self.v_proj.weight, std=math.sqrt(2.0 / (width + head_dim)))

        # Output projection
        self.out_proj = nn.Linear(num_heads * head_dim, width, bias=False)
        nn.init.normal_(self.out_proj.weight, std=math.sqrt(2.0 / (num_heads * head_dim + width)))

    def forward(
        self,
        x: torch.Tensor,
        mem_seq: torch.Tensor,
        mem_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: action hidden states (B, T_action, D)
            mem_seq: memory tokens (B, S_mem, D)
            mem_mask: memory validity mask (B, S_mem), True = valid

        Returns:
            Modulation vector (B, T_action, D)
        """
        B, x_len, _ = x.shape
        _, mem_len, _ = mem_seq.shape

        # Pre-norm
        x_normed = self.q_norm(x)
        mem_normed = self.k_norm(mem_seq)

        # Project Q, K, V
        q = self.q_proj(x_normed)  # (B, T, num_heads * head_dim)
        k = self.k_proj(mem_normed)  # (B, S, num_kv_heads * head_dim)
        v = self.v_proj(mem_normed)  # (B, S, num_kv_heads * head_dim)

        # Reshape to multi-head format
        q = rearrange(q, "b t (h d) -> b t h d", h=self.num_heads)  # (B, T, H, D)
        k = rearrange(k, "b s (h d) -> b s h d", h=self.num_kv_heads)  # (B, S, K, D)
        v = rearrange(v, "b s (h d) -> b s h d", h=self.num_kv_heads)  # (B, S, K, D)

        # Apply RoPE (positions: memory tokens come first, then action tokens)
        q_positions = repeat(
            torch.arange(mem_len, mem_len + x_len, device=x.device), "t -> b t", b=B
        )
        k_positions = repeat(torch.arange(mem_len, device=x.device), "s -> b s", b=B)

        q = _apply_rope_torch(q, q_positions)
        k = _apply_rope_torch(k, k_positions)

        # Scale queries
        q = q * (self.head_dim ** -0.5)

        # GQA: expand K, V heads to match Q heads
        # q: (B, T, num_heads, D), k: (B, S, num_kv_heads, D)
        q = rearrange(q, "b t (k g) d -> b t k g d", k=self.num_kv_heads)  # (B, T, K, G, D)

        # Compute attention logits
        logits = torch.einsum("btkgd,bskd->bkgts", q, k)  # (B, K, G, T, S)

        # Apply memory mask
        attn_mask = mem_mask[:, None, None, None, :]  # (B, 1, 1, 1, S)
        logits = logits.masked_fill(~attn_mask, float("-inf"))

        # Softmax (NaN guard: if all memory tokens masked, softmax of all -inf → NaN → replace with 0)
        probs = F.softmax(logits.float(), dim=-1).nan_to_num(0.0).to(x.dtype)

        # Weighted sum of values
        encoded = torch.einsum("bkgts,bskd->btkgd", probs, v)  # (B, T, K, G, D)
        encoded = rearrange(encoded, "b t k g d -> b t (k g) d")  # (B, T, H, D)
        encoded = rearrange(encoded, "b t h d -> b t (h d)")  # (B, T, H*D)

        # Output projection
        return self.out_proj(encoded)

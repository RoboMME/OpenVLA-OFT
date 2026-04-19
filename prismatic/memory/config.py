"""Memory configuration for memory-augmented OpenVLA training and evaluation."""

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass
class PerceptualMemoryConfig:
    type: str = "frame_sampling"  # [frame_sampling, token_dropping]


@dataclass
class SymbolicMemoryConfig:
    type: str = "simple_subgoal"  # [simple_subgoal, grounded_subgoal]


@dataclass
class MemoryConfig:
    # Memory representation type
    representation_type: str = "perceptual"  # [perceptual, symbolic, none]

    # Memory integration type (only for perceptual memory)
    integration_type: str = "context"  # [context, modulation]

    # Token budget for perceptual memory
    budget: int = 512

    # Tokens per image for frame sampling (mean-pooled from full patch count)
    token_per_image: int = 16

    # Number of camera views used for memory
    num_views: int = 1

    # Memory token dimension (should match LLM hidden dim for context mode)
    memory_token_dim: int = 4096

    # Vision backbone output dimension (before projector)
    vision_dim: int = 2176  # OpenVLA fused backbone: DINOv2 (1024) + SigLIP (1152)

    # Positional embedding dimension
    pos_emb_dim: int = 768

    # Whether to fuse positional embeddings with visual features
    use_pos_emb: bool = True

    # Hidden dimension for pos_emb projection (before concat with image_emb)
    pos_hidden_dim: int = 768

    # Stride for token dropping score computation
    token_drop_stride: int = 8

    # Max tokens kept in heap for token dropping
    token_drop_keptsize: int = 2048

    # Perceptual memory sub-config
    perceptual_memory: PerceptualMemoryConfig = field(default_factory=PerceptualMemoryConfig)

    # Symbolic memory sub-config
    symbolic_memory: SymbolicMemoryConfig = field(default_factory=SymbolicMemoryConfig)


def load_memory_config(config_path: str) -> MemoryConfig:
    """Load a MemoryConfig from a YAML file.

    Args:
        config_path: Path to YAML config file. Can be an absolute path or a name
            like 'perceptual-framesamp-context.yaml' which will be resolved
            relative to prismatic/memory/configs/.
    """
    # Resolve relative config names to the configs directory
    if not os.path.isabs(config_path) and not os.path.exists(config_path):
        configs_dir = os.path.join(os.path.dirname(__file__), "configs")
        config_path = os.path.join(configs_dir, config_path)

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    # Build sub-configs
    perceptual_cfg = PerceptualMemoryConfig(**raw.pop("perceptual_memory", {}))
    symbolic_cfg = SymbolicMemoryConfig(**raw.pop("symbolic_memory", {}))

    return MemoryConfig(**raw, perceptual_memory=perceptual_cfg, symbolic_memory=symbolic_cfg)

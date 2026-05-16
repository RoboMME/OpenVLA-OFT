"""
Online memory buffer for eval-time perceptual memory.

Maintains a history of vision features + positional embeddings accumulated
frame-by-frame during an episode, and produces memory tokens via
frame_sampling or token_dropping — matching the training-time pipeline.

Usage (in deploy server):
    buffer = OnlineMemoryBuffer(vision_backbone, memory_config, device)
    buffer.reset()  # at episode start

    # For each step:
    buffer.add_step(image, state)  # encode + accumulate
    memory_img_emb, memory_pos_emb, memory_mask = buffer.get_memory()
    # → feed through MemoryFeatureEncoder → memory_tokens → model
"""

import heapq
import math
from copy import deepcopy
from typing import Optional

import einops
import numpy as np
import torch
from PIL import Image

from prismatic.memory.config import MemoryConfig
from prismatic.models.memory.posemb_3d import PosEmb3D


def _pool_tokens(tokens: np.ndarray, target_count: int) -> np.ndarray:
    """Mean-pool spatial tokens from (num_patches, D) to (target_count, D)."""
    num_patches, D = tokens.shape
    grid_size = int(math.sqrt(num_patches))
    target_grid = int(math.sqrt(target_count))
    if target_grid == grid_size:
        return tokens
    factor = grid_size // target_grid
    grid = tokens.reshape(grid_size, grid_size, D)
    pooled = grid.reshape(target_grid, factor, target_grid, factor, D).mean(axis=(1, 3))
    return pooled.reshape(target_count, D)


def _even_sampling_indices(step_idx: int, max_size: int) -> list:
    """Generate evenly spaced indices for frame sampling."""
    if step_idx < max_size:
        return list(range(step_idx + 1))
    else:
        return np.linspace(0, step_idx, max_size, dtype=np.int32).tolist()


class OnlineMemoryBuffer:
    """Online memory buffer that encodes frames through the frozen OpenVLA vision backbone.

    Matches the training-time pipeline:
      1. Vision backbone (no projector) → raw features (vision_dim)
      2. Mean-pool to 8x8/4x4/2x2 spatial resolutions
      3. PosEmb3D for temporal+spatial positional embeddings
      4. Token dropping scores via pixel difference (if enabled)
      5. Produce (memory_img_emb, memory_pos_emb, memory_mask)
    """

    def __init__(
        self,
        vision_backbone: torch.nn.Module,
        image_transform,
        memory_config: MemoryConfig,
        device: str = "cuda:0",
        num_views: int = 1,
    ):
        self.vision_backbone = vision_backbone
        self.image_transform = image_transform
        self.memory_config = memory_config
        self.device = device
        self.num_views = num_views

        # Precompute positional embeddings
        self.pos_embedder = PosEmb3D(dim=memory_config.pos_emb_dim)
        max_steps = 4096
        ranges = np.arange(max_steps * num_views)
        self.pos_emb_dict = {
            "8x8": self.pos_embedder(ranges, 8),
            "4x4": self.pos_embedder(ranges, 4),
            "2x2": self.pos_embedder(ranges, 2),
        }

        # Token dropping config
        self.use_token_dropping = memory_config.perceptual_memory.type == "token_dropping"
        self.token_drop_stride = memory_config.token_drop_stride

        self.reset()

    def reset(self):
        """Reset buffer for a new episode."""
        self._history_feats = {}
        self._step_idx = -1

        # Token dropping state (matches MME-VLA: last_frame starts at -1)
        self._token_drop_last_frame = -1
        self._scored_token_heap = []
        self._prev_pixels = None

    @property
    def step_idx(self):
        return self._step_idx

    @torch.no_grad()
    def _encode_image(self, image: np.ndarray) -> np.ndarray:
        """Encode a single image through the frozen vision backbone.

        Args:
            image: (H, W, 3) uint8 array.

        Returns:
            (num_patches, vision_dim) float32 array.

        Note: the shared `vision_backbone` is globally configured (via
        `set_num_images_in_input(...)`) for the current-observation path, which
        may use 2 images (front + wrist, 12 channels = 6×2). Memory only encodes
        ONE frame (front camera, 6 channels = SigLIP 3 + DINOv2 3), so we
        temporarily set num_images_in_input=1 around this call, then restore.
        """
        pil_image = Image.fromarray(image)
        pixel_values = self.image_transform(pil_image).unsqueeze(0)
        pixel_values = pixel_values.to(self.device, dtype=torch.bfloat16)

        prev_num_images = self.vision_backbone.get_num_images_in_input()
        if prev_num_images != 1:
            self.vision_backbone.set_num_images_in_input(1)
        try:
            patch_features = self.vision_backbone(pixel_values)
        finally:
            if prev_num_images != 1:
                self.vision_backbone.set_num_images_in_input(prev_num_images)
        return patch_features[0].float().cpu().numpy()  # (num_patches, vision_dim)

    def add_step(self, image: np.ndarray, state: np.ndarray):
        """Add one timestep to the buffer.

        Args:
            image: (H, W, 3) uint8 front camera image.
            state: (state_dim,) float32 proprioceptive state.
        """
        self._step_idx += 1
        step_idx = self._step_idx

        # Encode through vision backbone
        emb = self._encode_image(image)  # (num_patches, vision_dim)

        # Pool to different spatial resolutions
        emb_64 = _pool_tokens(emb, 64)[np.newaxis, ...]  # (1, 64, vision_dim)
        emb_16 = _pool_tokens(emb, 16)[np.newaxis, ...]  # (1, 16, vision_dim)
        emb_4 = _pool_tokens(emb, 4)[np.newaxis, ...]    # (1, 4, vision_dim)

        # Positional embeddings
        pos_idx = step_idx * self.num_views
        pos_emb_8x8 = self.pos_emb_dict["8x8"][pos_idx : pos_idx + self.num_views]
        pos_emb_4x4 = self.pos_emb_dict["4x4"][pos_idx : pos_idx + self.num_views]
        pos_emb_2x2 = self.pos_emb_dict["2x2"][pos_idx : pos_idx + self.num_views]

        self._history_feats[step_idx] = {
            "image_emb_64": emb_64,
            "image_emb_16": emb_16,
            "image_emb_4": emb_4,
            "pos_emb_8x8": pos_emb_8x8,
            "pos_emb_4x4": pos_emb_4x4,
            "pos_emb_2x2": pos_emb_2x2,
            "state_emb": state,
            "image_pixels": image[np.newaxis, ...],  # (1, H, W, 3) for token drop scoring
        }

        # Update token drop scores if enabled
        if self.use_token_dropping:
            self._process_token_drop_score(step_idx)

    def add_steps_batch(self, images: list, states: list):
        """Add multiple timesteps (e.g., video demo frames at episode start).

        Args:
            images: List of (H, W, 3) uint8 arrays.
            states: List of (state_dim,) float32 arrays.
        """
        for image, state in zip(images, states):
            self.add_step(image, state)

    def _process_token_drop_score(self, step_idx: int):
        """Compute token drop scores — matches MME-VLA's stride logic exactly.

        Sequence: step 0 (all kept), stride-1, 2*stride-1, 3*stride-1, ...
        """
        if step_idx == 0:
            for patch_idx in range(64):
                for view_idx in range(self.num_views):
                    heapq.heappush(self._scored_token_heap, (1000.0, step_idx, view_idx, patch_idx))
            self._prev_pixels = self._history_feats[0]["image_pixels"].astype(np.float32) / 255.0 * 2.0 - 1.0
            return

        if step_idx == self._token_drop_last_frame + self.token_drop_stride:
            curr_pixels = self._history_feats[step_idx]["image_pixels"].astype(np.float32) / 255.0 * 2.0 - 1.0

            prev_tokens = einops.rearrange(self._prev_pixels, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=8, pw=8)
            curr_tokens = einops.rearrange(curr_pixels, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=8, pw=8)

            for view_idx in range(self.num_views):
                diff = np.abs(prev_tokens[view_idx] - curr_tokens[view_idx]).mean(axis=-1)
                for patch_idx in range(64):
                    if diff[patch_idx] < 1e-4:
                        continue
                    heapq.heappush(self._scored_token_heap, (diff[patch_idx], step_idx, view_idx, patch_idx))
                    if len(self._scored_token_heap) > self.memory_config.token_drop_keptsize:
                        heapq.heappop(self._scored_token_heap)

            self._token_drop_last_frame += self.token_drop_stride
            self._prev_pixels = curr_pixels

    def get_memory(self) -> tuple:
        """Produce memory tokens for the current step.

        Returns:
            (memory_img_emb, memory_pos_emb, memory_mask) as numpy arrays.
            - memory_img_emb: (budget, vision_dim) float32
            - memory_pos_emb: (budget, pos_emb_dim) float32
            - memory_mask: (budget,) bool
        """
        if self.memory_config.perceptual_memory.type == "frame_sampling":
            return self._prepare_frame_sampling()
        elif self.memory_config.perceptual_memory.type == "token_dropping":
            return self._prepare_token_dropping()
        else:
            raise ValueError(f"Unknown perceptual memory type: {self.memory_config.perceptual_memory.type}")

    def _prepare_frame_sampling(self) -> tuple:
        budget = self.memory_config.budget
        token_per_image = self.memory_config.token_per_image
        num_views = self.num_views
        pos_emb_dim = self.memory_config.pos_emb_dim

        max_frames = budget // (token_per_image * num_views)
        indices_to_load = _even_sampling_indices(self._step_idx, max_frames)

        spatial_size = int(math.sqrt(token_per_image))
        emb_key = f"image_emb_{token_per_image}"
        pos_key = f"pos_emb_{spatial_size}x{spatial_size}"

        img_list = [self._history_feats[idx][emb_key] for idx in indices_to_load]
        pos_list = [self._history_feats[idx][pos_key] for idx in indices_to_load]
        stacked_img = np.stack(img_list, axis=0)
        stacked_pos = np.stack(pos_list, axis=0)

        num_frames = len(indices_to_load)
        mask = np.ones(num_frames, dtype=np.bool_)

        if num_frames < max_frames:
            pad_img = np.zeros((max_frames - num_frames,) + stacked_img.shape[1:], dtype=stacked_img.dtype)
            pad_pos = np.zeros((max_frames - num_frames,) + stacked_pos.shape[1:], dtype=stacked_pos.dtype)
            stacked_img = np.concatenate([stacked_img, pad_img], axis=0)
            stacked_pos = np.concatenate([stacked_pos, pad_pos], axis=0)
            mask = np.concatenate([mask, np.zeros(max_frames - num_frames, dtype=np.bool_)])

        vision_dim = stacked_img.shape[-1]
        memory_img_emb = stacked_img.reshape(-1, vision_dim)
        memory_pos_emb = stacked_pos.reshape(-1, pos_emb_dim)
        memory_mask = np.repeat(mask, num_views * token_per_image)

        return memory_img_emb.astype(np.float32), memory_pos_emb.astype(np.float32), memory_mask

    def _prepare_token_dropping(self) -> tuple:
        budget = self.memory_config.budget
        vision_dim = self.memory_config.vision_dim
        pos_emb_dim = self.memory_config.pos_emb_dim

        # Get current kept indices, filter to steps <= current step
        heap_copy = deepcopy(self._scored_token_heap)
        all_indices = []
        while heap_copy:
            _, step_idx, view_idx, patch_idx = heapq.heappop(heap_copy)
            if step_idx <= self._step_idx:
                all_indices.append((step_idx, view_idx, patch_idx))

        # Keep last `budget` entries (highest scores, since heappop gives lowest first)
        selected = all_indices[-budget:]
        selected = sorted(selected)

        memory_img_emb = np.zeros((budget, vision_dim), dtype=np.float32)
        memory_pos_emb = np.zeros((budget, pos_emb_dim), dtype=np.float32)
        memory_mask = np.zeros(budget, dtype=np.bool_)

        for idx, (step_idx, view_idx, patch_idx) in enumerate(selected[:budget]):
            memory_img_emb[idx] = self._history_feats[step_idx]["image_emb_64"][view_idx][patch_idx]
            memory_pos_emb[idx] = self._history_feats[step_idx]["pos_emb_8x8"][view_idx][patch_idx]
            memory_mask[idx] = True

        return memory_img_emb, memory_pos_emb, memory_mask

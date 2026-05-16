"""Preprocess raw HDF5 RoboMME data into training-ready format with OpenVLA visual token embeddings.

This script extracts visual tokens from past frames using OpenVLA's frozen vision backbone
(SigLIP+DINOv2 fused), producing raw backbone features (2176-dim, before projector).
3D positional embeddings (temporal + spatial) are precomputed and saved alongside.

At training time, a learnable FeatureEncoder fuses image_emb + pos_emb → 4096-dim (LLM space).

Optimizations:
  - Only the vision backbone is built and loaded (no LLM / projector), saving ~13 GB memory.
  - Image embeddings are saved as torch.bfloat16 (half the size of float32).
  - Only 8x8 (for token dropping) and 4x4 (for frame sampling) pooled features are saved.

Usage:
    python scripts/build_openvla_memory_dataset.py \
        --raw_data_path data/robomme_data_h5 \
        --preprocessed_data_path data/robomme_preprocessed_openvla \
        --vla_path /nfs/turbo/coe-chaijy-unreplicated/pre-trained-weights/VLA/openvla-7b \
        --max_episodes 2

Output structure:
    preprocessed_data_path/
    ├── meta/
    │   └── stats.json
    ├── data/
    │   └── *.pkl           (per execution-step sample)
    └── features/
        └── episode_*/
            ├── token_emb_*.npy    (precomputed visual tokens + pos emb per step)
            └── kept_indices.json  (token dropping indices)

Each .npy file contains a dict with:
    - "image_emb_64":   (num_views, 64, vision_dim)  torch.bfloat16, for token dropping (8x8 pooled)
    - "image_emb_16":   (num_views, 16, vision_dim)  torch.bfloat16, for frame sampling (4x4 pooled)
    - "pos_emb_8x8":    (num_views, 64, pos_emb_dim) np.float32, 3D pos embeddings for 8x8 grid
    - "pos_emb_4x4":    (num_views, 16, pos_emb_dim) np.float32, 3D pos embeddings for 4x4 grid
    - "state_emb":      (state_dim,)                 np.float32, proprioceptive state
    - "image_pixels":   (num_views, H, W, 3)         np.uint8, raw pixels for token drop scoring
"""

import argparse
import heapq
import json
import math
import os
import pickle
import shutil
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Optional

import cv2
import einops
import h5py
import imageio
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import PrismaticVisionBackbone
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor

from tqdm import tqdm


# --- Constants ---
ACTION_CHUNK_HORIZON = 20
NUM_SPATIAL_TOKENS_TOKENDROP = 64  # 8x8 pooled patch grid for token dropping
SPATIAL_GRID_SIZE_TOKENDROP = 8
TOKEN_DROP_STRIDE = 8
TOKEN_DROP_KEPTSIZE = 2048
POS_EMB_DIM = 768
MAX_STEPS_POS_EMB = 4096

# Visualization
PATCH_HALF = 16  # half patch size in pixels (for 8x8 grid on 256x256 images)
DROPPED_TOKEN_ALPHA = 0.3
FRAME_SAMPLE_COUNT = 32
VIS_FPS_ORIGINAL = 30
VIS_FPS_SAMPLED = 2
VIS_FPS_TOKENDROP = 10


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess RoboMME data for OpenVLA memory training")
    parser.add_argument("--raw_data_path", type=str, default="data/robomme_data_h5")
    parser.add_argument("--preprocessed_data_path", type=str, default="data/robomme_preprocessed_openvla")
    parser.add_argument("--vla_path", type=str, default="openvla-7b", help="Path to OpenVLA model")
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--num_views", type=int, default=1, help="Number of camera views (1=front only)")
    parser.add_argument(
        "--token_drop_keptsize", type=int, default=TOKEN_DROP_KEPTSIZE,
        help=(
            f"Max heap size during token-drop scoring (default {TOKEN_DROP_KEPTSIZE}). "
            "Pass -1 (or 0) to disable pruning entirely so the saved kept_indices.json contains "
            "ALL scored entries — this makes the train-time `step ≤ k` filter equivalent to the "
            "eval-time online heap state at step k (Option C: removes the train/eval semantic "
            "asymmetry described in OnlineMemoryBuffer._prepare_token_dropping)."
        ),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for vision encoding")
    parser.add_argument("--num_transform_workers", type=int, default=8, help="CPU threads for parallel image preprocessing")
    parser.add_argument("--num_write_workers", type=int, default=8, help="Threads for parallel .npy file writes")
    parser.add_argument("--visualize", action="store_true", help="Save visualization MP4s for token dropping and frame sampling")
    return parser.parse_args()


def get_action_chunk(data: h5py.Group, idx: int, horizon: int = ACTION_CHUNK_HORIZON) -> np.ndarray:
    """Return (horizon, action_dim) action chunk, padding with last valid action."""
    chunk = []
    last_action = None
    for i in range(horizon):
        try:
            action = data[f"timestep_{idx + i}"]["action"]["joint_action"][()]
            chunk.append(action)
            last_action = action
        except (KeyError, IndexError):
            chunk.append(last_action)
    return np.stack(chunk, axis=0)


def first_execution_step(episode_data: h5py.Group) -> int:
    """Find the first non-demo execution step in an episode."""
    step_idx = 0
    while True:
        key = f"timestep_{step_idx}"
        if key not in episode_data:
            return step_idx
        if not episode_data[key]["info"]["is_video_demo"][()]:
            return step_idx
        step_idx += 1


def pool_tokens(tokens: torch.Tensor, target_count: int) -> torch.Tensor:
    """Mean-pool spatial tokens from (num_patches, D) to (target_count, D).

    Assumes tokens come from a square spatial grid. Works with any torch dtype;
    pooling is done in float32 to preserve precision, then cast back.
    """
    num_patches, D = tokens.shape
    grid_size = int(math.sqrt(num_patches))
    assert grid_size * grid_size == num_patches
    target_grid = int(math.sqrt(target_count))
    assert target_grid * target_grid == target_count

    if target_grid == grid_size:
        return tokens

    factor = grid_size // target_grid
    original_dtype = tokens.dtype
    grid = tokens.view(grid_size, grid_size, D)
    # Mean-pool over (factor x factor) blocks in float32 for precision
    pooled = grid.view(target_grid, factor, target_grid, factor, D).float().mean(dim=(1, 3))
    return pooled.to(original_dtype).reshape(target_count, D)


def load_vision_backbone_only(vla_path: str, device: str = "cuda:0") -> PrismaticVisionBackbone:
    """Build only the vision backbone module and load its weights from safetensors.

    Avoids loading the full 7B LLM and projector, which saves ~13 GB memory.
    Uses accelerate's init_empty_weights to skip random initialization of
    the vision backbone (saves ~10-15s on CPU).

    Works for both single-shard and multi-shard safetensors checkpoints.
    """
    vla_dir = Path(vla_path)
    print(f"Loading OpenVLA vision backbone (only) from {vla_dir}...")
    t0 = time.perf_counter()

    # 1. Load OpenVLA config directly (no AutoConfig registration dance)
    config = OpenVLAConfig.from_pretrained(vla_path)

    # 2. Build the vision backbone module on the meta device (no memory allocated for params)
    from accelerate import init_empty_weights

    with init_empty_weights():
        vision_backbone = PrismaticVisionBackbone(
            use_fused_vision_backbone=config.use_fused_vision_backbone,
            image_sizes=config.image_sizes,
            timm_model_ids=config.timm_model_ids,
            timm_override_act_layers=config.timm_override_act_layers,
        )
    t1 = time.perf_counter()
    print(f"  Module constructed on meta device in {t1 - t0:.1f}s")

    # 3. Find safetensors shards containing vision_backbone weights
    index_file = vla_dir / "model.safetensors.index.json"
    if index_file.exists():
        with open(index_file) as f:
            weight_map = json.load(f)["weight_map"]
        shards = set()
        for weight_name, shard_name in weight_map.items():
            if weight_name.startswith("vision_backbone."):
                shards.add(shard_name)
    else:
        # Single-file checkpoint
        shards = {"model.safetensors"}

    # 4. Load vision_backbone weights directly as bf16 on the target device
    state_dict = {}
    for shard_name in sorted(shards):
        shard_path = vla_dir / shard_name
        with safe_open(shard_path, framework="pt", device=device) as f:
            for key in f.keys():
                if key.startswith("vision_backbone."):
                    stripped_key = key[len("vision_backbone."):]
                    tensor = f.get_tensor(key)
                    state_dict[stripped_key] = tensor.to(torch.bfloat16)
    t2 = time.perf_counter()
    print(f"  Loaded {len(state_dict)} weights from safetensors in {t2 - t1:.1f}s")

    # 5. Materialize meta-device params from the loaded state_dict (assign=True avoids copy)
    missing, unexpected = vision_backbone.load_state_dict(state_dict, strict=False, assign=True)
    if missing:
        print(f"  WARNING: {len(missing)} missing keys (first 3): {missing[:3]}")
    if unexpected:
        print(f"  WARNING: {len(unexpected)} unexpected keys (first 3): {unexpected[:3]}")

    # 6. Eval mode
    vision_backbone.eval()
    print(f"  Total vision backbone load time: {time.perf_counter() - t0:.1f}s")
    return vision_backbone


class OpenVLAVisionEncoder:
    """Wraps OpenVLA's frozen vision backbone for visual token extraction (before projector)."""

    def __init__(self, vla_path: str, device: str = "cuda:0", num_transform_workers: int = 8):
        # Only load the vision backbone (not the full 7B model)
        self.vision_backbone = load_vision_backbone_only(vla_path, device)
        self.device = device

        # Load only the image processor (skip tokenizer)
        self.image_processor = PrismaticImageProcessor.from_pretrained(vla_path)
        self.image_transform = self.image_processor.apply_transform

        # Thread pool for parallel CPU image preprocessing (resize, normalize)
        from concurrent.futures import ThreadPoolExecutor

        self._transform_pool = ThreadPoolExecutor(max_workers=num_transform_workers)

        # Get number of patches and embedding dim
        self.num_patches = self.vision_backbone.get_num_patches()
        self.embed_dim = self.vision_backbone.embed_dim
        print(f"Vision encoder ready: {self.num_patches} patches per image, embed_dim={self.embed_dim} "
              f"(transform workers={num_transform_workers})")

    def _transform_batch(self, images: list) -> torch.Tensor:
        """Apply image transform in parallel across CPU workers."""
        results = list(self._transform_pool.map(self.image_transform, images))
        return torch.stack(results)

    @torch.no_grad()
    def encode_images(self, images: list) -> torch.Tensor:
        """Encode a batch of PIL Images to raw vision backbone features (before projector).

        Args:
            images: List of PIL Images.

        Returns:
            torch.Tensor of shape (batch, num_patches, embed_dim) in bfloat16 (on CPU).
        """
        # Parallel CPU preprocessing (resize, normalize) — major speedup vs serial PIL ops
        pixel_values = self._transform_batch(images)
        pixel_values = pixel_values.to(self.device, dtype=torch.bfloat16, non_blocking=True)

        # Vision backbone only (no projector)
        patch_features = self.vision_backbone(pixel_values)

        # Return as bfloat16 on CPU to halve storage size vs float32
        return patch_features.to(torch.bfloat16).cpu()


class TokenDropScorer:
    """Computes pixel-difference based token dropping scores."""

    def __init__(self, num_views: int = 1, stride: int = TOKEN_DROP_STRIDE, max_kept: int = TOKEN_DROP_KEPTSIZE):
        self.num_views = num_views
        self.stride = stride
        # max_kept <= 0 disables pruning (Option C): the heap accumulates EVERY scored entry,
        # so kept_indices.json contains the full per-step scoring history. The training-time
        # filter `step <= k` then matches the eval-time online heap state at step k exactly,
        # eliminating the train/eval semantic asymmetry.
        self.prune_enabled = max_kept > 0
        self.max_kept = max_kept
        self.heap = []
        self.last_scored_step = -1
        self.prev_pixels = None

    def clear(self):
        self.heap.clear()
        self.last_scored_step = -1
        self.prev_pixels = None

    def process_step(self, step_idx: int, image_pixels: np.ndarray):
        """Score patches based on pixel difference from previous scored frame.

        Matches MME-VLA's token_drop_last_frame logic exactly:
          - last_scored_step starts at -1
          - Step 0: push all patches with high priority (but don't update last_scored_step)
          - Scoring triggers at step_idx == last_scored_step + stride
          - With stride=8: scores at steps 7, 15, 23, 31, ...

        Args:
            step_idx: Current timestep index.
            image_pixels: (num_views, H, W, 3) uint8 array.
        """
        # Normalize to [-1, 1]
        curr_normed = image_pixels.astype(np.float32) / 255.0 * 2.0 - 1.0

        if step_idx == 0:
            # Keep all patches from first frame with high priority
            for view_idx in range(self.num_views):
                for patch_idx in range(NUM_SPATIAL_TOKENS_TOKENDROP):
                    heapq.heappush(self.heap, (1000.0, step_idx, view_idx, patch_idx))
            # Store frame 0 pixels for comparison, but do NOT update last_scored_step
            # (stays at -1, matching MME-VLA's behavior)
            self.prev_pixels = curr_normed
            return

        if step_idx == self.last_scored_step + self.stride:
            # Compare against previous scored frame (or frame 0 for the first comparison)
            prev = self.prev_pixels
            # Rearrange to 8x8 patch grid: (v, 64, patch_h * patch_w * 3)
            prev_tokens = einops.rearrange(prev, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=SPATIAL_GRID_SIZE_TOKENDROP, pw=SPATIAL_GRID_SIZE_TOKENDROP)
            curr_tokens = einops.rearrange(curr_normed, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=SPATIAL_GRID_SIZE_TOKENDROP, pw=SPATIAL_GRID_SIZE_TOKENDROP)

            for view_idx in range(self.num_views):
                diff = np.abs(prev_tokens[view_idx] - curr_tokens[view_idx]).mean(axis=-1)
                for patch_idx in range(NUM_SPATIAL_TOKENS_TOKENDROP):
                    if diff[patch_idx] < 1e-4:
                        continue
                    heapq.heappush(self.heap, (diff[patch_idx], step_idx, view_idx, patch_idx))
                    if self.prune_enabled and len(self.heap) > self.max_kept:
                        heapq.heappop(self.heap)

            self.last_scored_step += self.stride
            self.prev_pixels = curr_normed

    def get_kept_indices(self) -> list:
        """Return sorted list of (step_idx, view_idx, patch_idx) tuples."""
        heap_copy = deepcopy(self.heap)
        indices = []
        while heap_copy:
            _, step_idx, view_idx, patch_idx = heapq.heappop(heap_copy)
            indices.append((step_idx, view_idx, patch_idx))
        return indices


def _create_kept_dict(indices):
    """Group kept indices by (step_idx, view_idx) → list of patch indices."""
    result = defaultdict(lambda: defaultdict(list))
    for step_idx, view_idx, patch_idx in indices:
        result[step_idx][view_idx].append(patch_idx)
    return result


def _apply_dropped_token_overlay(img, kept_per_frame, frame_idx):
    """Mask out dropped spatial tokens (white overlay) for one frame."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    H, W = img.shape[:2]
    patch_h = H // SPATIAL_GRID_SIZE_TOKENDROP
    patch_w = W // SPATIAL_GRID_SIZE_TOKENDROP
    for spatial_idx in range(NUM_SPATIAL_TOKENS_TOKENDROP):
        if spatial_idx in kept_per_frame.get(frame_idx, {}).get(0, []):
            continue
        row = spatial_idx // SPATIAL_GRID_SIZE_TOKENDROP
        col = spatial_idx % SPATIAL_GRID_SIZE_TOKENDROP
        y0, y1 = row * patch_h, (row + 1) * patch_h
        x0, x1 = col * patch_w, (col + 1) * patch_w
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    out = img.copy()
    out[mask == 255] = (out[mask == 255] * DROPPED_TOKEN_ALPHA + np.array([255, 255, 255]) * (1 - DROPPED_TOKEN_ALPHA)).astype(np.uint8)
    return out


def visualize_token_dropping(indices, videos, output_dir, exec_start_idx, task_goal):
    """Write MP4s with token-drop overlay: annotated (frame idx + demo border) and raw."""
    kept_per_frame = _create_kept_dict(sorted(indices))
    images_anno = []
    images = []
    for frame_idx in sorted(kept_per_frame.keys()):
        img = videos[frame_idx].copy()
        img_anno = cv2.putText(
            img.copy(), str(frame_idx),
            (img.shape[1] // 2, img.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 1,
        )
        img_anno = _apply_dropped_token_overlay(img_anno, kept_per_frame, frame_idx)
        img_masked = _apply_dropped_token_overlay(img, kept_per_frame, frame_idx)
        if frame_idx < exec_start_idx:
            cv2.rectangle(img_anno, (0, 0), (img_anno.shape[1], img_anno.shape[0]), (0, 0, 255), 4)
        images_anno.append(img_anno)
        images.append(img_masked)

    for name, frames in [("token_dropping_anno", images_anno), ("token_dropping", images)]:
        path = os.path.join(output_dir, f"{name}_{task_goal}.mp4")
        imageio.mimsave(path, frames, fps=VIS_FPS_TOKENDROP)


def remove_redundant_keyframes(keyframe_idxs, exec_start_idx, threshold=10):
    """Merge keyframes within threshold steps; keep only execution keyframes."""
    exec_keyframe_idxs = [i for i in keyframe_idxs if i >= exec_start_idx]
    if not exec_keyframe_idxs:
        return []
    new_keyframe_idxs = [exec_keyframe_idxs[0]]
    for i in range(1, len(exec_keyframe_idxs)):
        if abs(new_keyframe_idxs[-1] - exec_keyframe_idxs[i]) <= threshold:
            new_keyframe_idxs[-1] = exec_keyframe_idxs[i]
        else:
            new_keyframe_idxs.append(exec_keyframe_idxs[i])
    return sorted(new_keyframe_idxs)


def visualize_frame_sampling(videos, output_dir, exec_start_idx, task_goal, keyframe_idxs):
    """Write original (with demo border + keyframe highlights) and evenly sampled MP4s."""
    with_border = []
    for i, img in enumerate(videos):
        frame = img.copy()
        if i < exec_start_idx:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (255, 0, 0), 10)
        if i in keyframe_idxs:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 255, 0), 10)
        with_border.append(frame)
        if i in keyframe_idxs:
            for _ in range(3):
                with_border.append(frame)

    imageio.mimsave(
        os.path.join(output_dir, f"original_video_{task_goal}.mp4"),
        with_border, fps=VIS_FPS_ORIGINAL,
    )
    indices = np.linspace(0, len(with_border) - 1, FRAME_SAMPLE_COUNT, dtype=np.int32)
    sampled = [with_border[i] for i in indices]
    imageio.mimsave(
        os.path.join(output_dir, f"frame_sampling_{task_goal}.mp4"),
        sampled, fps=VIS_FPS_SAMPLED,
    )


class DatasetProcessor:
    """Main processor: converts raw HDF5 episodes into OpenVLA memory training data."""

    def __init__(
        self,
        raw_data_path: str,
        preprocessed_data_path: str,
        vla_path: str,
        num_views: int = 1,
        device: str = "cuda:0",
        batch_size: int = 32,
        max_episodes: Optional[int] = None,
        visualize: bool = False,
        num_transform_workers: int = 8,
        num_write_workers: int = 8,
        token_drop_keptsize: int = TOKEN_DROP_KEPTSIZE,
    ):
        self.raw_data_path = raw_data_path
        self.dataset_path = preprocessed_data_path
        self.num_views = num_views
        self.batch_size = batch_size
        self.max_episodes = max_episodes
        self.visualize = visualize

        # Setup directories
        if os.path.exists(self.dataset_path):
            shutil.rmtree(self.dataset_path)
        os.makedirs(self.dataset_path)

        self.feature_path = os.path.join(self.dataset_path, "features")
        self.data_path = os.path.join(self.dataset_path, "data")
        self.meta_path = os.path.join(self.dataset_path, "meta")
        for p in (self.feature_path, self.data_path, self.meta_path):
            os.makedirs(p, exist_ok=True)

        # Initialize vision encoder (with parallel CPU preprocessing)
        self.encoder = OpenVLAVisionEncoder(vla_path, device, num_transform_workers=num_transform_workers)

        # Thread pool for parallel .npy file writes
        from concurrent.futures import ThreadPoolExecutor

        self._write_pool = ThreadPoolExecutor(max_workers=num_write_workers)
        print(f"Write workers: {num_write_workers}")

        # Token drop scorer
        self.token_scorer = TokenDropScorer(num_views=num_views, max_kept=token_drop_keptsize)
        if not self.token_scorer.prune_enabled:
            print(f"Token-drop pruning DISABLED (max_kept={token_drop_keptsize}); "
                  "kept_indices.json will contain ALL scored entries.")

    @staticmethod
    def _bf16_to_u16(tensor: torch.Tensor) -> np.ndarray:
        """View a torch.bfloat16 tensor as numpy uint16 (bit-identical). Pickle-free."""
        # torch.bfloat16 → int16 (same bits) → numpy → view as uint16
        return tensor.view(torch.int16).numpy().view(np.uint16)

    def _save_npz_async(self, path: str, image_emb_64: torch.Tensor, image_emb_16: torch.Tensor, state_emb: np.ndarray):
        """Submit a pickle-free .npz write to the thread pool.

        bf16 image embeddings are saved as uint16 (same memory bits, no pickle),
        and state_emb is saved as float32. Loader re-interprets uint16 as bf16.
        """
        e64 = self._bf16_to_u16(image_emb_64)
        e16 = self._bf16_to_u16(image_emb_16)
        # np.savez (uncompressed) writes raw binary — 5-10x faster than np.save with pickle
        return self._write_pool.submit(np.savez, path, image_emb_64=e64, image_emb_16=e16, state_emb=state_emb)

    def run(self):
        global_episode_idx = 0
        exec_sample_id = 0
        total_sample_id = 0

        for fname in os.listdir(self.raw_data_path):
            if not fname.endswith(".h5"):
                continue
            print(f"\nProcessing file: {fname}")
            path = os.path.join(self.raw_data_path, fname)

            with h5py.File(path, "r") as data:
                episode_indices = sorted(
                    int(k.split("_")[1]) for k in data.keys() if k.startswith("episode_")
                )
                if self.max_episodes is not None:
                    episode_indices = episode_indices[: self.max_episodes]

                for episode_idx in episode_indices:
                    global_episode_idx, exec_sample_id, total_sample_id = self._process_episode(
                        data, episode_idx, global_episode_idx, exec_sample_id, total_sample_id
                    )

        stats = {"execution_samples": exec_sample_id, "total_samples": total_sample_id}
        with open(os.path.join(self.meta_path, "stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print(f"\nDone! {exec_sample_id} execution samples, {total_sample_id} total samples.")

    def _process_episode(
        self, data, episode_idx, global_episode_idx, exec_sample_id, total_sample_id
    ):
        episode_data = data[f"episode_{episode_idx}"]
        task_goal = episode_data["setup"]["task_goal"][()][0].decode()
        num_timesteps = sum(1 for k in episode_data.keys() if k.startswith("timestep_"))
        exec_start_idx = first_execution_step(episode_data)

        print(f"  Episode {episode_idx} (global {global_episode_idx}): {num_timesteps} steps, "
              f"exec_start={exec_start_idx}, task='{task_goal}'")

        episode_feature_dir = os.path.join(self.feature_path, f"episode_{global_episode_idx}")
        os.makedirs(episode_feature_dir, exist_ok=True)

        # Reset token drop scorer
        self.token_scorer.clear()

        # Collect all images for batched encoding
        all_images = []
        all_step_data = []
        visualization_videos = []
        keyframe_idxs = []

        simple_subgoal = ""
        grounded_subgoal = ""
        simple_subgoal_online = ""
        grounded_subgoal_online = ""

        for step_idx in range(num_timesteps):
            ts = episode_data[f"timestep_{step_idx}"]
            action_chunk = get_action_chunk(episode_data, step_idx, horizon=ACTION_CHUNK_HORIZON)
            joint_state = ts["obs"]["joint_state"][()]
            gripper_state = ts["obs"]["gripper_state"][()]
            state = np.concatenate([joint_state, gripper_state[:1]], axis=0, dtype=np.float32)
            image = ts["obs"]["front_rgb"][()]  # (H, W, 3) uint8
            is_video_demo = step_idx < exec_start_idx

            # Read subgoals if available
            if not ts["info"]["is_completed"][()]:
                simple_subgoal = ts["info"]["simple_subgoal"][()].decode()
                grounded_subgoal = ts["info"]["grounded_subgoal"][()].decode()
                simple_subgoal_online = ts["info"]["simple_subgoal_online"][()].decode()
                grounded_subgoal_online = ts["info"]["grounded_subgoal_online"][()].decode()

            if "is_subgoal_boundary" in ts["info"] and ts["info"]["is_subgoal_boundary"][()]:
                keyframe_idxs.append(step_idx)

            # Wrist image (optional)
            wrist_image = None
            if "wrist_rgb" in ts["obs"]:
                wrist_image = ts["obs"]["wrist_rgb"][()]

            visualization_videos.append(image.copy())
            all_images.append(Image.fromarray(image))
            all_step_data.append({
                "image": image,
                "wrist_image": wrist_image,
                "state": state,
                "actions": action_chunk,
                "is_demo": is_video_demo,
                "exec_start_idx": exec_start_idx,
                "step_idx": step_idx,
                "epis_idx": global_episode_idx,
                "prompt": task_goal.lower(),
                "simple_subgoal": simple_subgoal.lower(),
                "grounded_subgoal": grounded_subgoal.lower(),
                "simple_subgoal_online": simple_subgoal_online.lower(),
                "grounded_subgoal_online": grounded_subgoal_online.lower(),
            })

        # Batch encode all images through OpenVLA vision backbone (raw features, before projector)
        tstart = time.perf_counter()
        all_embeddings = []
        for batch_start in range(0, len(all_images), self.batch_size):
            batch_imgs = all_images[batch_start : batch_start + self.batch_size]
            emb = self.encoder.encode_images(batch_imgs)  # torch.bfloat16 (B, num_patches, vision_dim)
            all_embeddings.append(emb)
        all_embeddings = torch.cat(all_embeddings, dim=0)  # (num_steps, num_patches, vision_dim) bf16
        print(f"  Encoded all {len(all_images)} images in {time.perf_counter() - tstart:.1f}s")

        # Pool ALL steps in bulk on CPU (vectorized; much faster than per-step loop)
        # all_embeddings: (T, 256, D) → reshape to grid for bulk mean-pool
        tstart = time.perf_counter()
        T, num_patches, D = all_embeddings.shape
        grid_size = int(math.sqrt(num_patches))  # 16

        # Pool all steps to 64 tokens (8x8) at once
        grid_full = all_embeddings.view(T, grid_size, grid_size, D).float()  # (T, 16, 16, D)
        emb_64_all = grid_full.view(T, 8, 2, 8, 2, D).mean(dim=(2, 4)).to(torch.bfloat16)  # (T, 8, 8, D)
        emb_64_all = emb_64_all.reshape(T, 64, D)

        # Pool all steps to 16 tokens (4x4)
        emb_16_all = grid_full.view(T, 4, 4, 4, 4, D).mean(dim=(2, 4)).to(torch.bfloat16)  # (T, 4, 4, D)
        emb_16_all = emb_16_all.reshape(T, 16, D)
        print(f"  Pooled all {T} embeddings in {time.perf_counter() - tstart:.2f}s")

        # Save features and compute token drop scores for each step (writes submitted to thread pool)
        tstart = time.perf_counter()
        write_futures = []
        for step_idx in range(num_timesteps):
            step_data = all_step_data[step_idx]

            # Each saved file contains:
            #   - image_emb_64: (1, 64, D)  stored as uint16 but interpreted as bf16 at load
            #   - image_emb_16: (1, 16, D)  stored as uint16 but interpreted as bf16 at load
            #   - state_emb:    (state_dim,) float32
            # NOTE: pos_emb_* and image_pixels are NOT saved — pos_emb is computed at load time
            # from PosEmb3D; image_pixels was never read by the training dataset.
            feat_path = os.path.join(episode_feature_dir, f"token_emb_{step_idx}.npz")
            write_futures.append(
                self._save_npz_async(
                    feat_path,
                    emb_64_all[step_idx].unsqueeze(0),
                    emb_16_all[step_idx].unsqueeze(0),
                    step_data["state"],
                )
            )

            # Update token drop scores (uses in-memory pixels; doesn't block on I/O)
            self.token_scorer.process_step(step_idx, step_data["image"][np.newaxis, ...])

            # Save execution step samples as pkl (small; write synchronously)
            if not step_data["is_demo"]:
                pkl_path = os.path.join(self.data_path, f"{exec_sample_id}.pkl")
                pkl_dict = {k: v for k, v in step_data.items() if k != "image_pixels_normed"}
                with open(pkl_path, "wb") as f:
                    pickle.dump(pkl_dict, f)
                exec_sample_id += 1
            total_sample_id += 1

        # Wait for all async .npy writes to complete before moving to next episode
        for fut in write_futures:
            fut.result()
        print(f"  Saved all {num_timesteps} feature files in {time.perf_counter() - tstart:.2f}s")

        # Save token dropping indices for this episode
        kept_indices = self.token_scorer.get_kept_indices()
        indices_path = os.path.join(episode_feature_dir, "kept_indices.json")
        with open(indices_path, "w") as f:
            json.dump(kept_indices, f)

        # Visualization
        if self.visualize:
            keyframe_idxs = remove_redundant_keyframes(keyframe_idxs, exec_start_idx)
            visualize_frame_sampling(visualization_videos, episode_feature_dir, exec_start_idx, task_goal, keyframe_idxs)
            visualize_token_dropping(kept_indices, visualization_videos, episode_feature_dir, exec_start_idx, task_goal)

        global_episode_idx += 1
        return global_episode_idx, exec_sample_id, total_sample_id


if __name__ == "__main__":
    args = parse_args()
    t0 = time.perf_counter()

    processor = DatasetProcessor(
        raw_data_path=args.raw_data_path,
        preprocessed_data_path=args.preprocessed_data_path,
        vla_path=args.vla_path,
        num_views=args.num_views,
        device=args.device,
        batch_size=args.batch_size,
        max_episodes=args.max_episodes,
        visualize=args.visualize,
        num_transform_workers=args.num_transform_workers,
        num_write_workers=args.num_write_workers,
        token_drop_keptsize=args.token_drop_keptsize,
    )
    processor.run()

    print(f"\nTotal time: {(time.perf_counter() - t0) / 60:.2f} minutes")

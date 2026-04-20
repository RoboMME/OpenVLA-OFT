"""
robomme_dataset.py

PyTorch Dataset for RoboMME preprocessed data with memory support.
Loads pickle data + precomputed visual token embeddings for memory-augmented OpenVLA training.

Reference: MME-VLA-Suite/src/mme_vla_suite/training/dataset.py
"""

import json
import os
import pickle
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from prismatic.memory.config import MemoryConfig
from prismatic.models.backbones.llm.prompting import PromptBuilder
from prismatic.models.backbones.vision import ImageTransform
from prismatic.vla.action_tokenizer import ActionTokenizer
# from prismatic.vla.constants import (
#     ACTION_DIM,
#     ACTION_TOKEN_BEGIN_IDX,
#     IGNORE_INDEX,
#     NUM_ACTIONS_CHUNK,
#     PROPRIO_DIM,
#     STOP_INDEX,
# )
NUM_ACTIONS_CHUNK=20
ACTION_DIM=8
IGNORE_INDEX=-100

# Delta-action convention (matches MME-VLA-Suite's make_bool_mask(7, -1)):
#   first 7 dims (arm joints) → delta against state at chunk-start (broadcast over chunk)
#   last dim (gripper)        → absolute, untouched
# compute_robomme_dataset_statistics.py collects q01/q99 on this delta distribution,
# so normalization below maps delta actions into [-1, 1]. At inference, the eval
# server unnormalizes back to deltas and adds state[:7] to recover absolute actions.
DELTA_JOINT_DIMS = 7


# === Memory utility functions (ported from MME-VLA-Suite) ===


def even_sampling_indices(step_idx: int, max_size: int) -> List[int]:
    """Generate evenly spaced indices for frame sampling."""
    if step_idx < max_size:
        return list(range(step_idx + 1))
    else:
        return np.linspace(0, step_idx, max_size, dtype=np.int32).tolist()


def load_feature_file(path: str, step_idx: int):
    """Load a single feature file (.npz) for a step. Returns (dict, step_idx).

    Image embeddings are stored as uint16 (bit-identical to bf16) to skip pickle
    during save; we reinterpret them as bf16 torch tensors here.
    """
    with np.load(path, allow_pickle=False) as npz:
        # uint16 arrays are bit-identical to bf16; view them as bf16 torch tensors.
        u16_64 = npz["image_emb_64"]
        u16_16 = npz["image_emb_16"]
        state = npz["state_emb"]
    img_64 = torch.from_numpy(u16_64.view(np.int16)).view(torch.bfloat16)
    img_16 = torch.from_numpy(u16_16.view(np.int16)).view(torch.bfloat16)
    return {"image_emb_64": img_64, "image_emb_16": img_16, "state_emb": state}, step_idx


# Backwards-compat alias for callers that still reference the old name
load_npy_file = load_feature_file


class RoboMMEMemoryDataset(Dataset):
    """PyTorch Dataset for RoboMME data with memory-augmented training.

    Supports:
      - Perceptual memory (frame sampling / token dropping) with precomputed 4096-dim visual tokens
      - Symbolic memory (language subgoals prepended to task description)

    The preprocessed data directory should contain:
      - data/*.pkl: per-step pickle files with images, actions, states, subgoals
      - features/episode_*/token_emb_*.npy: precomputed visual token embeddings
      - features/episode_*/kept_indices.json: token dropping indices (for token_dropping mode)
      - meta/stats.json: dataset metadata
    """

    def __init__(
        self,
        dataset_path: str,
        memory_config: MemoryConfig,
        action_tokenizer: ActionTokenizer,
        tokenizer: PreTrainedTokenizerBase,
        image_transform: ImageTransform,
        prompt_builder_fn: Type[PromptBuilder],
        use_wrist_image: bool = False,
        use_proprio: bool = False,
    ):
        self.dataset_path = Path(dataset_path)
        self.memory_config = memory_config
        self.action_tokenizer = action_tokenizer
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.prompt_builder_fn = prompt_builder_fn
        self.use_wrist_image = use_wrist_image
        self.use_proprio = use_proprio

        # Load dataset metadata
        stats_path = self.dataset_path / "meta" / "stats.json"
        with open(stats_path) as f:
            self.stats = json.load(f)
        self.num_samples = self.stats.get("execution_samples", self.stats.get("total_samples"))

        # Feature directory for precomputed visual tokens
        self.feature_dir = self.dataset_path / "features"

        # Precompute pos embeddings on CPU once (shared across __getitem__ calls).
        # Shape: {"8x8": (max_steps*num_views, 64, pos_emb_dim), "4x4": (..., 16, ...)}
        # This is <100 MB and avoids saving pos_emb in each .npy file.
        from prismatic.models.memory.posemb_3d import precompute_pos_emb_dict

        self._pos_emb_dict = precompute_pos_emb_dict(
            pos_emb_dim=memory_config.pos_emb_dim,
            max_steps=4096,
            num_views=memory_config.num_views,
        )

        # Dataset statistics for unnormalization (populated after first load)
        # Use dummy stats — real stats come from the preprocessing step
        self.dataset_statistics = self._load_dataset_statistics()

    def _get_pos_emb(self, step_idx: int, spatial_key: str) -> np.ndarray:
        """Look up precomputed pos_emb for a step (shape: (num_views, num_tokens, pos_emb_dim))."""
        num_views = self.memory_config.num_views
        start = step_idx * num_views
        return self._pos_emb_dict[spatial_key][start : start + num_views]

    def _load_dataset_statistics(self) -> Dict:
        """Load BOUNDS_Q99 normalization statistics. Fails loudly if missing —
        silently training on unnormalized actions would corrupt the policy."""
        stats_path = self.dataset_path / "meta" / "dataset_statistics.json"
        if not stats_path.exists():
            raise FileNotFoundError(
                f"{stats_path} not found. Run:\n"
                f"  python scripts/compute_robomme_dataset_statistics.py "
                f"--preprocessed_data_path {self.dataset_path}"
            )
        with open(stats_path) as f:
            stats = json.load(f)

        # Precompute numpy quantile bounds once for fast __getitem__ normalization.
        a = stats["robomme"]["action"]
        self._action_q01 = np.asarray(a["q01"], dtype=np.float32)
        self._action_q99 = np.asarray(a["q99"], dtype=np.float32)

        p = stats["robomme"].get("proprio")
        if p is not None:
            self._proprio_q01 = np.asarray(p["q01"], dtype=np.float32)
            self._proprio_q99 = np.asarray(p["q99"], dtype=np.float32)
        else:
            self._proprio_q01 = self._proprio_q99 = None

        return stats

    @staticmethod
    def _bounds_q99(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
        """BOUNDS_Q99: 2*(x-q01)/(q99-q01) - 1, clipped to [-1, 1]; dead dims → 0."""
        mask = q01 != q99
        scaled = 2.0 * (x - q01) / (q99 - q01 + 1e-8) - 1.0
        scaled = np.clip(scaled, -1.0, 1.0)
        return np.where(mask, scaled, 0.0).astype(np.float32)

    def __len__(self) -> int:
        return self.num_samples

    # --- Memory feature loading ---

    def _gather_history_feats(self, indices_to_load: List[int], epis_idx: int) -> Dict[int, Dict]:
        """Load precomputed visual token embeddings from disk in parallel."""
        history_feats = {}
        paths = []
        for idx in indices_to_load:
            path = os.path.join(self.feature_dir, f"episode_{epis_idx}", f"token_emb_{idx}.npz")
            paths.append((path, idx))

        max_workers = min(36, max(4, len(paths)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(load_feature_file, p, i): (p, i) for p, i in paths}
            for future in as_completed(futures):
                np_dict, idx = future.result()
                history_feats[idx] = np_dict
        return history_feats

    @staticmethod
    def _as_tensor(x) -> torch.Tensor:
        """Convert numpy arrays (float32) or torch bf16 tensors uniformly to a torch.Tensor."""
        if isinstance(x, torch.Tensor):
            return x
        return torch.from_numpy(x)

    def _prepare_frame_sampling(self, epis_idx: int, step_idx: int) -> tuple:
        """Prepare perceptual memory via frame sampling.

        Evenly samples frames from history and uses mean-pooled visual tokens.
        Image embeddings are loaded as bf16 torch tensors; pos embeddings are float32 numpy.
        Returns (memory_img_emb, memory_pos_emb, memory_mask) as torch tensors.
        """
        budget = self.memory_config.budget
        token_per_image = self.memory_config.token_per_image
        num_views = self.memory_config.num_views

        # Number of frames to sample
        max_frames = budget // (token_per_image * num_views)
        indices_to_load = even_sampling_indices(step_idx, max_frames)

        # Load features
        history_feats = self._gather_history_feats(indices_to_load, epis_idx)

        # Determine spatial key based on token_per_image
        import math

        spatial_size = int(math.sqrt(token_per_image))
        emb_key = f"image_emb_{token_per_image}"
        pos_key = f"{spatial_size}x{spatial_size}"

        # Stack loaded image embeddings as torch tensors (bf16 from saved .npy files)
        img_list = [self._as_tensor(history_feats[idx][emb_key]) for idx in indices_to_load]
        # Look up pos embeddings from the precomputed in-memory cache (not stored in .npy anymore)
        pos_list = [torch.from_numpy(self._get_pos_emb(idx, pos_key)) for idx in indices_to_load]
        stacked_img = torch.stack(img_list, dim=0)  # (num_frames, v, tokens, vision_dim) bf16
        stacked_pos = torch.stack(pos_list, dim=0)  # (num_frames, v, tokens, pos_dim) float32

        # Create mask
        num_frames = len(indices_to_load)
        mask = torch.ones(num_frames, dtype=torch.bool)

        # Right-pad to max_frames if needed
        if num_frames < max_frames:
            pad_n = max_frames - num_frames
            pad_img = torch.zeros((pad_n,) + stacked_img.shape[1:], dtype=stacked_img.dtype)
            pad_pos = torch.zeros((pad_n,) + stacked_pos.shape[1:], dtype=stacked_pos.dtype)
            stacked_img = torch.cat([stacked_img, pad_img], dim=0)
            stacked_pos = torch.cat([stacked_pos, pad_pos], dim=0)
            mask = torch.cat([mask, torch.zeros(pad_n, dtype=torch.bool)])

        # Reshape to flat token sequence
        vision_dim = stacked_img.shape[-1]
        pos_emb_dim = stacked_pos.shape[-1]
        memory_img_emb = stacked_img.reshape(-1, vision_dim)  # (budget, vision_dim) bf16
        memory_pos_emb = stacked_pos.reshape(-1, pos_emb_dim)  # (budget, pos_emb_dim) float32
        memory_mask = mask.repeat_interleave(num_views * token_per_image)  # (budget,)

        return memory_img_emb, memory_pos_emb, memory_mask

    def _prepare_token_dropping(self, epis_idx: int, step_idx: int) -> tuple:
        """Prepare perceptual memory via token dropping.

        Selects most informative tokens based on precomputed pixel-difference scores.
        Image embeddings loaded as bf16 torch tensors; pos embeddings as float32 numpy.
        Returns (memory_img_emb, memory_pos_emb, memory_mask) as torch tensors.
        """
        budget = self.memory_config.budget
        vision_dim = self.memory_config.vision_dim
        pos_emb_dim = self.memory_config.pos_emb_dim

        # Load precomputed kept indices
        kept_indices_path = os.path.join(self.feature_dir, f"episode_{epis_idx}", "kept_indices.json")
        with open(kept_indices_path) as f:
            kept_indices = json.load(f)

        # Filter to only include tokens from steps <= current step, keep top budget
        filtered = [item for item in kept_indices if item[0] <= step_idx]
        selected = filtered[-budget:]  # Keep the last `budget` entries (highest scores)
        selected = sorted(selected)

        # Determine which steps to load
        steps_to_load = sorted(set(item[0] for item in selected))
        history_feats = self._gather_history_feats(steps_to_load, epis_idx)

        # Build memory token tensors (bf16 for img, float32 for pos)
        memory_img_emb = torch.zeros((budget, vision_dim), dtype=torch.bfloat16)
        memory_pos_emb = torch.zeros((budget, pos_emb_dim), dtype=torch.float32)
        memory_mask = torch.zeros(budget, dtype=torch.bool)

        # Precompute per-step pos_emb from in-memory cache (saves ~200KB per .npy file at preprocess)
        pos_cache = {s: self._get_pos_emb(s, "8x8") for s in steps_to_load}

        # For token dropping, we use 8x8 pooled tokens (64 per frame)
        for idx, (buffer_idx, view_idx, patch_idx) in enumerate(selected[:budget]):
            img_tensor = self._as_tensor(history_feats[buffer_idx]["image_emb_64"])
            memory_img_emb[idx] = img_tensor[view_idx][patch_idx]
            memory_pos_emb[idx] = torch.from_numpy(pos_cache[buffer_idx][view_idx][patch_idx])
            memory_mask[idx] = True

        return memory_img_emb, memory_pos_emb, memory_mask

    # --- Symbolic memory ---

    @staticmethod
    def _add_grounding_augmentation(subgoal: str, noise_range: int = 8) -> str:
        """Add small positional noise to grounded subgoal coordinates for robustness."""
        if not subgoal:
            return subgoal
        matches = re.findall(r"at <(\d+), (\d+)>", subgoal)
        if len(matches) != 1:
            return subgoal
        x, y = int(matches[0][0]), int(matches[0][1])
        noise_x = int(round(max(-noise_range, min(noise_range, random.gauss(0, noise_range / 2.5)))))
        noise_y = int(round(max(-noise_range, min(noise_range, random.gauss(0, noise_range / 2.5)))))
        return subgoal.replace(f"at <{x}, {y}>", f"at <{x + noise_x}, {y + noise_y}>")

    def _build_task_description(self, data: Dict) -> str:
        """Build the task description, optionally prepending subgoal for symbolic memory."""
        task_desc = data.get("prompt", "").lower()

        if self.memory_config.representation_type == "symbolic":
            subgoal_type = self.memory_config.symbolic_memory.type
            if subgoal_type == "simple_subgoal":
                subgoal = data.get("simple_subgoal", "")
            elif subgoal_type == "grounded_subgoal":
                subgoal = data.get("grounded_subgoal", "")
            else:
                subgoal = ""

            if subgoal:
                task_desc = f"Task: {task_desc}\nCurrent subgoal: {subgoal}"

        return task_desc

    # --- Main __getitem__ ---

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Load preprocessed sample
        pkl_path = os.path.join(self.dataset_path, "data", f"{idx}.pkl")
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        # Convert joint dims to delta (gripper stays absolute), then BOUNDS_Q99 normalize.
        # Training target = normalized delta chunk. At eval, the server unnormalizes to
        # delta, then adds state[:7] back to recover absolute joint commands.
        raw_actions = np.asarray(data["actions"][:NUM_ACTIONS_CHUNK], dtype=np.float32)
        raw_state_for_delta = np.asarray(data["state"], dtype=np.float32)
        delta_actions = raw_actions.copy()
        delta_actions[:, :DELTA_JOINT_DIMS] -= raw_state_for_delta[:DELTA_JOINT_DIMS]
        actions = self._bounds_q99(delta_actions, self._action_q01, self._action_q99)

        # For symbolic memory: randomly switch between subgoal and subgoal_online (50% chance)
        if (
            self.memory_config.representation_type == "symbolic"
            and random.random() < 0.5
            and "simple_subgoal_online" in data
        ):
            data["simple_subgoal"] = data.get("simple_subgoal_online", data.get("simple_subgoal", ""))
            data["grounded_subgoal"] = data.get("grounded_subgoal_online", data.get("grounded_subgoal", ""))

        # Apply grounding augmentation for symbolic memory
        if self.memory_config.representation_type == "symbolic":
            if "grounded_subgoal" in data and data["grounded_subgoal"]:
                data["grounded_subgoal"] = self._add_grounding_augmentation(data["grounded_subgoal"])
            if "simple_subgoal" in data and data["simple_subgoal"]:
                data["simple_subgoal"] = self._add_grounding_augmentation(data["simple_subgoal"])

        # Build task description (with optional subgoal prepended)
        lang = self._build_task_description(data)

        # Build prompt and tokenize (following RLDSBatchTransform pattern)
        prompt_builder = self.prompt_builder_fn("openvla")

        # Tokenize action chunk
        current_action = actions[0]
        future_actions = actions[1:]
        future_actions_string = "".join(self.action_tokenizer(future_actions))
        current_action_string = self.action_tokenizer(current_action)
        action_chunk_string = current_action_string + future_actions_string
        action_chunk_len = len(action_chunk_string)

        conversation = [
            {"from": "human", "value": f"What action should the robot take to {lang}?"},
            {"from": "gpt", "value": action_chunk_string},
        ]
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize
        input_ids = self.tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids
        labels = list(input_ids)
        input_ids, labels = torch.tensor(input_ids), torch.tensor(labels)

        # Set labels: only predict action tokens + stop token
        labels[: -(action_chunk_len + 1)] = IGNORE_INDEX

        # Process image
        img = Image.fromarray(data["image"])
        pixel_values = self.image_transform(img)

        # Process wrist image if needed
        if self.use_wrist_image and "wrist_image" in data and data["wrist_image"] is not None:
            img_wrist = Image.fromarray(data["wrist_image"])
            pixel_values_wrist = self.image_transform(img_wrist)
            pixel_values = torch.cat([pixel_values, pixel_values_wrist], dim=0)

        return_dict = dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            labels=labels,
            actions=torch.from_numpy(actions),  # already normalized above
        )

        # Add proprio (absolute state, BOUNDS_Q99-normalized) if needed.
        # Note: state is NOT converted to delta — only joint actions are delta.
        if self.use_proprio:
            assert self._proprio_q01 is not None, (
                "use_proprio=True but dataset_statistics.json has no proprio stats. "
                "Re-run compute_robomme_dataset_statistics.py."
            )
            return_dict["proprio"] = torch.from_numpy(
                self._bounds_q99(raw_state_for_delta, self._proprio_q01, self._proprio_q99)
            )

        # --- Perceptual memory ---
        if self.memory_config.representation_type == "perceptual":
            epis_idx = data["epis_idx"]
            step_idx = data["step_idx"]

            if self.memory_config.perceptual_memory.type == "frame_sampling":
                memory_img_emb, memory_pos_emb, memory_mask = self._prepare_frame_sampling(epis_idx, step_idx)
            elif self.memory_config.perceptual_memory.type == "token_dropping":
                memory_img_emb, memory_pos_emb, memory_mask = self._prepare_token_dropping(epis_idx, step_idx)
            else:
                raise ValueError(f"Unknown perceptual memory type: {self.memory_config.perceptual_memory.type}")

            # Already torch tensors: memory_img_emb (bf16), memory_pos_emb (float32), memory_mask (bool)
            return_dict["memory_img_emb"] = memory_img_emb
            return_dict["memory_pos_emb"] = memory_pos_emb
            return_dict["memory_mask"] = memory_mask

        return return_dict

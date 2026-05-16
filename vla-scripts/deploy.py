"""
deploy.py

Starts VLA server which the client can query to get robot actions.

Supports perceptual memory (frame sampling / token dropping) via a stateful
OnlineMemoryBuffer that accumulates vision features across steps within an episode.

Endpoints:
  POST /act     — predict action for a given observation (adds frame to memory buffer)
  POST /reset   — reset memory buffer for a new episode
"""

import os.path

# ruff: noqa: E402
from PIL import Image
import json_numpy

json_numpy.patch()
import json
import logging
import numpy as np
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import draccus
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from transformers import AutoModelForVision2Seq, AutoProcessor

from experiments.robot.openvla_utils import (
    get_vla,
    get_vla_action,
    get_action_head,
    get_processor,
    get_proprio_projector,
)
from experiments.robot.robot_utils import (
    get_image_resize_size,
)
from prismatic.vla.constants import ACTION_DIM, ACTION_TOKEN_BEGIN_IDX, IGNORE_INDEX, NUM_ACTIONS_CHUNK, PROPRIO_DIM, STOP_INDEX


def get_openvla_prompt(instruction: str, openvla_path: Union[str, Path]) -> str:
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


# === Server Interface ===
class OpenVLAServer:
    def __init__(self, cfg) -> Path:
        """
        A stateful server for OpenVLA models; exposes `/act` to predict an action
        and `/reset` to reset the memory buffer between episodes.
        """
        self.cfg = cfg

        # Load model
        self.vla = get_vla(cfg)

        # Load proprio projector
        self.proprio_projector = None
        if cfg.use_proprio:
            self.proprio_projector = get_proprio_projector(cfg, self.vla.llm_dim, PROPRIO_DIM)

        # Load continuous action head
        self.action_head = None
        if cfg.use_l1_regression or cfg.use_diffusion:
            self.action_head = get_action_head(cfg, self.vla.llm_dim)

        # Check that the model contains the action un-normalization key
        assert cfg.unnorm_key in self.vla.norm_stats, f"Action un-norm key {cfg.unnorm_key} not found in VLA `norm_stats`!"

        # Get Hugging Face processor
        self.processor = None
        self.processor = get_processor(cfg)

        # Get expected image dimensions
        self.resize_size = get_image_resize_size(cfg)

        # --- Memory setup ---
        self.memory_buffer = None
        self.memory_feature_encoder = None
        self.memory_cfg = None

        if cfg.memory_config is not None:
            from prismatic.memory.config import load_memory_config

            self.memory_cfg = load_memory_config(cfg.memory_config)
            print(f"Memory config: repr={self.memory_cfg.representation_type}, integ={self.memory_cfg.integration_type}")

            if self.memory_cfg.representation_type == "perceptual":
                from prismatic.models.memory.mem_encoder import MemoryFeatureEncoder
                from prismatic.models.memory.online_buffer import OnlineMemoryBuffer

                # MemoryFeatureEncoder: fuses image_emb + pos_emb → LLM dim.
                # Must be bf16 to match its inputs (memory_img_emb / memory_pos_emb are
                # cast to bf16 in `_prepare_memory_tokens`, mirroring training-time finetune.py).
                self.memory_feature_encoder = MemoryFeatureEncoder(
                    vision_dim=self.memory_cfg.vision_dim,
                    pos_emb_dim=self.memory_cfg.pos_emb_dim,
                    pos_hidden_dim=self.memory_cfg.pos_hidden_dim,
                    output_dim=self.memory_cfg.memory_token_dim,
                    use_pos_emb=self.memory_cfg.use_pos_emb,
                ).to(torch.bfloat16).to(cfg.device)

                # Load MemoryFeatureEncoder weights. Training wraps this module in DDP,
                # so the saved state_dict has `module.*` keys — strip them via the shared helper.
                encoder_path = self._find_checkpoint("memory_feature_encoder")
                if encoder_path is not None:
                    from experiments.robot.openvla_utils import load_component_state_dict
                    state_dict = load_component_state_dict(encoder_path)
                    self.memory_feature_encoder.load_state_dict(state_dict)
                    print(f"Loaded MemoryFeatureEncoder from {encoder_path}")
                self.memory_feature_encoder.eval()

                # OnlineMemoryBuffer: encodes frames online via frozen vision backbone
                self.memory_buffer = OnlineMemoryBuffer(
                    vision_backbone=self.vla.vision_backbone,
                    image_transform=self.processor.image_processor.apply_transform,
                    memory_config=self.memory_cfg,
                    device=cfg.device,
                    num_views=self.memory_cfg.num_views,
                )
                print(f"OnlineMemoryBuffer initialized: type={self.memory_cfg.perceptual_memory.type}, "
                      f"budget={self.memory_cfg.budget}")

        # === Train/deploy contract self-check ===
        # Catch the three classes of train/deploy drift that have surfaced in this codebase
        # (DDP-prefix, dtype, image-preprocessing) at server boot rather than at first /act call.
        self._validate_setup()

    def _validate_setup(self) -> None:
        """Assert train/deploy contract holds before serving any requests.

        Surfaces drift as a clear startup error so requests don't silently 500 later.
        Covers the three failure modes already observed in this codebase:
          1. MemoryFeatureEncoder not in bf16 → matmul dtype mismatch.
          2. MemoryFeatureEncoder shapes inconsistent with `memory_cfg`
             (stale checkpoint vs. config), or DDP-prefix not stripped.
          3. `--center_crop True` paired with a `memory_config` that was trained
             on uncropped images (RoboMME convention).
        """
        # ---- vision-backbone num_images_in_input matches deploy config ----
        actual_n_imgs = self.vla.vision_backbone.get_num_images_in_input()
        if actual_n_imgs != self.cfg.num_images_in_input:
            raise RuntimeError(
                f"vision_backbone.num_images_in_input={actual_n_imgs} but "
                f"cfg.num_images_in_input={self.cfg.num_images_in_input}. "
                f"`get_vla` should have set these equal — check for a model-loading regression."
            )

        if self.memory_feature_encoder is None:
            return

        # ---- (1) Encoder dtype: must match its inputs (bf16) ----
        enc_dtype = next(self.memory_feature_encoder.parameters()).dtype
        if enc_dtype != torch.bfloat16:
            raise RuntimeError(
                f"MemoryFeatureEncoder is {enc_dtype}, expected torch.bfloat16. "
                f"Inputs are cast to bf16 in `_prepare_memory_tokens`, so a non-bf16 encoder "
                f"will crash at the first matmul. Cast with `.to(torch.bfloat16)` before "
                f"calling load_state_dict."
            )

        # ---- (2) Encoder shapes match memory_cfg (catches stale ckpts / wrong yaml) ----
        cfg = self.memory_cfg
        if cfg.use_pos_emb:
            pos_proj_w = self.memory_feature_encoder.pos_proj.weight
            assert pos_proj_w.shape == (cfg.pos_hidden_dim, cfg.pos_emb_dim), (
                f"MemoryFeatureEncoder.pos_proj.weight has shape {tuple(pos_proj_w.shape)}, "
                f"but memory_cfg implies (pos_hidden_dim={cfg.pos_hidden_dim}, "
                f"pos_emb_dim={cfg.pos_emb_dim}). Stale checkpoint or YAML mismatch."
            )
            expected_enc_in = cfg.vision_dim + cfg.pos_hidden_dim
        else:
            expected_enc_in = cfg.vision_dim
        enc_w = self.memory_feature_encoder.encoder.weight
        assert enc_w.shape == (cfg.memory_token_dim, expected_enc_in), (
            f"MemoryFeatureEncoder.encoder.weight has shape {tuple(enc_w.shape)}, "
            f"but memory_cfg implies (memory_token_dim={cfg.memory_token_dim}, "
            f"expected_in={expected_enc_in}=vision_dim+pos_hidden_dim). "
            f"Stale checkpoint or YAML mismatch."
        )

        # ---- (3) center_crop sanity (RoboMME training does not crop) ----
        if self.cfg.center_crop:
            print(
                "[deploy] WARNING: `--center_crop=True` is set with a memory_config. "
                "RoboMME training does NOT crop images, so this creates a 10% "
                "train/eval distribution shift on the current-observation images "
                "(objects near the edges disappear). If this checkpoint was trained "
                "on uncropped images (default for RoboMME), pass `--center_crop=False`."
            )

        print(f"[deploy] Memory setup validated:")
        print(f"  encoder dtype:       {enc_dtype}")
        print(f"  encoder.in_dim:      {enc_w.shape[1]} (= vision_dim {cfg.vision_dim} "
              f"+ pos_hidden_dim {cfg.pos_hidden_dim})" if cfg.use_pos_emb else
              f"  encoder.in_dim:      {enc_w.shape[1]} (= vision_dim {cfg.vision_dim})")
        print(f"  encoder.out_dim:     {enc_w.shape[0]} (= memory_token_dim {cfg.memory_token_dim})")
        print(f"  num_images_in_input: {actual_n_imgs}")

    def _find_checkpoint(self, module_name: str) -> Optional[str]:
        """Find a checkpoint file for a given module name in the pretrained checkpoint dir."""
        ckpt_dir = Path(self.cfg.pretrained_checkpoint)
        if not ckpt_dir.is_dir():
            # It might be a HF hub path; try the parent
            return None
        for f in ckpt_dir.iterdir():
            if f.name.startswith(module_name) and f.is_file():
                return str(f)
        return None

    def _prepare_memory_tokens(self, observation: Dict[str, Any]):
        """Add current observation to memory buffer and produce memory tokens.

        Returns (memory_tokens, memory_mask) as torch tensors, or (None, None).
        """
        if self.memory_buffer is None:
            return None, None

        # Add current frame to buffer
        image = np.array(observation["full_image"], dtype=np.uint8)
        state = np.array(observation.get("state", np.zeros(8)), dtype=np.float32)
        self.memory_buffer.add_step(image, state)

        # Get raw memory embeddings
        memory_img_emb, memory_pos_emb, memory_mask = self.memory_buffer.get_memory()

        # Convert to tensors
        memory_img_emb = torch.from_numpy(memory_img_emb).unsqueeze(0).to(torch.bfloat16).to(self.cfg.device)
        memory_pos_emb = torch.from_numpy(memory_pos_emb).unsqueeze(0).to(torch.bfloat16).to(self.cfg.device)
        memory_mask = torch.from_numpy(memory_mask).unsqueeze(0).to(self.cfg.device)

        # Fuse image_emb + pos_emb → LLM-dim memory tokens
        with torch.no_grad():
            memory_tokens = self.memory_feature_encoder(memory_img_emb, memory_pos_emb)

        return memory_tokens, memory_mask

    def reset_memory(self, payload: Dict[str, Any] = None):
        """Reset memory buffer for a new episode. Optionally add video demo frames."""
        if self.memory_buffer is None:
            return JSONResponse({"status": "no_memory"})

        if self.memory_buffer is not None:
            self.memory_buffer.reset()
            print("[deploy] Memory buffer reset")

        # If payload contains pre-trajectory frames (video demo), add them
        if payload is not None and "images" in payload:
            images = payload["images"]
            states = payload.get("states", [np.zeros(8, dtype=np.float32)] * len(images))
            for img, state in zip(images, states):
                self.memory_buffer.add_step(
                    np.array(img, dtype=np.uint8),
                    np.array(state, dtype=np.float32),
                )
            print(f"[deploy] Added {len(images)} pre-trajectory frames to memory buffer")

        return JSONResponse({"status": "ok"})

    def get_server_action(self, payload: Dict[str, Any]) -> str:
        try:
            if double_encode := "encoded" in payload:
                # Support cases where `json_numpy` is hard to install, and numpy arrays are "double-encoded" as strings
                assert len(payload.keys()) == 1, "Only uses encoded payload!"
                payload = json.loads(payload["encoded"])

            observation = payload
            instruction = observation["instruction"]
            print("[deploy] Received instruction:", instruction)

            # Prepare memory tokens from buffer
            memory_tokens, memory_mask = self._prepare_memory_tokens(observation)

            action = get_vla_action(
                self.cfg,
                self.vla,
                self.processor,
                observation,
                instruction,
                action_head=self.action_head,
                proprio_projector=self.proprio_projector,
                use_film=self.cfg.use_film,
                memory_tokens=memory_tokens,
                memory_mask=memory_mask,
            )

            if double_encode:
                return JSONResponse(json_numpy.dumps(action))
            else:
                return JSONResponse(action)
        except:  # noqa: E722
            logging.error(traceback.format_exc())
            logging.warning(
                "Your request threw an error; make sure your request complies with the expected format:\n"
                "{'observation': dict, 'instruction': str}\n"
            )
            return "error"

    def add_frame(self, payload: Dict[str, Any]):
        """Add a frame to the memory buffer without running inference.

        Used during open-loop action execution so the buffer sees every frame,
        matching training where every timestep is in the buffer.
        """
        if self.memory_buffer is None:
            return JSONResponse({"status": "no_memory"})

        image = np.array(payload["full_image"], dtype=np.uint8)
        state = np.array(payload.get("state", np.zeros(8)), dtype=np.float32)
        self.memory_buffer.add_step(image, state)
        return JSONResponse({"status": "ok", "step_idx": self.memory_buffer.step_idx})

    def run(self, host: str = "0.0.0.0", port: int = 8777) -> None:
        self.app = FastAPI()
        self.app.post("/act")(self.get_server_action)
        self.app.post("/reset")(self.reset_memory)
        self.app.post("/add_frame")(self.add_frame)
        uvicorn.run(self.app, host=host, port=port)


@dataclass
class DeployConfig:
    # fmt: off

    # Server Configuration
    host: str = "0.0.0.0"                                               # Host IP Address
    port: int = 8777                                                    # Host Port
    device: str = "cuda:0"                                              # Device

    #################################################################################################################
    # Model-specific parameters
    #################################################################################################################
    model_family: str = "openvla"                    # Model family
    pretrained_checkpoint: Union[str, Path] = ""     # Pretrained checkpoint path

    use_l1_regression: bool = True                   # If True, uses continuous action head with L1 regression objective
    use_diffusion: bool = False                      # If True, uses continuous action head with diffusion modeling objective (DDIM)
    num_diffusion_steps_train: int = 50              # (When `diffusion==True`) Number of diffusion steps used for training
    num_diffusion_steps_inference: int = 50          # (When `diffusion==True`) Number of diffusion steps used for inference
    use_film: bool = False                           # If True, uses FiLM to infuse language inputs into visual features
    num_images_in_input: int = 3                     # Number of images in the VLA input (default: 3)
    use_proprio: bool = True                         # Whether to include proprio state in input

    center_crop: bool = True                         # Center crop? (if trained w/ random crop image aug)

    lora_rank: int = 32                              # Rank of LoRA weight matrix (MAKE SURE THIS MATCHES TRAINING!)

    unnorm_key: Union[str, Path] = ""                # Action un-normalization key
    use_relative_actions: bool = False               # Whether to use relative actions (delta joint angles)

    load_in_8bit: bool = False                       # (For OpenVLA only) Load with 8-bit quantization
    load_in_4bit: bool = False                       # (For OpenVLA only) Load with 4-bit quantization

    # Memory configuration
    memory_config: Optional[str] = None              # Path to memory YAML config (e.g., "perceptual-framesamp-context.yaml")

    #################################################################################################################
    # Utils
    #################################################################################################################
    seed: int = 7                                    # Random Seed (for reproducibility)
    # fmt: on


@draccus.wrap()
def deploy(cfg: DeployConfig) -> None:
    server = OpenVLAServer(cfg)
    server.run(cfg.host, port=cfg.port)


if __name__ == "__main__":
    deploy()

"""
Offline LoRA merge for OpenVLA-OFT (memory-augmented variant).

Given a training checkpoint directory produced by `finetune.py` with
`merge_lora_during_training=False`, this script:

  1. Loads the base OpenVLA model (frozen vision encoder included).
  2. Loads the LoRA adapter from `<checkpoint>/lora_adapter/` and merges it
     into the base model.
  3. Strips the `original_layer.` prefix from adapter keys that arose because
     `wrap_llama_with_memory` re-parented Llama decoder layers after LoRA was
     applied (only matters for the perceptual-modulation experiment).
  4. Saves the merged OpenVLA back into `<checkpoint>/` (alongside the sidecar
     `action_head`, `proprio_projector`, `memory_modules`, `memory_feature_encoder`
     `.pt` files, which are left untouched for the eval loader to pick up).

Usage:
    python vla-scripts/merge_lora_weights_and_save.py \
        --base_checkpoint openvla/openvla-7b \
        --lora_finetuned_checkpoint_dir runs/<run_id>--<step>_chkpt
"""

import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import draccus
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor


@dataclass
class ConvertConfig:
    base_checkpoint: Union[str, Path] = ""
    lora_finetuned_checkpoint_dir: Union[str, Path] = ""


def _maybe_rekey_adapter(adapter_dir: Path) -> Path:
    """If adapter keys contain `original_layer.` (from memory-wrap-after-LoRA),
    rewrite them into a temp dir so they line up with the un-wrapped base model.

    Returns the directory to load the adapter from (original or temp)."""
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.exists():
        return adapter_dir  # nothing to do

    state = load_file(str(st_path))
    needs_rekey = any("original_layer." in k for k in state.keys())
    if not needs_rekey:
        return adapter_dir

    print("[merge] Detected `original_layer.` prefix in adapter keys → rewriting.")
    new_state = {k.replace("original_layer.", ""): v for k, v in state.items()}

    tmp_dir = Path(tempfile.mkdtemp(prefix="lora_rekey_"))
    # Copy every non-weight file as-is (adapter_config.json, etc.)
    for f in adapter_dir.iterdir():
        if f.name == "adapter_model.safetensors":
            continue
        shutil.copy2(f, tmp_dir / f.name)
    save_file(new_state, str(tmp_dir / "adapter_model.safetensors"))
    return tmp_dir


@draccus.wrap()
def main(cfg: ConvertConfig) -> None:
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    ckpt_dir = Path(cfg.lora_finetuned_checkpoint_dir)
    adapter_dir = ckpt_dir / "lora_adapter"
    assert adapter_dir.exists(), f"No lora_adapter/ under {ckpt_dir}"

    print(f"[merge] Loading base model: {cfg.base_checkpoint}")
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.base_checkpoint,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    load_from = _maybe_rekey_adapter(adapter_dir)

    print("[merge] Merging LoRA weights into base model...")
    t0 = time.time()
    merged = PeftModel.from_pretrained(vla, str(load_from)).to("cuda")
    merged = merged.merge_and_unload()
    merged.save_pretrained(str(ckpt_dir))
    print(f"[merge] Done in {time.time() - t0:.1f}s → {ckpt_dir}")

    sidecars = sorted(p.name for p in ckpt_dir.glob("*_checkpoint.pt"))
    if sidecars:
        print("[merge] Sidecar files preserved (loaded at eval time):")
        for name in sidecars:
            print(f"          {name}")

    if load_from != adapter_dir:
        shutil.rmtree(load_from, ignore_errors=True)


if __name__ == "__main__":
    main()

# Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success

**Project website: https://openvla-oft.github.io/**

**Paper: https://arxiv.org/abs/2502.19645**

**Summary video: https://youtu.be/T3Zkkr_NTSA**

## RoboMME Memory-Augmented Adaptation

This fork adapts OpenVLA-OFT for **memory-augmented** policy learning on the
[RoboMME](https://github.com/RoboMME/robomme_policy_learning) benchmark. On top of upstream OpenVLA-OFT it adds:

- **New `ROBOMME` platform** auto-detected in `prismatic/vla/constants.py` (20-step action chunk, 8-dim action, q99 normalization), evaluated with two camera views (third-person + wrist) and proprioception.
- **A pluggable memory framework** (`prismatic/memory/`, `prismatic/models/memory/`) selected via a single `--memory_config` YAML. Seven shipped configs in `prismatic/memory/configs/`:
  - `none` — no-memory baseline (apples-to-apples).
  - **Symbolic**: `symbolic-simple-subgoal`, `symbolic-grounded-subgoal` — subgoals injected as natural-language tokens (context integration).
  - **Perceptual**: `perceptual-{framesamp,tokendrop}-{context,modulation}` — precomputed visual memory tokens added as extra context, or FiLM-modulated at action-token positions.
- **Memory dataset preprocessing** (`scripts/build_openvla_memory_dataset.py`): precomputes frozen-backbone visual memory tokens + 3D positional embeddings from raw RoboMME HDF5.
- **Memory-aware training / serving / eval**: `vla-scripts/finetune.py` and `vla-scripts/deploy.py` take `--memory_config`; `experiments/robot/robomme/run_robomme_eval.py` is an HTTP eval client with oracle / QwenVL / Gemini / MemER subgoal predictors.
- **Ready-to-run Slurm scripts** for every variant in `scripts/slurm/`.

Training uses LoRA (rank 32) + L1-regression action head, AdamW, bf16, on a frozen
LLaMA-2-7B backbone (the inner ViT is additionally frozen for perceptual-memory
variants so current-observation features match the precomputed memory features).
Evaluation runs as a two-environment client/server (server: `openvla-oft` env,
client: `robomme` env). See **[RoboMME Training and Evaluation](#robomme-training-and-evaluation)**
below for the full step-by-step.

## System Requirements

Inference:
* 1 GPU with ~16 GB VRAM for LIBERO sim benchmark tasks
* 1 GPU with ~18 GB VRAM for ALOHA robot tasks

Training:
* Between 1-8 GPUs with 27-80 GB, depending on the desired training setup (with default bfloat16 data type). See [this FAQ on our project website](https://openvla-oft.github.io/#train-compute) for details.

## Quick Start

First, set up a conda environment (see instructions in [SETUP.md](SETUP.md)).

Then, run the Python script below to download a pretrained OpenVLA-OFT checkpoint and run inference to generate an action chunk:

```python
import pickle
from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM

# Instantiate config (see class GenerateConfig in experiments/robot/libero/run_libero_eval.py for definitions)
cfg = GenerateConfig(
    pretrained_checkpoint = "moojink/openvla-7b-oft-finetuned-libero-spatial",
    use_l1_regression = True,
    use_diffusion = False,
    use_film = False,
    num_images_in_input = 2,
    use_proprio = True,
    load_in_8bit = False,
    load_in_4bit = False,
    center_crop = True,
    num_open_loop_steps = NUM_ACTIONS_CHUNK,
    unnorm_key = "libero_spatial_no_noops",
)

# Load OpenVLA-OFT policy and inputs processor
vla = get_vla(cfg)
processor = get_processor(cfg)

# Load MLP action head to generate continuous actions (via L1 regression)
action_head = get_action_head(cfg, llm_dim=vla.llm_dim)

# Load proprio projector to map proprio to language embedding space
proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)

# Load sample observation:
#   observation (dict): {
#     "full_image": primary third-person image,
#     "wrist_image": wrist-mounted camera image,
#     "state": robot proprioceptive state,
#     "task_description": task description,
#   }
with open("experiments/robot/libero/sample_libero_spatial_observation.pkl", "rb") as file:
    observation = pickle.load(file)

# Generate robot action chunk (sequence of future actions)
actions = get_vla_action(cfg, vla, processor, observation, observation["task_description"], action_head, proprio_projector)
print("Generated action chunk:")
for act in actions:
    print(act)
```

## Installation

See [SETUP.md](SETUP.md) for instructions on setting up the conda environment.

## Training and Evaluation

See [LIBERO.md](LIBERO.md) for fine-tuning/evaluating on LIBERO simulation benchmark task suites.

See [ALOHA.md](ALOHA.md) for fine-tuning/evaluating on real-world ALOHA robot tasks.

### RoboMME Training and Evaluation

Fine-tune and evaluate OpenVLA-OFT on [RoboMME](https://github.com/RoboMME/robomme_policy_learning) with memory-augmented training.

#### Step 1: Data Preprocessing

Preprocess raw HDF5 RoboMME data into training-ready format with precomputed visual token embeddings from OpenVLA's frozen vision backbone (SigLIP + DINOv2 fused, 2176-dim pre-projector):

```bash
python scripts/build_openvla_memory_dataset.py \
  --raw_data_path data/robomme_data_h5 \
  --preprocessed_data_path /data/daiyp/openvla-oft/data/robomme_preprocessed_openvla \
  --vla_path /home/daiyp/openvla-oft/openvla-7b \
  --batch_size 32 \
  --num_transform_workers 8 \
  --num_write_workers 8
```

`batch_size` / `num_transform_workers` / `num_write_workers` govern GPU batch, CPU image-transform parallelism, and async `.npz` write parallelism respectively — scale with the machine.

This produces the following structure under `preprocessed_data_path/`:
```
├── meta/
│   ├── stats.json
│   └── dataset_statistics.json        (action/proprio quantiles for normalization)
├── data/*.pkl                         (per execution-step samples)
└── features/episode_*/
    ├── token_emb_*.npz                (precomputed visual tokens)
    └── kept_indices.json              (token dropping indices)
```

Each `.npz` contains:
- `image_emb_64`: `(num_views, 64, 2176)` as `uint16` — bit-identical view of `bfloat16` (for token dropping)
- `image_emb_16`: `(num_views, 16, 2176)` as `uint16` — same encoding (for frame sampling)
- `state_emb`:    `(state_dim,)` as `float32`

Storing `bfloat16` as `uint16` skips pickle serialization (pure NumPy), roughly halves per-sample file size, and preserves exact bit-level values. The dataset loader reinterprets the bits as `bfloat16` via `torch.from_numpy(u16.view(np.int16)).view(torch.bfloat16)`. Positional embeddings are **not** saved — they are precomputed on-the-fly per worker at dataset init (`<100 MB`, shared across all steps).

#### Step 2: Fine-Tuning

Three supported experiment setups for RoboMME, all using the same preprocessed dataset and LoRA + L1 regression.

**Camera-view policy** (applied consistently across all three experiments below):
- **Current-observation path** — both views: `--num_images_in_input 2` feeds `full_image` (front) + `wrist_image` concatenated along channels to the vision backbone.
- **Memory path** — front only: memory tokens are precomputed separately by `build_openvla_memory_dataset.py` using the front camera, so `memory_config.num_views=1` (the default in every shipped config). Mixing memory views would require re-running preprocessing with a different `num_views` AND rebuilding the 3D pos-emb cache.

**1. No-memory baseline.** Uses `none.yaml` so the RoboMME loader skips both symbolic and perceptual memory paths (apples-to-apples comparison with the memory variants).

```bash
torchrun --standalone --nnodes 1 --nproc-per-node NUM_GPUS vla-scripts/finetune.py \
  --vla_path /home/daiyp/openvla-oft/openvla-7b \
  --run_root_dir runs/robomme \
  --memory_config none.yaml \
  --memory_data_dir /data/daiyp/openvla-oft/data/robomme_preprocessed_openvla \
  --use_l1_regression True --use_diffusion False --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --batch_size 8 --lora_rank 32 \
  --merge_lora_during_training False \
  --save_freq 10000 --run_id_note baseline-nomem
```

**2. Perceptual memory — frame sampling + modulation.** Memory tokens are fused image + 3D pos embeddings, cross-attended at every Llama decoder layer at action-token positions only. The inner vision backbone is auto-frozen so current-observation features stay consistent with precomputed memory features.

```bash
torchrun --standalone --nnodes 1 --nproc-per-node NUM_GPUS vla-scripts/finetune.py \
  --vla_path /home/daiyp/openvla-oft/openvla-7b \
  --run_root_dir runs/robomme \
  --memory_config perceptual-framesamp-modulation.yaml \
  --memory_data_dir /data/daiyp/openvla-oft/data/robomme_preprocessed_openvla \
  --use_l1_regression True --use_diffusion False --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --batch_size 8 --lora_rank 32 \
  --merge_lora_during_training False \
  --save_freq 10000 --run_id_note framesamp-mod
```

**3. Symbolic memory — grounded subgoal.** Per-step grounded subgoal (with coordinate tokens like `at <x, y>`) is prepended to the task description; no visual memory tokens.

```bash
torchrun --standalone --nnodes 1 --nproc-per-node NUM_GPUS vla-scripts/finetune.py \
  --vla_path /home/daiyp/openvla-oft/openvla-7b \
  --run_root_dir runs/robomme \
  --memory_config symbolic-grounded-subgoal.yaml \
  --memory_data_dir /data/daiyp/openvla-oft/data/robomme_preprocessed_openvla \
  --use_l1_regression True --use_diffusion False --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --batch_size 8 --lora_rank 32 \
  --merge_lora_during_training False \
  --save_freq 10000 --run_id_note grounded-sg
```

All three use `--merge_lora_during_training False`. Each checkpoint directory (`runs/robomme/<run_id>--<step>_chkpt`) then contains only:
- `lora_adapter/`                    — peft adapter
- `action_head--<step>_checkpoint.pt`
- `proprio_projector--<step>_checkpoint.pt`
- (modulation only) `memory_modules--<step>_checkpoint.pt`, `memory_feature_encoder--<step>_checkpoint.pt`

Merge offline once training is done (see Step 2.5). Additional memory configs available in `prismatic/memory/configs/`: `symbolic-simple-subgoal`, `perceptual-framesamp-context`, `perceptual-tokendrop-context`, `perceptual-tokendrop-modulation`.

#### Step 2.5: Offline LoRA Merge

Merge the LoRA adapter into the base OpenVLA weights (with frozen visual encoder) and preserve the sidecar `.pt` files in place:

```bash
python vla-scripts/merge_lora_weights_and_save.py \
  --base_checkpoint /home/daiyp/openvla-oft/openvla-7b \
  --lora_finetuned_checkpoint_dir runs/robomme/<run_id>--<step>_chkpt
```

The script:
1. Loads the base OpenVLA checkpoint (frozen vision encoder included).
2. Loads the LoRA adapter from `<ckpt>/lora_adapter/` and calls `peft.merge_and_unload()`.
3. For modulation runs, auto-strips any `original_layer.` prefix from adapter keys that arose because `wrap_llama_with_memory` re-parented Llama decoder layers after LoRA was applied.
4. Writes the merged OpenVLA weights back to `<ckpt>/`, alongside the untouched sidecar files that the eval loader picks up at run time.

#### Step 3: Evaluation

Evaluate a trained model on RoboMME using an HTTP client-server setup (two separate terminals/envs).

**Terminal 1 — Start VLA server** (openvla-oft env):
```bash
python vla-scripts/deploy.py \
  --pretrained_checkpoint <CKPT_PATH> \
  --unnorm_key robomme \
  --use_l1_regression True \
  --num_images_in_input 2 \
  --use_proprio True \
  --center_crop False
```

**Terminal 2 — Run RoboMME evaluation** (robomme env):
```bash
cd experiments/robot/robomme
python run_robomme_eval.py \
  --host 0.0.0.0 --port 8777 \
  --use_oracle True --subgoal_type simple_subgoal \
  --save_dir runs/robomme_eval
```

Key flags for `run_robomme_eval.py`:
- `--use_oracle / --use_gemini / --use_qwenvl / --use_memer`: subgoal predictor selection
- `--subgoal_type`: `simple_subgoal` or `grounded_subgoal`
- `--only_tasks`: comma-separated task names to evaluate (e.g. `BinFill,MoveCube`)
- `--num_open_loop_steps`: actions to execute per server query (default 16)
- `--max_steps`: max steps per episode (default 1300)

Results are saved to `<save_dir>/progress.json` (per-episode) and `<save_dir>/log.json` (final success rates).

## Support

If you run into any issues, please open a new GitHub issue. If you do not receive a response within 2 business days, please email Moo Jin Kim (moojink@cs.stanford.edu) to bring the issue to his attention.

## Citation

If you use our code in your work, please cite [our paper](https://arxiv.org/abs/2502.19645):

```bibtex
@article{kim2025fine,
  title={Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success},
  author={Kim, Moo Jin and Finn, Chelsea and Liang, Percy},
  journal={arXiv preprint arXiv:2502.19645},
  year={2025}
}
```

# RoboMME Memory-Augmented Adaptation

This adapts OpenVLA-OFT for **memory-augmented** policy learning on the
[RoboMME](https://github.com/RoboMME/robomme_benchmark) benchmark. On top of
upstream OpenVLA-OFT it adds:

- **New `ROBOMME` platform** auto-detected in `prismatic/vla/constants.py`
  (20-step action chunk, 8-dim action, q01/q99 normalization), evaluated with
  two camera views (third-person + wrist) and proprioception.
- **A pluggable memory framework** (`prismatic/memory/`, `prismatic/models/memory/`)
  selected by a single `--memory_config` YAML.
- **Memory dataset preprocessing** (`scripts/build_openvla_memory_dataset.py`):
  precomputes frozen-backbone visual memory tokens + 3D positional embeddings.
- **Memory-aware training / serving / eval**: `vla-scripts/finetune.py` and
  `vla-scripts/deploy.py` take `--memory_config`;
  `experiments/robot/robomme/run_robomme_eval.py` is an HTTP eval client with
  oracle / QwenVL / Gemini / MemER subgoal predictors.
- **Ready-to-run Slurm scripts** for every variant in `scripts/slurm/`.

Training uses LoRA (rank 32) + an L1-regression action head, AdamW, bf16, on a
frozen LLaMA-2-7B backbone (the inner ViT is additionally frozen for
perceptual-memory variants so current-observation features match the
precomputed memory features).

### Memory configs (`prismatic/memory/configs/`)

| Config | Family | What it does |
|---|---|---|
| `symbolic-simple-subgoal.yaml` | Symbolic | Plain-language subgoal prepended to the prompt. |
| `symbolic-grounded-subgoal.yaml` | Symbolic | Subgoal with coordinate tokens (`at <x, y>`) prepended to the prompt. |
| `perceptual-framesamp-context.yaml` | Perceptual | Frame-sampled visual memory tokens added as extra context tokens. |
| `perceptual-tokendrop-context.yaml` | Perceptual | Token-dropped visual memory tokens added as extra context tokens. |
| `perceptual-framesamp-modulation.yaml` | Perceptual | Frame-sampled memory FiLM-modulated at action-token positions. |
| `perceptual-tokendrop-modulation.yaml` | Perceptual | Token-dropped memory FiLM-modulated at action-token positions. |

---

## Setup

Set up the `openvla-oft` conda/micromamba env per [SETUP.md](SETUP.md), and
install RoboMME as in
[MME-VLA-Suite](https://github.com/RoboMME/robomme_policy_learning/tree/main/examples/robomme).
Evaluation uses two environments: the VLA server runs in `openvla-oft`, the
RoboMME client in `robomme`.

Paths below are relative to the repo root; `openvla-7b` is the local base
OpenVLA-OFT checkpoint.

---

## Step 1: Data

### Option A — Download the preprocessed dataset (recommended)

```bash
huggingface-cli download Yinpei/robomme_data_preprocessed_openvla_oft \
  --repo-type dataset \
  --local-dir data/robomme_preprocessed_openvla
```

Dataset: <https://huggingface.co/datasets/Yinpei/robomme_data_preprocessed_openvla_oft>

### Option B — Preprocess from raw HDF5

Convert raw RoboMME HDF5 into training-ready samples with precomputed visual
token embeddings from OpenVLA's frozen vision backbone (SigLIP + DINOv2 fused,
2176-dim pre-projector):

```bash
python scripts/build_openvla_memory_dataset.py \
  --raw_data_path data/robomme_data_h5 \
  --preprocessed_data_path data/robomme_preprocessed_openvla \
  --vla_path openvla-7b \
  --batch_size 32 --num_transform_workers 8 --num_write_workers 8
```

`batch_size` / `num_transform_workers` / `num_write_workers` govern GPU batch,
CPU image-transform parallelism, and async `.npz` write parallelism — scale to
the machine.

**Output layout** (`data/robomme_preprocessed_openvla/`):

```
├── meta/
│   ├── stats.json
│   └── dataset_statistics.json    # action/proprio q01/q99 for normalization
├── data/*.pkl                     # per execution-step samples
└── features/episode_*/
    ├── token_emb_*.npz            # precomputed visual tokens
    └── kept_indices.json          # token-dropping indices
```

Each `.npz` holds: `image_emb_64` `(num_views, 64, 2176)` and `image_emb_16`
`(num_views, 16, 2176)` as `uint16` (a bit-identical view of `bfloat16`, for
token-dropping and frame-sampling respectively), and `state_emb` `(state_dim,)`
as `float32`. Storing bf16 as uint16 skips pickle, halves file size, and is
bit-exact; the loader reinterprets it via
`torch.from_numpy(u16.view(np.int16)).view(torch.bfloat16)`. Positional
embeddings are **not** saved — they are recomputed per worker at dataset init
(<100 MB, shared across steps).

---

## Step 2: Fine-Tuning

**Camera-view policy** (all variants): the current-observation path uses both
views (`--num_images_in_input 2` → front + wrist); the memory path uses the
front view only (memory tokens were precomputed at `num_views=1`, the default in
every shipped config). Changing memory views requires re-running Step 1 Option B
with a different `--num_views`.

Run the parameterized command below, filling `<CONFIG>` / `<BATCH>` / `<LR>` /
`<MAX_STEPS>` from the table:

```bash
torchrun --standalone --nnodes 1 --nproc-per-node NUM_GPUS vla-scripts/finetune.py \
  --vla_path openvla-7b \
  --run_root_dir runs/robomme \
  --memory_config <CONFIG> \
  --memory_data_dir data/robomme_preprocessed_openvla \
  --use_l1_regression True --use_diffusion False --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --batch_size <BATCH> --lora_rank 32 \
  --merge_lora_during_training False \
  --learning_rate <LR> --max_steps <MAX_STEPS> --save_freq 10000 \
  --run_id_note <NOTE>
```

| Variant | `<CONFIG>` | `<BATCH>` (per GPU) | `<LR>` |
|---|---|---|---|
| Symbolic (simple / grounded) | `symbolic-*-subgoal.yaml` | 16 | `5e-4` |
| Perceptual + context | `perceptual-*-context.yaml` | 12 | `5e-4` |
| Perceptual + modulation | `perceptual-*-modulation.yaml` | 12 | `1e-4` |

The exact per-variant Slurm scripts are in `scripts/slurm/` (2× GPU DDP).

Because `--merge_lora_during_training False`, each checkpoint dir
(`runs/robomme/<run_id>--<step>_chkpt`) contains only:

- `lora_adapter/` — peft adapter
- `action_head--<step>_checkpoint.pt`
- `proprio_projector--<step>_checkpoint.pt`
- (modulation only) `memory_modules--<step>_checkpoint.pt`,
  `memory_feature_encoder--<step>_checkpoint.pt`


Our trained OpenVLA-OFT checkpoints are available <https://huggingface.co/Yinpei/robomme_openvlaoft>

---

## Step 3: Offline LoRA Merge

Merge the LoRA adapter into the base weights (frozen visual encoder included),
preserving the sidecar `.pt` files in place:

```bash
python vla-scripts/merge_lora_weights_and_save.py \
  --base_checkpoint openvla-7b \
  --lora_finetuned_checkpoint_dir runs/robomme/<run_id>--<step>_chkpt
```

It loads the base checkpoint, applies `peft.merge_and_unload()`, auto-strips any
`original_layer.` prefix introduced by `wrap_llama_with_memory` (modulation
runs), and writes merged weights back into `<ckpt>/` next to the untouched
sidecar files.

---

## Step 4: Evaluation

Two terminals / two envs.

**Terminal 1 — VLA server** (`openvla-oft` env):

```bash
python vla-scripts/deploy.py \
  --pretrained_checkpoint <CKPT_PATH> \
  --memory_config <CONFIG> \
  --unnorm_key robomme \
  --use_l1_regression True --use_film False \
  --num_images_in_input 2 --use_proprio True \
  --center_crop False --lora_rank 32 \
  --host 0.0.0.0 --port 8777
```

**Terminal 2 — RoboMME client** (`robomme` env):

```bash
cd experiments/robot/robomme
python run_robomme_eval.py \
  --host 0.0.0.0 --port 8777 \
  --policy_name openvla_oft --save_dir runs/evaluation
```

For symbolic configs, add a subgoal predictor and type, e.g.
`--use_qwenvl True --subgoal_type grounded_subgoal`.

Key client flags:

- `--use_oracle / --use_gemini / --use_qwenvl / --use_memer` — subgoal predictor
- `--subgoal_type` — `simple_subgoal` or `grounded_subgoal`
- `--only_tasks` — comma-separated subset (e.g. `BinFill,MoveCube`)
- `--num_open_loop_steps` — actions executed per server query (default 16)
- `--max_steps` — max steps per episode (default 1300)

Results are written to `<save_dir>/.../log.json` (final success rates) and
`progress.json` (per-episode).

> Eval is **deterministic**: the L1 action head is a plain forward pass (no
> diffusion sampling) and RoboMME test episodes are fixed, so a single run
> reproduces exactly.

---

## Results

Success rate (%) on the 16 RoboMME tasks across 4 suites. Symbolic variants use
the **QwenVL** subgoal predictor. Single deterministic eval (seed 42). Memory
variants evaluated at training step 110k.

| Suite | Task | SimpleSG +QwenVL | GroundSG +QwenVL | FrameSamp +Context | TokenDrop +Context |
|---|---|---|---|---|---|
| Counting | BinFill | 48 | 44 | 6 | 16 |
| Counting | PickXtimes | 50 | 40 | 10 | 14 |
| Counting | SwingXtimes | 20 | 16 | 2 | 6 |
| Counting | StopCube | 2 | 0 | 0 | 0 |
| Permanence | VideoUnmask | 22 | 46 | 6 | 12 |
| Permanence | ButtonUnmask | 0 | 2 | 0 | 0 |
| Permanence | VideoUnmaskSwap | 24 | 22 | 8 | 8 |
| Permanence | ButtonUnmaskSwap | 2 | 0 | 0 | 0 |
| Reference | PickHighlight | 22 | 18 | 10 | 10 |
| Reference | VideoRepick | 34 | 20 | 4 | 8 |
| Reference | VideoPlaceButton | 30 | 32 | 20 | 20 |
| Reference | VideoPlaceOrder | 18 | 24 | 18 | 16 |
| Imitation | MoveCube | 48 | 26 | 26 | 18 |
| Imitation | InsertPeg | 2 | 2 | 0 | 0 |
| Imitation | PatternLock | 14 | 12 | 14 | 6 |
| Imitation | RouteStick | 10 | 8 | 28 | 12 |
| **Overall** | | **21.63** | **19.50** | **9.50** | **9.13** |


---
> This is only a **basic adaptation** of OpenVLA-OFT to RoboMME. We currently
> evaluate memory-as-context only (memory-as-expert/modulation don't fit
> OpenVLA's single-transformer backbone well), and we find OpenVLA-OFT tends to
> ignore the grounding information in subgoals and is not as capable as π0.5 on
> RoboMME tasks. If you obtain better results with OpenVLA-OFT, do not hesitate
> to submit your models following [this guideline](https://github.com/RoboMME/robomme_benchmark?tab=readme-ov-file#-submit-your-models).


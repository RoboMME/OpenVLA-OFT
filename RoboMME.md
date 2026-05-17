# RoboMME Memory-Augmented Adaptation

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
#!/bin/bash

#SBATCH --job-name=openvla-oft-robomme-simpleSG_prior_long
#SBATCH --account=<SLURM_ACCOUNT>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --gpus-per-node=2
#SBATCH --mem=280G
#SBATCH --time=2-00:00:00
#SBATCH --output=<REPO_ROOT>/slurm_logs/%x-%j.log
#SBATCH --mail-user=<YOUR_EMAIL>
#SBATCH --mail-type=BEGIN,END
#SBATCH --exclude=gpua083

source ~/.bashrc
micromamba activate openvla_oft 
cd <REPO_ROOT>

export WANDB_API_KEY=<WANDB_API_KEY>

torchrun --standalone --nnodes 1 --nproc-per-node 2 vla-scripts/finetune.py \
--vla_path <REPO_ROOT>/openvla-7b \
--run_root_dir runs/simpleSG_prior_long \
--memory_config symbolic-simple-subgoal.yaml \
--memory_data_dir data/robomme_preprocessed_openvla \
--use_l1_regression True --use_diffusion False --use_film False \
--num_images_in_input 2 --use_proprio True \
--batch_size 16 --lora_rank 32 \
--merge_lora_during_training False \
--max_steps 160005 --save_freq 10000 \
--run_id_note simpleSG_prior_long \
--wandb_entity=<WANDB_ENTITY> \
--wandb_project=openvlaoft_robomme \
--resume True --resume_step 130000
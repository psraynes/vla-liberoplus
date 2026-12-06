# Shared settings for the TurboVLA instruction-rewording experiment (docs/plans/PLAN_turbovla_reword.md).
# Sourced by every script in this folder. Reuses the fine-tuning pipeline's settings and helpers.
source "$HOME/finetune_lp/common.sh"      # TV, DS_DIR, STATS, STATS_KEY, LP_EXEC, SIF, KIT, BASE_EVAL, latest_step, ...
RW=$HOME/turbovla_reword                   # this folder on Turing: scripts, logs/, jobs.env, pipeline.log
RW_WORK=/scratch/$USER/turbovla_reword     # checkpoints: R/, C/, smoke/
# Start point: the evaluated fine-tuned model (step-17,500 EMA weights, under model_state_dict), made by
# cluster/hf_release/strip_ckpt.sbatch. Loaded as weights only: fresh optimizer, scheduler and EMA, step counter 0.
INIT_CKPT=/scratch/$USER/hf_release/turbovla-liberoplus/turbovla_liberoplus.pth
REWORD_TABLE=$RW/instruction_reword_v1.json
RW_STEPS=17500                             # 1 more epoch, as the first fine-tune
RW_SEED=43                                 # data-order seed, the same for R and C (the first fine-tune used 42)
FT_CLEAN=$HOME/lp_t1_turbovla_clean        # existing clean-instruction run of the fine-tuned model (config reference)

plog() {
  local line="[$(date '+%a %F %T')] ${SLURM_JOB_NAME:-login}(${SLURM_JOB_ID:-}) $*"
  echo "$line" >> "$RW/pipeline.log"
  echo "$line"
}

# Rewording settings, exported for run R only (read by patches/TurboVLA/0002 in the data loader).
reword_env() {
  export TURBOVLA_REWORD_TABLE=$REWORD_TABLE TURBOVLA_REWORD_PROB=0.5 TURBOVLA_REWORD_SEED=1000 \
         TURBOVLA_REWORD_BERT_PATH=$TV/pretrained/bert-base-uncased TURBOVLA_REWORD_MAX_TOKENS=21
}

# Same recipe as the first fine-tune (cluster/finetune_lp/common.sh train_cmd), starting from INIT_CKPT.
# Args: checkpoint dir, max steps, save every N steps, seed.
rw_train_cmd() {
  local dir=$1 steps=$2 save=$3 seed=$4 mode=model
  ls "$dir"/turbovla_step_*.pth 2>/dev/null | grep -qv '_step_0.pth$' && mode=all
  echo torchrun --standalone --nproc_per_node=2 "$TV/experiments/libero/train.py" \
    --dataset_dir "$DS_DIR" --dataset_dirs "$DS_DIR" \
    --stats_path "$STATS" --stats_key "$STATS_KEY" \
    --text_layout_path "$TV/experiments/libero/configs/online_text_layout.json" \
    --dinov3_path "$TV/pretrained/dinov3-vitb16-pretrain-lvd1689m" \
    --bert_path "$TV/pretrained/bert-base-uncased" \
    --pretrained_init_ckpt "$INIT_CKPT" \
    --no_require_feature_enhancer_preload --no_load_text_projection_from_init --no_require_text_proj_preload \
    --checkpoint_dir "$dir" --resume_mode "$mode" \
    --batch_size 32 --grad_accum_steps 2 \
    --lr 5e-5 --warmup_steps 1000 --lr_schedule_steps "$RW_STEPS" --min_lr_ratio 1.0 \
    --dinov3_precision bf16_autocast --max_steps "$steps" --save_steps "$save" --seed "$seed" --num_workers 4
}

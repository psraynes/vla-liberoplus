#!/bin/bash
# Set up the evaluation folders and submit the whole rewording experiment as one dependency chain (11 jobs):
#   smoke (2 GPUs) -> train R (2 GPUs) -> train C (2 GPUs)
#                     train R -> LIBERO-Plus official, all 10,030 (2 x 1 GPU) + clean, 8,493 affected (2 x 1 GPU)
#                                + standard LIBERO (1 GPU)
#                     train C -> LIBERO-Plus clean, all 10,030 (2 x 1 GPU) + standard LIBERO (1 GPU)
# (R's Language results come from its official run; C needs them from its clean run, so C runs all 10,030 tasks.)
# The account's 2-GPU limit makes these run a few at a time; pending jobs just wait.
# Login node:  bash ~/turbovla_reword/submit.sh            (job IDs -> ~/turbovla_reword/jobs.env)
#              DRY_RUN=1 bash ~/turbovla_reword/submit.sh  (set up folders, print the sbatch commands, submit nothing)
set -euo pipefail
source "$HOME/turbovla_reword/common.sh"
cd "$RW"; mkdir -p logs
JOBS=$RW/jobs.env
CK_R=$RW_WORK/R/checkpoints/turbovla_step_$RW_STEPS.pth
CK_C=$RW_WORK/C/checkpoints/turbovla_step_$RW_STEPS.pth
MAIL=${MAIL_USER:+--mail-user=$MAIL_USER --mail-type=FAIL,END}

# Checks before anything is submitted.
[ -s "$INIT_CKPT" ] || { echo "no start checkpoint $INIT_CKPT"; exit 1; }
[ "$(sha256sum < "$REWORD_TABLE" | cut -d' ' -f1)" = 27a0eae8fbfd58cf6e045fb867b87b754708bfc5afcab1e39f49d6d034d05f55 ] \
  || { echo "$REWORD_TABLE is not the frozen rewording table"; exit 1; }
grep -q "class InstructionReworder" "$TV/turbovla/data/libero_rlds.py" || { echo "patch 0002 is not applied to $TV"; exit 1; }
grep -q '^CLEAN_INSTRUCTION=1' "$FT_CLEAN/config.sh" || { echo "$FT_CLEAN is not a clean-instruction run"; exit 1; }
for f in eval_tasks.py clean_instruction.py adapters/turbovla.py; do
  cmp -s "$KIT/$f" "$FT_CLEAN/$f" || { echo "$KIT/$f differs from the code used for $FT_CLEAN"; exit 1; }
done

# Evaluation folder: kit copy, the reference run's config (same seed and settings), its task plan, no videos.
make_eval_dir() {   # dir, plan.tsv to copy, CLEAN_INSTRUCTION value
  local dir=$1 plan=$2 clean=$3
  if [ -e "$dir" ]; then echo "keeping existing $dir"; return; fi
  mkdir -p "$dir"
  cp -r "$KIT"/. "$dir"/
  rm -rf "$dir/videos" "$dir/__pycache__" "$dir"/results*.jsonl "$dir"/current*.json
  cp "$FT_CLEAN/config.sh" "$dir/config.sh"
  sed -i "s/^CLEAN_INSTRUCTION=.*/CLEAN_INSTRUCTION=$clean/; s/^SAVE_VIDEO=.*/SAVE_VIDEO=0/" "$dir/config.sh"
  cp "$plan" "$dir/plan.tsv"
  echo "set up $dir: $(grep -vc '^#' "$dir/plan.tsv") tasks, CLEAN_INSTRUCTION=$clean"
}
make_eval_dir "$HOME/lp_eval_rwR"       "$BASE_EVAL/plan.tsv" 0   # official instructions, all 10,030
make_eval_dir "$HOME/lp_t1_rwR_clean"   "$FT_CLEAN/plan.tsv"  1   # clean instructions, 8,493 affected
make_eval_dir "$HOME/lp_eval_rwC_clean" "$BASE_EVAL/plan.tsv" 1   # clean instructions, all 10,030 (Language unchanged)

sub() {   # name, then sbatch arguments; prints the command, submits unless DRY_RUN=1, records the job ID
  local name=$1; shift
  echo "+ sbatch $*" >&2
  if [ -n "${DRY_RUN:-}" ]; then echo "DRY_$name"; return; fi
  local id; id=$(sbatch --parsable "$@")
  echo "$name=$id" >> "$JOBS"; echo "$id"
}
lp_eval() {   # name, dir, checkpoint, dependency, time
  local name=$1 dir=$2 ck=$3 dep=$4 t=$5 off
  for off in 0 8; do
    (cd "$dir" && TURBOVLA_CKPT=$ck TOTAL_WORKERS=16 WORKER_OFFSET=$off \
       sub "${name//-/_}_$off" --dependency=afterok:"$dep" --time="$t" --job-name="$name" $MAIL eval_job.sbatch) > /dev/null
  done
}
echo "# submitted $(date '+%F %T')" >> "$JOBS"
SMOKE=$(sub smoke $MAIL "$RW/smoke.sbatch")
TRAIN_R=$(RUN=R sub train_R --dependency=afterok:"$SMOKE" $MAIL "$RW/train.sbatch")
TRAIN_C=$(RUN=C sub train_C --dependency=afterok:"$TRAIN_R" $MAIL "$RW/train.sbatch")
lp_eval rw-lpR-official "$HOME/lp_eval_rwR"     "$CK_R" "$TRAIN_R" 06:00:00
lp_eval rw-lpR-clean    "$HOME/lp_t1_rwR_clean" "$CK_R" "$TRAIN_R" 05:00:00
lp_eval rw-lpC-clean    "$HOME/lp_eval_rwC_clean" "$CK_C" "$TRAIN_C" 06:00:00
MODEL=reword_R CKPT=$CK_R sub std_R --dependency=afterok:"$TRAIN_R" --time=03:00:00 --job-name=rw-std-R $MAIL \
  "$HOME/finetune_lp/libero_std.sbatch" > /dev/null
MODEL=reword_C CKPT=$CK_C sub std_C --dependency=afterok:"$TRAIN_C" --time=03:00:00 --job-name=rw-std-C $MAIL \
  "$HOME/finetune_lp/libero_std.sbatch" > /dev/null
[ -n "${DRY_RUN:-}" ] && echo "dry run: nothing submitted" || { echo "submitted; job IDs in $JOBS"; tail -12 "$JOBS"; }

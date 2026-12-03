#!/bin/bash
# Train run R (rewording) or C (control): 1 more epoch (17,500 steps, global batch 128) from the fine-tuned
# TurboVLA. Identical except that R sets the rewording variables. Checkpoint every 500 steps; near the time limit it
# requeues itself (at most twice) and resumes from the latest checkpoint. Keeps the newest 2 plus every 5,000th.
#   RUN=R sbatch train.sbatch      RUN=C sbatch train.sbatch      (submit.sh does this)
#SBATCH --job-name=rw-train
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:2
#SBATCH --time=07:00:00
#SBATCH --output=logs/%x_%j.log
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -uo pipefail
source "$HOME/turbovla_reword/common.sh"
trap requeue_or_fail USR1
case "${RUN:-}" in R) reword_env ;; C) ;; *) echo "set RUN=R or RUN=C"; exit 1 ;; esac
DIR=$RW_WORK/$RUN/checkpoints
mkdir -p "$DIR"
[ -s "$INIT_CKPT" ] || fail "no start checkpoint $INIT_CKPT"
[ -e "$DIR/turbovla_step_0.pth" ] || ln -s "$INIT_CKPT" "$DIR/turbovla_step_0.pth"
start=$(latest_step "$DIR")
plog "run $RUN started on $(hostname) (restart ${SLURM_RESTART_COUNT:-0}) from step $start"
if [ "$start" -ge "$RW_STEPS" ]; then plog "OK: run $RUN already at step $start"; exit 0; fi
prune() {
  ls "$DIR"/turbovla_step_*.pth | sed 's/.*_step_\([0-9]*\)\.pth/\1/' | sort -n | head -n -2 |
    while read -r s; do
      [ "$s" -eq 0 ] || [ $((s % 5000)) -eq 0 ] || rm -f "$DIR/turbovla_step_$s.pth"
    done
}
LOG=$RW/logs/train_$RUN.log
cd "$TV"
"$LP_EXEC" $(rw_train_cmd "$DIR" "$RW_STEPS" 500 $((RW_SEED + start))) >> "$LOG" 2>&1 &
TRAIN_PID=$!
while kill -0 $TRAIN_PID 2>/dev/null; do prune; sleep 300 & wait $!; done
wait $TRAIN_PID; rc=$?
prune
[ -s "$DIR/turbovla_step_$RW_STEPS.pth" ] || fail "run $RUN: training exited (code $rc) before step $RW_STEPS ($LOG)"
if [ "$RUN" = R ]; then
  grep -q "instruction rewording: p=0.5" "$LOG" || fail "run R: the data loader never reported rewording ($LOG)"
else
  grep -q "instruction rewording" "$LOG" && fail "run C: rewording was active ($LOG)"
fi
plog "OK: run $RUN reached step $RW_STEPS"

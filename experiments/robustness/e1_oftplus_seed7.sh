#!/bin/bash
# E1 (professor's feedback, 2026-12-05): released OpenVLA-OFT+ on all 10,030 LIBERO-Plus variants at env seed 7,
# TurboVLA's seed, so OFT+ and TurboVLA are paired at the same seed and initial state (until now OFT+ ran at OFT's
# seed 0; a 500-variant seed-7 check is in ~/lp_seed7_oftplus).
#   ~/lp_eval_oftplus_s7        official instructions, all 10,030 rows of the baseline plan, ENV_SEED=7
#   ~/lp_t1_oftplus_s7_clean    (only with CLEAN=1) clean instructions on the 8,493 affected rows, ENV_SEED=7,
#                               for a same-seed clean-vs-clean comparison with ~/lp_t1_turbovla_clean
# Each dir runs as two 1-GPU jobs on one plan (16 workers), as the OFT+ stage-B run. Login node:
#   bash ~/robustness_tests/e1_oftplus_seed7.sh                  dry run: creates the dir(s), prints the sbatch commands
#   SUBMIT=1 bash ~/robustness_tests/e1_oftplus_seed7.sh         also submits (IDs -> e1_jobs.env)
#   CLEAN=1 [SUBMIT=1] bash ~/robustness_tests/e1_oftplus_seed7.sh   adds the clean-instruction run
set -euo pipefail
BASE_PLAN=$HOME/lp_eval_full/plan.tsv
OFTPLUS=/scratch/$USER/ckpts/oftplus
REF=$HOME/lp_eval_oftplus            # OFT+ official run at seed 0 (the reported one)
JOBS=$HOME/robustness_tests/e1_jobs.env
TIME=${TIME:-10:00:00}
for f in "$BASE_PLAN" "$OFTPLUS" "$REF/config.sh" "$REF/plan.tsv" "$HOME/oft_container/setup_oft_eval.sh"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
cmp -s <(grep -v '^#' "$BASE_PLAN") <(grep -v '^#' "$REF/plan.tsv") || { echo "OFT+ official plan differs"; exit 1; }

make_dir() {  # dir clean(0|1) rows(all|affected)
  local dir=$1 clean=$2 rows=$3
  if [ ! -e "$dir" ]; then
    bash "$HOME/oft_container/setup_oft_eval.sh" "$dir" 1 0 > /dev/null
    if [ "$rows" = affected ]; then
      awk -F'\t' '/^#/ {print; next} $4 != "Language_Instructions"' "$BASE_PLAN" > "$dir/plan.tsv"
    else
      cp "$BASE_PLAN" "$dir/plan.tsv"
    fi
    sed -i "s/^CLEAN_INSTRUCTION=.*/CLEAN_INSTRUCTION=$clean/; s/^SAVE_VIDEO=[01]/SAVE_VIDEO=0/; s/^ENV_SEED=0 /ENV_SEED=7 /" \
      "$dir/config.sh"
  fi
  # checks: seed 7, requested instructions, and otherwise the same kit settings as the reported OFT+ run
  grep -q '^ENV_SEED=7 ' "$dir/config.sh" || { echo "$dir: ENV_SEED=7 not set"; exit 1; }
  grep -q "^CLEAN_INSTRUCTION=$clean" "$dir/config.sh" || { echo "$dir: CLEAN_INSTRUCTION not $clean"; exit 1; }
  cmp -s <(grep -E '^(ADAPTER|SEED|STALL_MIN)=' "$REF/config.sh") <(grep -E '^(ADAPTER|SEED|STALL_MIN)=' "$dir/config.sh") \
    || { echo "$dir: kit settings differ from $REF"; exit 1; }
  echo "$dir: $(grep -vc '^#' "$dir/plan.tsv") tasks; $(grep -E '^(ADAPTER|SEED|ENV_SEED|CLEAN_INSTRUCTION|SAVE_VIDEO)=' "$dir/config.sh" | cut -d' ' -f1 | tr '\n' ' ')"
}

RUNS=( "lp_eval_oftplus_s7 0 all" )
[ "${CLEAN:-0}" = 1 ] && RUNS+=( "lp_t1_oftplus_s7_clean 1 affected" )
for r in "${RUNS[@]}"; do set -- $r; make_dir "$HOME/$1" "$2" "$3"; done
for r in "${RUNS[@]}"; do
  set -- $r
  for OFF in 0 8; do
    if [ "${SUBMIT:-0}" = 1 ]; then
      id=$(cd "$HOME/$1" && OFT_CKPT=$OFTPLUS TOTAL_WORKERS=16 WORKER_OFFSET=$OFF \
           sbatch --parsable --time="$TIME" --job-name="e1-$1" eval_job_oft.sbatch)
      echo "${1}_$OFF=$id" | tee -a "$JOBS"
    else
      echo "dry run: cd ~/$1 && OFT_CKPT=$OFTPLUS TOTAL_WORKERS=16 WORKER_OFFSET=$OFF sbatch --parsable --time=$TIME --job-name=e1-$1 eval_job_oft.sbatch"
    fi
  done
done

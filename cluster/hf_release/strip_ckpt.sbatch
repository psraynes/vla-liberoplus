#!/bin/bash
# Make and verify the Hugging Face release checkpoint of the LIBERO-Plus fine-tuned TurboVLA (step 17,500, EMA).
#   cd ~/hf_release && sbatch strip_ckpt.sbatch
#SBATCH --job-name=hf-strip
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log

set -euo pipefail
HERE=$HOME/hf_release
SRC=/scratch/$USER/finetune_lp/checkpoints/turbovla_step_17500.pth
OUT_DIR=/scratch/$USER/hf_release/turbovla-liberoplus
LP_EXEC=$HOME/liberoplus_container/lp-exec.sh
mkdir -p "$OUT_DIR"
echo "### strip on $(hostname)"
REF=$HOME/turing-vla/TurboVLA/pretrained/TurboVLA/checkpoints/libero/turbovla_libero.pth   # released checkpoint (config reference)
"$LP_EXEC" python -u "$HERE/strip_ckpt.py" "$SRC" "$OUT_DIR/turbovla_liberoplus.pth" "$REF"
echo "### load check: eval-kit TurboVLA adapter (as every reported evaluation used it)"
"$LP_EXEC" python -u "$HOME/finetune_lp/check_ckpt.py" "$OUT_DIR/turbovla_liberoplus.pth" "$HOME/lp_eval_ft"
(cd "$OUT_DIR" && sha256sum turbovla_liberoplus.pth > sha256.txt && cat sha256.txt)
echo "### DONE"

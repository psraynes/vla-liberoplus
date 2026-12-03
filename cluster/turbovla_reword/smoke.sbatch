#!/bin/bash
# Smoke test before the real runs (about 20 min on 2 A30s):
#  1. the rewording table and patch 0002: all 40 training instructions are in the table, 708 of 800 rewordings fit
#     in 21 tokens, about half the draws are rewordings, and every draw is the original or one of its rewordings;
#  2. 200 training steps of run R from the start checkpoint: weights load with no missing or unexpected keys, the
#     data loader reports rewording, the loss is finite and checkpoints are written.
#SBATCH --job-name=rw-smoke
#SBATCH --partition=academic
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --gres=gpu:2
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.log

set -uo pipefail
source "$HOME/turbovla_reword/common.sh"
reword_env
plog "smoke test started on $(hostname)"
"$LP_EXEC" python -u - "$TV/experiments/libero/configs/online_text_layout.json" <<'PY' || fail "rewording self-test failed"
import collections, json, sys
from turbovla.data.libero_rlds import InstructionReworder
r = InstructionReworder.from_env()
print(r.describe())
assert (r.kept, r.dropped) == (708, 92), (r.kept, r.dropped)
train = list(json.load(open(sys.argv[1]))["padding_length_by_instruction"])
assert len(train) == 40 and all(t in r.table for t in train), "training instructions missing from the table"
n, changed = 40000, 0
for i in range(n):
    t = train[i % 40]; out = r(t)
    assert out == t or out in r.table[t]
    changed += out != t
assert abs(changed / n - 0.5) < 0.02, changed / n
print(f"OK: {changed / n:.3f} of draws reworded")
PY
DIR=$RW_WORK/smoke
rm -rf "$DIR"; mkdir -p "$DIR"; ln -s "$INIT_CKPT" "$DIR/turbovla_step_0.pth"
LOG=$RW/logs/smoke_train.log
cd "$TV"
"$LP_EXEC" $(rw_train_cmd "$DIR" 200 100 "$RW_SEED") > "$LOG" 2>&1 || fail "smoke training exited with an error ($LOG)"
grep -q "resume missing keys: 0" "$LOG" || fail "start weights did not load completely: $(grep 'resume missing keys' "$LOG")"
grep -q "resume unexpected keys: 0" "$LOG" || fail "unexpected keys: $(grep 'resume unexpected keys' "$LOG")"
grep -q "instruction rewording: p=0.5" "$LOG" || fail "the data loader did not report rewording"
[ -s "$DIR/turbovla_step_200.pth" ] || fail "no step-200 checkpoint"
loss=$(tr '\r' '\n' < "$LOG" | grep -o 'avg=[0-9.e+-]*' | tail -1 | cut -d= -f2)
python3 -c "import math,sys; sys.exit(0 if math.isfinite(float(sys.argv[1])) else 1)" "${loss:-nan}" \
  || fail "loss is not finite: ${loss:-none}"
rm -f "$DIR"/turbovla_step_[1-9]*.pth
plog "OK: smoke test passed (last loss $loss)"

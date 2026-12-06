"""How much of each contaminated instruction reaches TurboVLA's text encoder, and what that does to success.

TurboVLA tokenizes with BERT, truncating at 21 tokens including [CLS] and [SEP] and keeping the start of the string.
LIBERO-Plus appends its perturbation codes to the end of the clean instruction, so truncation can only remove code
tokens. This script splits the 8,493 affected variants into those where some code tokens survive truncation and those
where none do (the model's input then equals the clean instruction), and compares official with clean-instruction
success in each group, by suite, for fine-tuned TurboVLA and the rewording run R. Numbers quoted in the report's
prompt-contamination paragraphs come from here.

    python3 tools/turbovla_contamination_tokens.py <bert-base-uncased dir>

Needs `transformers` and the `bert-base-uncased` tokenizer TurboVLA uses (local directory, no download).
"""
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'results'
MAX_TOKENS = 21  # TurboVLA's text-encoder limit, special tokens included
SUITES = ['libero_spatial', 'libero_object', 'libero_goal', 'libero_10']
RUNS = {  # name: (official run, clean run on the affected variants)
    'TurboVLA fine-tuned': ('turbovla/lp_eval_ft', 'robustness/lp_t1_turbovla_clean'),
    'TurboVLA R (reworded)': ('turbovla_reword/lp_eval_rwR', 'turbovla_reword/lp_t1_rwR_clean'),
}


def load(d):
    out = {}
    for path in glob.glob(str(RES / d / 'results*.jsonl')):
        for line in open(path):
            r = json.loads(line)
            if not r.get('hung'):
                out[(r['suite'], int(r['task_id']))] = r
    return out


def mcnemar(b, c):
    if b + c == 0:
        return 1.0
    z = (abs(b - c) - 1) / math.sqrt(b + c)
    return math.erfc(max(z, 0) / math.sqrt(2))


tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
ids = lambda text: tok(text, truncation=True, max_length=MAX_TOKENS)['input_ids']

ref = load(RUNS['TurboVLA fine-tuned'][1])  # carries instruction_fed (clean) and instruction_official per variant
assert len(ref) == 8493
group = {}
longest = 0
for key, r in ref.items():
    clean, official = r['instruction_fed'], r['instruction_official']
    assert official.startswith(clean), key
    longest = max(longest, len(tok(clean)['input_ids']))
    group[key] = 'codes reach the model' if ids(official) != ids(clean) else 'all codes truncated'
print(f'longest clean instruction: {longest} tokens (limit {MAX_TOKENS}); truncation removes task words: '
      f'{"no" if longest <= MAX_TOKENS else "YES"}')
counts = defaultdict(int)
for g in group.values():
    counts[g] += 1
print('affected variants by group:', dict(counts))

for name, (off_dir, clean_dir) in RUNS.items():
    off, clean = load(off_dir), load(clean_dir)
    assert set(clean) == set(ref)
    print(f'\n{name}: official -> clean (points), paired by variant')
    for g in ('codes reach the model', 'all codes truncated'):
        for suite in SUITES + ['all']:
            keys = [k for k in ref if group[k] == g and (suite == 'all' or k[0] == suite)]
            if not keys:
                continue
            o = 100 * sum(off[k]['success'] for k in keys) / len(keys)
            c = 100 * sum(clean[k]['success'] for k in keys) / len(keys)
            b = sum(1 for k in keys if off[k]['success'] and not clean[k]['success'])
            n = sum(1 for k in keys if clean[k]['success'] and not off[k]['success'])
            print(f'  {g:22s} {suite:15s} n={len(keys):5d}  official {o:5.1f}  clean {c:5.1f}  change {c - o:+5.1f}  '
                  f'flips official-only/clean-only {b}/{n}  p={mcnemar(b, n):.2g}')

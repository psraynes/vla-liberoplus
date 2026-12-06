"""Map every LIBERO-Plus variant to its parent task (one of the 40 original LIBERO tasks).

    python3 tools/make_parent_tasks.py <LIBERO-plus root>    # writes data/parent_tasks.tsv

The parent is the longest unperturbed bddl stem of the suite that starts the variant's name, as in
cluster/eval_kit/clean_instruction.py. Checked against LIBERO-plus commit 4976dc3.
"""
import json
import sys
from collections import Counter
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORT.parent / 'cluster' / 'eval_kit'))
from clean_instruction import CleanInstructions  # noqa: E402

root = Path(sys.argv[1]) / 'libero' / 'libero'
tc = json.load(open(root / 'benchmark' / 'task_classification.json'))
clean = CleanInstructions(root / 'bddl_files')
rows = []
for suite, items in tc.items():
    parents = sorted(clean.parents(suite))
    assert len(parents) == 10, (suite, parents)
    for it in items:
        parent = next(p for p in clean.parents(suite) if it['name'].startswith(p))
        rows.append((suite, it['id'] - 1, parents.index(parent), parent))  # task_id is zero-based (make_plan.py)
assert len(rows) == 10030 and len({(r[0], r[1]) for r in rows}) == 10030
plan = {}
for line in open(REPORT.parent / 'results/turbovla/lp_eval_full/plan.tsv'):
    if not line.startswith('#'):
        _, suite, task, cat, _ = line.split('\t')
        plan[(suite, int(task))] = cat
assert set(plan) == {(r[0], r[1]) for r in rows}
for suite, items in tc.items():
    for it in items:
        assert plan[(suite, it['id'] - 1)] == it['category'].replace(' ', '_')
counts = Counter((r[0], r[2]) for r in rows)
assert len(counts) == 40
print(f'{len(rows)} variants, 40 parent tasks, {min(counts.values())}-{max(counts.values())} variants each')
out = REPORT / 'data' / 'parent_tasks.tsv'
with open(out, 'w', newline='\n') as f:
    f.write('# suite\ttask_id\tparent\tparent_name\n')
    for r in rows:
        f.write('\t'.join(map(str, r)) + '\n')
print('wrote', out)

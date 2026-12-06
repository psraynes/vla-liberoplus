"""Reworded training instructions for a SEPARATE experiment (Run P). Not used in plain fine-tuning or Run S.

The training data has one fixed sentence per task (40 sentences). RewordSampler replaces a fraction of the
training instructions with another wording of the same task, taken from a frozen table
(instruction_reword_v1.json, 20 rewordings per task, built by make_instruction_reword_v1.py).

The table was written from the 40 training instructions only. No benchmark task, image, outcome or rewritten
benchmark instruction was used or looked at. It is frozen (SHA-256 below) before any model trained with it is
evaluated.

Every rewording is checked against rules stored next to it in the table:
  must     groups of phrases; at least one phrase of every group has to occur (the task's objects and places)
  never    phrases that belong to other tasks and must not occur
  pattern  optional regular expressions; one has to match (keeps "which object goes where" in two-object tasks)
and a rewording may not satisfy the rules of another task of the same suite.

    python instruction_reword.py [table.json]     validate the table and run the sampler self-test
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

TABLE_NAME = 'instruction_reword_v1.json'
TABLE_SHA256 = '27a0eae8fbfd58cf6e045fb867b87b754708bfc5afcab1e39f49d6d034d05f55'   # frozen 2026-11-27
TASKS, PER_TASK = 40, 20
MAX_WORDS = 30
ALLOWED = re.compile(r"[A-Za-z ,.;?'-]+")


def normalize(text):
    """Lower case, punctuation removed, single spaces: the form used for comparisons."""
    return ' '.join(re.sub(r'[^a-z ]', ' ', text.lower()).split())      # "cabinet's" -> "cabinet s"


def has(phrase, normalized):
    return re.search(rf'\b{re.escape(normalize(phrase))}\b', normalized) is not None


def satisfies(entry, normalized):
    return (all(any(has(p, normalized) for p in group) for group in entry['must'])
            and not any(has(p, normalized) for p in entry['never'])
            and (not entry.get('pattern') or any(re.search(p, normalized) for p in entry['pattern'])))


def validate(table):
    """Check the whole table; returns a list of problems (empty when the table is valid)."""
    problems = []
    tasks = table['tasks']
    if len(tasks) != TASKS:
        problems.append(f'{len(tasks)} tasks, expected {TASKS}')
    originals = {normalize(task): task for task in tasks}
    seen = {}
    for task, entry in tasks.items():
        if not satisfies(entry, normalize(task)):
            problems.append(f'rules of {task!r} reject the original instruction')
        if len(entry['rewordings']) != PER_TASK:
            problems.append(f'{task!r}: {len(entry["rewordings"])} rewordings, expected {PER_TASK}')
        for text in entry['rewordings']:
            where = f'{task!r} -> {text!r}'
            normalized = normalize(text)
            if not ALLOWED.fullmatch(text) or text != text.strip() or '  ' in text:
                problems.append(f'characters or spacing: {where}')
            if len(normalized.split()) > MAX_WORDS:
                problems.append(f'more than {MAX_WORDS} words: {where}')
            if normalized in originals:
                problems.append(f'equals a training instruction: {where}')
            if normalized in seen:
                problems.append(f'duplicate of a rewording of {seen[normalized]!r}: {where}')
            seen[normalized] = task
            if not satisfies(entry, normalized):
                problems.append(f'breaks its own rules: {where}')
            for other, other_entry in tasks.items():
                if other != task and other_entry['suite'] == entry['suite'] and satisfies(other_entry, normalized):
                    problems.append(f'also fits {other!r}: {where}')
    return problems


def load_table(path):
    """Read and validate a rewording table; returns ({instruction: [rewordings]}, sha256 of the file)."""
    path = Path(path)
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if path.name == TABLE_NAME:
        assert digest == TABLE_SHA256, f'{path} differs from the frozen table ({digest})'
    table = json.loads(blob)
    problems = validate(table)
    assert not problems, 'Invalid rewording table:\n' + '\n'.join(problems[:20])
    return {task: list(entry['rewordings']) for task, entry in table['tasks'].items()}, digest


class RewordSampler:
    """With the given probability, replace a training instruction by one of its frozen rewordings."""

    def __init__(self, seed, probability, rewordings, table_sha256):
        assert 0 < probability <= 1
        self.probability = probability
        self.seed = seed
        self.rewordings = rewordings
        self.table_sha256 = table_sha256
        self.rng = random.Random(seed)
        self.applied = 0
        self.seen = 0

    def __call__(self, task):
        assert task in self.rewordings, f'Instruction not in the rewording table: {task!r}'
        self.seen += 1
        if self.rng.random() >= self.probability:
            return task
        self.applied += 1
        return self.rng.choice(self.rewordings[task])

    def get_state(self):
        return dict(rng=self.rng.getstate(), applied=self.applied, seen=self.seen)

    def set_state(self, state):
        self.rng.setstate(state['rng'])
        self.applied, self.seen = state['applied'], state['seen']

    def describe(self):
        return dict(probability=self.probability, seed=self.seed, table_sha256=self.table_sha256,
                    tasks=len(self.rewordings), rewordings_per_task=PER_TASK,
                    form='the instruction is replaced by another wording of the same task',
                    written_from='the 40 training instructions only', uses_benchmark_tasks_or_outcomes=False)


if __name__ == '__main__':
    table_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / TABLE_NAME
    rewordings, sha = load_table(table_path)
    assert len(rewordings) == TASKS and all(len(v) == PER_TASK for v in rewordings.values())
    task = 'put the bowl on the plate'
    sampler = RewordSampler(seed=1, probability=0.5, rewordings=rewordings, table_sha256=sha)
    out = [sampler(task) for _ in range(20000)]
    assert set(out) == set(rewordings[task]) | {task}
    assert abs(sampler.applied / sampler.seen - 0.5) < 0.02
    state = sampler.get_state()
    first = [sampler(task) for _ in range(50)]
    sampler.set_state(state)
    assert first == [sampler(task) for _ in range(50)]
    words = [len(normalize(t).split()) for v in rewordings.values() for t in v]
    print(f'ok: {table_path.name} sha256 {sha}')
    print(f'    {len(rewordings)} tasks x {PER_TASK} rewordings = {len(words)}; longest {max(words)} words; '
          f'applied fraction {sampler.applied / sampler.seen:.3f}')

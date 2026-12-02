# Reworded training instructions

The LIBERO-Plus training data uses only 40 different instructions, one per LIBERO task. This folder holds a
fixed table of other wordings for those 40 instructions, so a model can be trained on more than one phrasing of
each task. On SmolVLA (FT-reword in the report), replacing half of the training instructions with a rewording
raised the Language category from 33.6% to 60.4% (516 to 928 of 1,537 variants), with everything else unchanged.

| File | What it is |
|---|---|
| `instruction_reword_v1.json` | The table: 20 rewordings for each of the 40 training instructions (800 in total). Frozen; sha256 `27a0eae8fbfd58cf6e045fb867b87b754708bfc5afcab1e39f49d6d034d05f55`. |
| `instruction_reword.py` | Loads and checks the table, and has `RewordSampler`, which swaps an instruction for a rewording with a set probability. |
| `make_instruction_reword_v1.py` | How the table was made. Kept for the record; you don't need to run it. |

## How the table was written
- Only from the 40 training instructions. The benchmark's reworded Language test instructions were not used or
  looked at, and no test image or result was used.
- Kinds of change: other verbs, other word order, polite or longer requests, shorter commands, goal statements,
  capital letters and punctuation. Object and place names are kept.
- Every rewording is checked: it must name the task's objects and places, must not name things from other tasks,
  and must not also fit another task in the same suite. The demonstration paired with it stays the same.

## Using it

```bash
python instruction_reword.py        # checks the table and runs a small self-test
```

```python
from instruction_reword import load_table, RewordSampler

rewordings, sha = load_table('instruction_reword_v1.json')
sampler = RewordSampler(seed=1000, probability=0.5, rewordings=rewordings, table_sha256=sha)
instruction = sampler(instruction)   # call once per training sample
```

The keys are the training instructions exactly as they appear in the LIBERO-Plus training data (the LeRobot and
RLDS copies have the same instructions). The sampler stops with an error on an instruction that is not in the
table. Use only the sampler's own random generator, so the rewordings drawn don't change the order of anything
else in training. `get_state`/`set_state` let a resumed run continue the same sequence.

## Things to check for other models
- **Length.** Rewordings are up to 26 words (average 13.3; the originals average 11.6). A model with a short text
  limit, such as TurboVLA's 21 BERT tokens, may cut some of them off before the destination. Count tokens with
  the model's own tokenizer first and leave out any that get cut.
- **Frozen text encoder.** If the text encoder is frozen, the model can only change how it uses its features, so
  the gain may be smaller than on SmolVLA.
- **Keep everything else the same** as the existing fine-tuning run, so the change in the Language category can
  only come from the rewording.

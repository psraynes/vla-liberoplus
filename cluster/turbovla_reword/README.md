# TurboVLA instruction rewording

Continues the LIBERO-Plus fine-tuned TurboVLA (step 17,500, EMA weights) for one more epoch, in two runs that differ
only in the instructions:

| Run | Training instructions |
|---|---|
| R | half replaced by a rewording from `experiments/instruction_rewording/instruction_reword_v1.json` (708 of the 800 rewordings; the 92 longer than TurboVLA's 21 tokens are left out) |
| C | unchanged (control: the effect of the extra epoch alone) |

Plan, hypotheses and results: `docs/plans/PLAN_turbovla_reword.md`. Code change: `patches/TurboVLA/0002-train-instruction-rewording.patch`
(opt-in through `TURBOVLA_REWORD_*` variables; nothing changes when they are unset).

## On Turing
| File | Copy to |
|---|---|
| this folder | `~/turbovla_reword/` |
| `experiments/instruction_rewording/instruction_reword_v1.json` | `~/turbovla_reword/` |
| `patches/TurboVLA/0002-*.patch` | apply to `~/turing-vla/TurboVLA` with `git apply` |
| `cluster/finetune_lp/libero_std.sbatch` | `~/finetune_lp/` (takes `MODEL=<name> CKPT=<checkpoint>`) |

```bash
DRY_RUN=1 bash ~/turbovla_reword/submit.sh   # set up eval folders, print the sbatch commands
bash ~/turbovla_reword/submit.sh             # submit the chain (11 jobs)
```

Outputs:
- checkpoints: `/scratch/$USER/turbovla_reword/{R,C}/checkpoints/`;
- LIBERO-Plus: `~/lp_eval_rwR` (official, 10,030), `~/lp_t1_rwR_clean` (clean, 8,493 affected), `~/lp_eval_rwC_clean` (clean, all 10,030);
- standard LIBERO: `~/libero_std/reword_{R,C}/`;
- progress: `~/turbovla_reword/pipeline.log`, job IDs in `jobs.env`.

The start checkpoint is the Hugging Face release file (`/scratch/$USER/hf_release/turbovla-liberoplus/`), made by
`cluster/hf_release/strip_ckpt.sbatch`.

## Results
Copied to `results/turbovla_reword/` (account paths replaced by `<user>`). Summary in section 6 of the plan. Analysis:
`python3 analyze.py` on Turing, or `python3 cluster/turbovla_reword/analyze.py .` from a clone of this repository.

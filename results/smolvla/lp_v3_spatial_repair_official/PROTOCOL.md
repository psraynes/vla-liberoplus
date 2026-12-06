# Spatial-repaired SmolVLA with official instructions

| Setting | Value |
|---|---|
| Checkpoint | Training run `2540524`, step `020000`, continued from Combined-v3 step `400000` |
| Evaluation | Slurm array `2642413`, four workers, 10,030 unique LIBERO-Plus variants |
| Initial state and settling | First saved initial state, ten no-op steps |
| Step limits for Spatial/Object/Goal/Long | 220 / 280 / 300 / 520 |
| Actions executed per query | Ten of 50 predicted actions |
| Instructions | Official filename-derived prompts, including intentional Language variants |
| Environment and policy seed | 7 per task, one trial per variant |
| Runtime | MuJoCo 3.8.1, robosuite 1.4.1, LeRobot 0.6.1, NVIDIA A30 |
| Full result | 4,939 / 10,030 (49.24%), zero errors or skips |
| Frozen subset in the same run | 1,820 / 4,295 (42.37%) |

`plan.tsv` records the exact task list. `results.csv` uses suite and zero-based
task ID, with frozen-subset membership marked per variant. Per-task timings
and literal prompt strings are absent from the export.

Compare matching task IDs within the MuJoCo 3.8.1 SmolVLA setup. The full
benchmark includes some teacher source variants. The frozen subset excludes
those exact IDs and was examined during development. The clean-prompt
comparison comes from the separate [clean run](../lp_v3_spatial_repair_clean/PROTOCOL.md).

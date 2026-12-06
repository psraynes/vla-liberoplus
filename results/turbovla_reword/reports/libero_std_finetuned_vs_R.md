# Standard LIBERO: baseline vs new model (paired episodes)

- Baseline: `/home/<user>/libero_std/finetuned` (2000 episodes); new: `/home/<user>/libero_std/reword_R` (2000 episodes); paired: 2000.

| Suite | baseline | new | Δ | baseline only | new only | paired test |
|---|---|---|---|---|---|---|
| libero_spatial | 97.4 | 97.8 | +0.4 | 9 | 11 | z = 0.22, p ≈ 0.823 (not significant at 5%) |
| libero_object | 99.6 | 98.6 | -1.0 | 6 | 1 | z = 1.51, p ≈ 0.131 (not significant at 5%) |
| libero_goal | 96.2 | 95.0 | -1.2 | 19 | 13 | z = 0.88, p ≈ 0.377 (not significant at 5%) |
| libero_10 | 93.0 | 93.0 | +0.0 | 27 | 27 | z = -0.14, p ≈ 1 (not significant at 5%) |
| **all** | 96.5 | 96.1 | -0.5 | 61 | 52 | z = 0.75, p ≈ 0.452 (not significant at 5%) |

Per task (success % baseline → new), tasks whose rate changed by 10 points or more:

- libero_spatial: none
- libero_object: none
- libero_goal: none
- libero_10: task 6: 78 → 88

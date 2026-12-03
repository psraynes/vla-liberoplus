# Standard LIBERO: baseline vs new model (paired episodes)

- Baseline: `/home/<user>/libero_std/finetuned` (2000 episodes); new: `/home/<user>/libero_std/reword_C` (2000 episodes); paired: 2000.

| Suite | baseline | new | Δ | baseline only | new only | paired test |
|---|---|---|---|---|---|---|
| libero_spatial | 97.4 | 97.2 | -0.2 | 11 | 10 | z = 0.00, p ≈ 1 (not significant at 5%) |
| libero_object | 99.6 | 99.6 | +0.0 | 2 | 2 | z = -0.50, p ≈ 1 (not significant at 5%) |
| libero_goal | 96.2 | 97.4 | +1.2 | 10 | 16 | z = 0.98, p ≈ 0.327 (not significant at 5%) |
| libero_10 | 93.0 | 92.6 | -0.4 | 28 | 26 | z = 0.14, p ≈ 0.892 (not significant at 5%) |
| **all** | 96.5 | 96.7 | +0.2 | 51 | 54 | z = 0.20, p ≈ 0.845 (not significant at 5%) |

Per task (success % baseline → new), tasks whose rate changed by 10 points or more:

- libero_spatial: none
- libero_object: none
- libero_goal: none
- libero_10: task 2: 92 → 80

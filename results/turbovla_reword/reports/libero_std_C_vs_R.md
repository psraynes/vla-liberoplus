# Standard LIBERO: baseline vs new model (paired episodes)

- Baseline: `/home/<user>/libero_std/reword_C` (2000 episodes); new: `/home/<user>/libero_std/reword_R` (2000 episodes); paired: 2000.

| Suite | baseline | new | Δ | baseline only | new only | paired test |
|---|---|---|---|---|---|---|
| libero_spatial | 97.2 | 97.8 | +0.6 | 8 | 11 | z = 0.46, p ≈ 0.646 (not significant at 5%) |
| libero_object | 99.6 | 98.6 | -1.0 | 7 | 2 | z = 1.33, p ≈ 0.182 (not significant at 5%) |
| libero_goal | 97.4 | 95.0 | -2.4 | 17 | 5 | z = 2.35, p ≈ 0.019 (significant at 5%) |
| libero_10 | 92.6 | 93.0 | +0.4 | 25 | 27 | z = 0.14, p ≈ 0.89 (not significant at 5%) |
| **all** | 96.7 | 96.1 | -0.6 | 57 | 45 | z = 1.09, p ≈ 0.276 (not significant at 5%) |

Per task (success % baseline → new), tasks whose rate changed by 10 points or more:

- libero_spatial: none
- libero_object: none
- libero_goal: task 6: 98 → 86
- libero_10: none

# SmolVLA contribution draft, updated 2026-11-28

This draft adds the SmolVLA material to the team's `final-report` skeleton at commit `d05d40c45af15263a77654dd071912f8f9b0c9c4`. The original title, authors, IEEE class/style and empty team-wide sections are retained. The preview is a **partial team report**: only the SmolVLA subsections are populated. It is not the complete first draft.

## Integration

- `sections/smolvla_method.tex`: 4k controls, initial teacher data, combined-v3 collection/training and direct Spatial continuation.
- `MODEL_RELEASE_GUIDE.md`: verified GitHub license notes, checkpoint lineage, and the terms and files to review before a future Hugging Face release.
- `sections/smolvla_experiments.tex`: full/subset/original protocols, prompt ablation and shared A30 speed.
- `sections/smolvla_results.tex`: final checkpoint versus baseline, with intermediate and speed findings discussed in prose.
- `sections/smolvla_discussion.tex`: targeted gains, retention losses, possible causes and remaining evidence limits.
- The four existing section files include these subsections. Teammates can add their material alongside them.
- `tables/smolvla_*.tex`: generated, editable native LaTeX tables.
- `figures/smolvla_teacher_rollout_storyboard.png`: actual paired scene/wrist frames from three successful pi0.5 collection pilots, same source Object/939 and seed seven.
- `figures/smolvla_student_rollout_examples.png`: historical WSL Object/620 success and Spatial/608 step-limit recordings. These are different tasks, not matched fine-tuning comparisons.
- `figures/smolvla_recovery_outcomes.png`: full clean, frozen clean and original-LIBERO rates recomputed from the archived paired outcomes.
- `figures/smolvla_figure_provenance.json`: source video hashes, exact displayed frame indices, task/outcome metadata and numerical input hashes.
- `references.bib`: adds the SmolVLA paper, exact pi0.5 teacher card and archived project results. The checkpoint/config files provide exact experimental provenance.

## Rebuild

From the `report/` directory:

```bash
python3 tools/generate_tables.py   # SmolVLA rows now appear in the merged results tables
make
```

Alternatively, after creating `build/`, run `tectonic --keep-logs --reruns 2 --outdir build main.tex`. The original README describes installation and Overleaf. The local preview uses the available Tectonic 0.17.0 engine; the team's installer pins 0.15.0. No new system-wide installation or changes to IEEEtran files are required.

Generated tables are included as source, so a normal build does not require Python. Regenerate them after changing result inputs. The Makefile now tracks table changes as PDF dependencies. Build output stays ignored.

The included PNG figures are sufficient for a normal LaTeX build. To regenerate them, use a Python environment with NumPy, Pillow and Matplotlib plus ffmpeg/ffprobe:

```bash
python tools/generate_smolvla_figures.py --teacher-videos <teacher-video-folder> --smoke-assets <smoke-recording-folder>
```

The teacher folder supplies the three named MP4s and video_manifest.json; the smoke folder supplies the two named MP4s and smoke_results.jsonl. The companion review package includes them under media/. Videos are review assets and must remain outside the public repository, in accordance with CONTRIBUTING.md. Figures are extracted from real recordings with no synthetic image generation, added blur, motion interpolation or reenacted rollouts. They show first/middle/last saved frames, not synchronized stages across separate trajectories. No local matched base/V3/repaired rollout-video set is available; none is implied by the captions.

## Evidence map

| Report claim | Repository evidence |
|---|---|
| Teacher data, 400k v3 and 20k Spatial continuation lineage | `docs/plans/PLAN_smolvla_results_and_spatial_repair.md`; `cluster/smolvla/pi05_teacher_collection/` |
| Official/clean full and 4295 history | `results/smolvla/lp_*/results.csv` and each PROTOCOL card |
| Base/v3/repair original LIBERO | `results/smolvla/standard_{base,combined_v3,v3_spatial_repair}/results.csv` |
| Early controls/v2 original LIBERO | `results/smolvla/reports/standard_libero_aggregate.csv` (aggregate-only local evidence) |
| Full clean suites and categories | `results/smolvla/source_exports/clean_full_10030_base_v3_spatial_repair_per_task.csv` |
| Paired outcomes and nominal p=0.304 | `results/smolvla/reports/paired_overall.csv`; `experiments/smolvla/analyze_paired.py` |
| Shared timing, actions/query and memory | `results/smolvla/shared_speed_*/benchmark.json`; `reports/headline_speed_verified.csv` |
| Model licensing boundary | `cluster/smolvla/MODEL_LICENSES.md`; `THIRD_PARTY_LICENSES.md` |
| Teacher recipe sizes, including mild-blur retry | `cluster/smolvla/pi05_teacher_collection/verify_combined_v3.py`, EXPECTED mapping |
| Qualitative frame sources and selection | `figures/smolvla_figure_provenance.json`; source MP4s in the separate review package |

Important distinctions retained: unaltered-demo training versus cleaned instructions; full set with source overlap versus repeatedly inspected frozen subset; direct v3 continuation versus base-start v4; PyTorch allocated versus reserved/device memory; demonstration imitation versus feature/logit distillation. The repaired checkpoint has no official-prompt score or shared speed measurement here. No dedicated lighting/background augmentation was added.

The interpretation is substantial partial recovery. It is not a claim of general superiority, proof of metadata shortcuts or isolated proof of catastrophic forgetting. Within-SmolVLA comparisons match protocols; cross-family success comparisons still differ in simulator version.

## Team integration still needed

The shared abstract, introduction, related work, conclusion and acknowledgment remain for the team to write. Combine method/results prose and resolve total page budget before submission. The four SmolVLA tables cover final evaluation results and training data. The draft includes three figures.

"""Results of the TurboVLA instruction-rewording experiment (docs/plans/PLAN_turbovla_reword.md).

Clean full-benchmark estimate = clean-instruction results on the 8,493 affected tasks + the 1,537 Language tasks
(whose instruction is the perturbation and is never cleaned), as in test 1. C was run clean on all 10,030 tasks, so
its Language rows come from the same run. Paired McNemar tests (normal approximation, continuity correction).
Login node, stdlib only:   python3 analyze.py
From a clone of this repository (the same runs, under results/):   python3 analyze.py <repo root>
"""
import glob
import json
import math
import os
import sys

H = os.path.expanduser("~")
REPO = {  # run folder on Turing (under ~) -> folder in this repository
    "lp_eval_full": "results/turbovla/lp_eval_full",
    "lp_eval_ft": "results/turbovla/lp_eval_ft",
    "lp_t1_turbovla_clean": "results/robustness/lp_t1_turbovla_clean",
    "lp_eval_rwR": "results/turbovla_reword/lp_eval_rwR",
    "lp_t1_rwR_clean": "results/turbovla_reword/lp_t1_rwR_clean",
    "lp_eval_rwC_clean": "results/turbovla_reword/lp_eval_rwC_clean",
}
if len(sys.argv) > 1:
    H = os.path.abspath(sys.argv[1])
    path = lambda d: f"{H}/{REPO[d]}"
else:
    path = lambda d: f"{H}/{d}"
PLAN = f"{path('lp_eval_full')}/plan.tsv"
CATS = ["Camera_Viewpoints", "Robot_Initial_States", "Language_Instructions", "Light_Conditions",
        "Background_Textures", "Sensor_Noise", "Objects_Layout"]
SHORT = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CLEAN = {  # name: (run holding the Language tasks, clean run on the affected tasks)
    "Fine-tuned": ("lp_eval_ft", "lp_t1_turbovla_clean"),
    "C (control)": ("lp_eval_rwC_clean", "lp_eval_rwC_clean"),
    "R (reworded)": ("lp_eval_rwR", "lp_t1_rwR_clean"),
}
OFFICIAL = {"Fine-tuned": "lp_eval_ft", "R (reworded)": "lp_eval_rwR"}

cat = {}
for line in open(PLAN):
    if not line.startswith("#"):
        _, suite, tid, c, _ = line.rstrip("\n").split("\t")
        cat[(suite, int(tid))] = c
assert set(cat.values()) <= set(CATS)


def load(d):
    out = {}
    for p in glob.glob(f"{path(d)}/results*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            if not r.get("hung"):
                out[(r["suite"], int(r["task_id"]))] = bool(r["success"])
    return out


def mcnemar(b, c):
    if b + c == 0:
        return float("nan"), 1.0
    z = (abs(b - c) - 1) / math.sqrt(b + c)
    return z, math.erfc(z / math.sqrt(2))


def pct(res, keys):
    return 100 * sum(res[k] for k in keys) / len(keys) if keys else float("nan")


def table(title, runs):
    print(f"\n{title}")
    print("| Model | " + " | ".join(SHORT) + " | All | n |")
    print("|---" * (len(SHORT) + 3) + "|")
    for name, res in runs.items():
        cells = [f"{pct(res, [k for k in res if cat[k] == c]):.1f}" for c in CATS]
        print(f"| {name} | " + " | ".join(cells) + f" | **{pct(res, list(res)):.1f}** | {len(res)} |")
    print("\nBy suite:")
    print("| Model | " + " | ".join(SUITES) + " |")
    print("|---" * (len(SUITES) + 1) + "|")
    for name, res in runs.items():
        print(f"| {name} | " + " | ".join(f"{pct(res, [k for k in res if k[0] == s]):.1f}" for s in SUITES) + " |")


def paired(title, a_name, a, b_name, b):
    both = [k for k in a if k in b]
    print(f"\n{title}: {b_name} vs {a_name}, {len(both)} paired tasks")
    print(f"| Category | n | {a_name} | {b_name} | diff | {a_name} only | {b_name} only | p |")
    print("|---|---|---|---|---|---|---|---|")
    for c in CATS + ["all"]:
        ks = [k for k in both if c == "all" or cat[k] == c]
        if not ks:
            continue
        ao = sum(1 for k in ks if a[k] and not b[k])
        bo = sum(1 for k in ks if b[k] and not a[k])
        _, p = mcnemar(ao, bo)
        ra, rb = pct(a, ks), pct(b, ks)
        label = c.split("_")[0] if c != "all" else "**all**"
        print(f"| {label} | {len(ks)} | {ra:.1f} | {rb:.1f} | {rb - ra:+.1f} | {ao} | {bo} | {p:.2g} |")


clean = {}
for name, (lang_dir, clean_dir) in CLEAN.items():
    lang, cl = load(lang_dir), load(clean_dir)
    est = {k: (lang.get(k) if c == "Language_Instructions" else cl.get(k)) for k, c in cat.items()}
    clean[name] = {k: v for k, v in est.items() if v is not None}
    print(f"{name}: clean estimate covers {len(clean[name])}/{len(cat)} tasks")
official = {name: load(d) for name, d in OFFICIAL.items()}
for name, res in official.items():
    print(f"{name}: official {len(res)}/{len(cat)} tasks")

table("== LIBERO-Plus, clean instructions (full-benchmark estimate), success %", clean)
table("== LIBERO-Plus, official instructions, success %", official)
paired("== H1/H2: clean instructions", "C (control)", clean["C (control)"], "R (reworded)", clean["R (reworded)"])
paired("== One more epoch: clean instructions", "Fine-tuned", clean["Fine-tuned"], "C (control)", clean["C (control)"])
paired("== R vs fine-tuned: clean instructions", "Fine-tuned", clean["Fine-tuned"], "R (reworded)", clean["R (reworded)"])
paired("== R vs fine-tuned: official instructions", "Fine-tuned", official["Fine-tuned"], "R (reworded)",
       official["R (reworded)"])

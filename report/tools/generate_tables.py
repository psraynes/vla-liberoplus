"""Generate the report's results tables from the archived evaluation outcomes.

    python3 tools/generate_tables.py

Stdlib only. Paired tests are clustered by parent task (data/parent_tasks.tsv). TurboVLA and OpenVLA-OFT rates and paired tests are recomputed from
results/{turbovla,oft,robustness,turbovla_reword}/*/results*.jsonl (one line per variant; hung episodes excluded, as in
cluster/finetune_lp/compare_evals.py), and teacher-data SmolVLA rates from results/smolvla/*/results.csv. Fine-tuned
SmolVLA per-variant outcomes are not archived in the repository, so its rates are quoted from that team's results
(FT_SMOLVLA below). Original-LIBERO rates and speed come from docs/data/results_long.csv, docs/data/latency.csv and
results/smolvla/shared_speed_base/benchmark.json.
"""
import csv
from decimal import ROUND_HALF_UP, Decimal
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
ROOT = REPORT.parent
RES = ROOT / 'results'
OUT = REPORT / 'tables'
OUT.mkdir(exist_ok=True)

CATS = [('Camera_Viewpoints', 'Camera'), ('Robot_Initial_States', 'Robot states'), ('Language_Instructions', 'Language'),
        ('Light_Conditions', 'Light'), ('Background_Textures', 'Background'), ('Sensor_Noise', 'Sensor noise'),
        ('Objects_Layout', 'Layout')]
LANGUAGE = 'Language_Instructions'

category = {}
for line in open(RES / 'turbovla/lp_eval_full/plan.tsv'):
    if not line.startswith('#'):
        _, suite, task, cat, _ = line.rstrip('\n').split('\t')
        category[(suite, int(task))] = cat
assert len(category) == 10030 and set(category.values()) == {c for c, _ in CATS}
affected = [k for k, c in category.items() if c != LANGUAGE]
assert len(affected) == 8493


def load(*dirs):
    out = {}
    for d in dirs:
        for path in sorted(glob.glob(str(RES / d / 'results*.jsonl'))):
            for line in open(path):
                r = json.loads(line)
                if not r.get('hung'):
                    out[(r['suite'], int(r['task_id']))] = bool(r['success'])
    return out


def rate(outcomes, keys=None):
    keys = list(outcomes) if keys is None else keys
    return 100 * sum(outcomes[k] for k in keys) / len(keys)


def mcnemar(a, b, keys):
    """Two-sided McNemar test, normal approximation with continuity correction (as compare_evals.py)."""
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    z = (abs(only_a - only_b) - 1) / math.sqrt(only_a + only_b)
    return only_a, only_b, math.erfc(max(z, 0) / math.sqrt(2))


# Variants of one parent task share its scene and goal, so their outcomes are correlated. Main inference therefore
# clusters by the 40 parent tasks (data/parent_tasks.tsv, from tools/make_parent_tasks.py): cluster-robust standard
# error of the paired difference, Student t with (clusters - 1) degrees of freedom.
parent = {}
for line in open(REPORT / 'data/parent_tasks.tsv'):
    if not line.startswith('#'):
        suite, task, p_, _ = line.rstrip('\n').split('\t')
        parent[(suite, int(task))] = (suite, int(p_))
assert set(parent) == set(category) and len(set(parent.values())) == 40


def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def t_two_sided(t, df):
    """Two-sided p-value of Student's t: I_{df/(df+t^2)}(df/2, 1/2)."""
    a, b, x = df / 2, 0.5, df / (df + t * t)
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return front * _betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - front * _betacf(b, a, 1 - x) / b


def t_critical(df):
    lo, hi = 1.0, 10.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided(mid, df) > 0.05 else (lo, mid)
    return lo


def clustered(a, b, keys):
    """Paired difference b - a in points, 95% CI half-width and p, clustered by parent task."""
    sums, sizes = defaultdict(int), defaultdict(int)
    for k in keys:
        c = parent[k[:2]]
        sums[c] += int(b[k]) - int(a[k])
        sizes[c] += 1
    n, g = len(keys), len(sums)
    mean = sum(sums.values()) / n
    se = math.sqrt(g / (g - 1) * sum((sums[c] - sizes[c] * mean) ** 2 for c in sums)) / n
    p = t_two_sided(abs(mean) / se, g - 1) if se > 0 else 1.0
    return 100 * mean, 100 * t_critical(g - 1) * se, p


def signed_ci(diff, half):
    return f'{signed(diff)}$\\pm${half:.1f}'


def signed(x, digits=1):
    """Signed number with a typographic minus."""
    return f'{x:+.{digits}f}'.replace('-', '$-$')


def fmt_p(p):
    if p < 1e-300:
        return '$<10^{-300}$'
    if p >= 0.01:
        return f'{p:.2f}'
    if p >= 0.001:
        return f'{p:.3f}'
    exponent = math.floor(math.log10(p))
    mantissa = round(p / 10 ** exponent)
    if mantissa == 10:
        mantissa, exponent = 1, exponent + 1
    return f'${mantissa}\\times10^{{{exponent}}}$'


def write(name, caption, label, columns, header, rows, wide=False, footnote='', colsep=None):
    kind = 'table*' if wide else 'table'
    text = [f'\\begin{{{kind}}}[{"t" if wide else "tb"}]', r'\centering', r'\footnotesize',
            f'\\caption{{{caption}}}', f'\\label{{{label}}}']
    if colsep:
        text.append(f'\\setlength{{\\tabcolsep}}{{{colsep}}}')
    text += [f'\\begin{{tabular}}{{{columns}}}', r'\toprule', header + r' \\', r'\midrule']
    text += [r'\midrule' if row == 'mid' else ' & '.join(row) + r' \\' for row in rows]
    text += [r'\bottomrule', r'\end{tabular}']
    if footnote:
        text += [r'\par\smallskip', r'\begin{minipage}{\linewidth}\footnotesize ' + footnote + r'\end{minipage}']
    text += [f'\\end{{{kind}}}', '']
    (OUT / f'{name}.tex').write_text('\n'.join(text), encoding='utf-8', newline='\n')


# ---- Outcomes -------------------------------------------------------------------------------------------------
official = {
    'oft': load(*[f'oft/lp_eval_oftL_{s}' for s in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')]),
    'oftplus': load('oft/lp_eval_oftplus'),
    'oftplus_s7': load('robustness/lp_eval_oftplus_s7'),  # environment seed 7, as TurboVLA
    'tv_released': load('turbovla/lp_eval_full'),
    'tv_finetuned': load('turbovla/lp_eval_ft'),
}
for name, outcomes in official.items():
    assert set(outcomes) == set(category), f'{name}: {len(outcomes)} of 10,030 variants'
clean_affected = {  # clean-instruction runs on affected variants only
    'oft': load('robustness/lp_t1_oftL_clean'),
    'oftplus': load('robustness/lp_t1_oftplus_clean', 'robustness/lp_t1_oftplus_cleanB'),
    'oftplus_s7': load('robustness/lp_t1_oftplus_s7_clean'),
    'tv_released': load('robustness/lp_t1_turbovlaR_clean'),
    'tv_finetuned': load('robustness/lp_t1_turbovla_clean'),
}
for name, outcomes in clean_affected.items():
    assert set(outcomes) <= set(affected), name


def clean_full(name):
    """Clean instructions on all 10,030: clean runs on the affected variants plus official Language outcomes."""
    assert set(clean_affected[name]) == set(affected), f'{name} has no full clean run'
    return {k: official[name][k] if c == LANGUAGE else clean_affected[name][k] for k, c in category.items()}


clean = {name: clean_full(name) for name in ('oftplus', 'oftplus_s7', 'tv_finetuned')}
libero = defaultdict(dict)
for r in csv.DictReader(open(ROOT / 'docs/data/results_long.csv')):
    if r['benchmark'] == 'LIBERO' and r['slice_type'] == 'suite':
        libero[r['model']][r['slice']] = float(r['success_pct'])
latency = {r['model']: r for r in csv.DictReader(open(ROOT / 'docs/data/latency.csv'))}

MODELS = [('oft', 'OpenVLA-OFT', 'OpenVLA-OFT', '7.5B'), ('oftplus', 'OpenVLA-OFT+', 'OpenVLA-OFT+', '7.5B'),
          ('tv_released', 'TurboVLA released', 'TurboVLA fine-tuned', '216M'),
          ('tv_finetuned', 'TurboVLA fine-tuned', 'TurboVLA fine-tuned', '216M')]
LIBERO_KEY = {'oft': 'OpenVLA-OFT', 'oftplus': 'OpenVLA-OFT+', 'tv_released': 'TurboVLA released',
              'tv_finetuned': 'TurboVLA fine-tuned'}


def libero_mean(name):
    suites = libero[LIBERO_KEY[name]]
    return suites['Mean'] if 'Mean' in suites else sum(suites.values()) / len(suites)


def memory(value):
    return value.replace('~', r'$\approx$')


# ---- Rewording runs (R, C) and SmolVLA -------------------------------------------------------------------------
# R and C continue fine-tuned TurboVLA for one more epoch (docs/plans/PLAN_turbovla_reword.md). C ran clean
# instructions on all 10,030 variants; R ran clean on the affected variants and official on all.
rw_official = load('turbovla_reword/lp_eval_rwR')
rw_clean_affected = load('turbovla_reword/lp_t1_rwR_clean')
rw_c = load('turbovla_reword/lp_eval_rwC_clean')
assert set(rw_official) == set(category) and set(rw_clean_affected) == set(affected) and set(rw_c) == set(category)
rw_r = {k: rw_official[k] if c == LANGUAGE else rw_clean_affected[k] for k, c in category.items()}
official['tv_reword'], clean_affected['tv_reword'], clean['tv_reword'] = rw_official, rw_clean_affected, rw_r


def libero_std(run):
    runs = [json.load(open(p)) for p in sorted(glob.glob(str(RES / 'turbovla_reword/libero_std' / run / '*.json')))]
    assert len(runs) == 8 and sum(r['total_episodes'] for r in runs) == 2000
    return 100 * sum(r['total_successes'] for r in runs) / 2000


def smol_csv(run):
    """Teacher-data SmolVLA run (MuJoCo 3.8.1 stack): {(suite, task): success}."""
    rows = list(csv.DictReader(open(RES / 'smolvla' / run / 'results.csv', encoding='utf-8-sig')))
    assert not any(int(r.get('error') or 0) or int(r.get('skipped') or 0) for r in rows), run
    if 'episode' in rows[0]:
        return {(r['suite'], int(r['task_id']), int(r['episode'])): r['success'] == '1' for r in rows}
    return {(r['suite'], int(r['task_id'])): r['success'] == '1' for r in rows}


smol = {name: {'official': smol_csv(f'lp_{run}_official'), 'clean': smol_csv(f'lp_{run}_clean'),
               'libero': rate(smol_csv(f'standard_{run}'))}
        for name, run in (('base', 'base'), ('v3', 'combined_v3'), ('repair', 'v3_spatial_repair'))}
for name, runs in smol.items():
    for kind in ('official', 'clean'):
        assert set(runs[kind]) == set(category), f'smolvla {name} {kind}'
smol_speed = json.load(open(RES / 'smolvla/shared_speed_base/benchmark.json'))
teacher_speeds = {'base': smol_speed}
for name, run in (('v3', 'combined_v3'), ('repair', 'v3_spatial_repair')):
    with (RES / 'smolvla' / f'shared_speed_{run}' / 'benchmark.json').open(encoding='utf-8') as source:
        teacher_speeds[name] = json.load(source)

# Fine-tuned SmolVLA (MuJoCo 3.3.0 stack), quoted from that team's runs: official-instruction rates by category (in
# CATS order) and overall, full-benchmark clean estimate, original LIBERO, and affected-variant successes (of 8,493)
# with official / clean instructions where measured.
FT_SMOLVLA = {
    'Released': dict(cats=[12.4, 23.0, 20.9, 53.1, 48.2, 15.7, 35.4], all=27.85, clean=None, libero=84.80),
    'FT-full': dict(cats=[38.6, 27.7, 24.7, 68.0, 62.4, 39.9, 46.3], all=42.05, clean=68.40, libero=89.05,
                    affected=(3839, 6479)),
    'FT-codes': dict(cats=[85.6, 49.2, 33.6, 90.1, 86.3, 90.3, 66.8], all=70.48, clean=71.24, libero=87.85,
                     affected=(6553, 6621)),
    'FT-reword': dict(cats=[85.7, 46.9, 60.4, 82.7, 82.9, 88.7, 67.3], all=72.88, clean=None, libero=87.75),
    'FT-nocam': dict(cats=[53.9, 54.8, 32.9, 96.5, 87.9, 88.4, 66.0], all=66.67, clean=None, libero=87.90),
}
counts = [sum(1 for k in category if category[k] == c) for c, _ in CATS]
for name, m in FT_SMOLVLA.items():  # the quoted category rates must reproduce the quoted overall rate
    assert abs(sum(r * n for r, n in zip(m['cats'], counts)) / 10030 - m['all']) < 0.1, name


def group(title, ncols):
    return [[r'\multicolumn{%d}{l}{\emph{%s}}' % (ncols, title)]]


def fmt(x, digits=1):
    """One decimal, rounding halves up (SmolVLA results are quoted to two decimals, e.g. 42.05 -> 42.1)."""
    if x is None:
        return '--'
    return str(Decimal(str(round(x, 6))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


# ---- Table: headline (success, speed, memory) -----------------------------------------------------------------
lat = {name: latency[key] for name, key in (('oft', 'OpenVLA-OFT'), ('oftplus', 'OpenVLA-OFT+'),
                                            ('tv', 'TurboVLA fine-tuned'))}
tv_speed = [f'{lat["tv"]["ms_per_executed_action"]}', memory(lat['tv']['peak_gpu_gb'])]
smol_speed_cells = [f'{smol_speed["per_executed_action_ms"]:.1f}', f'{smol_speed["peak_gpu_mem_gb"]:.2f}$^\\ddagger$']
rows = group('OpenVLA-OFT family (MuJoCo 3.2.0)', 7)
for name, label in (('oft', 'OpenVLA-OFT'), ('oftplus', 'OpenVLA-OFT+')):
    rows.append([label, '7.5B', f'{rate(official[name]):.1f}', fmt(rate(clean[name]) if name in clean else None),
                 f'{libero_mean(name):.1f}', lat[name]['ms_per_executed_action'], memory(lat[name]['peak_gpu_gb'])])
rows += group('TurboVLA (MuJoCo 3.2.0)', 7)
for name, label, lib in (('tv_released', 'Released', libero_mean('tv_released')),
                         ('tv_finetuned', 'Fine-tuned', libero_mean('tv_finetuned')),
                         ('tv_reword', 'Fine-tuned + reworded (R)', libero_std('reword_R'))):
    rows.append([label, '216M', f'{rate(official[name]):.1f}', fmt(rate(clean[name]) if name in clean else None),
                 f'{lib:.1f}', *tv_speed])
rows += group('SmolVLA fine-tuned on LIBERO-Plus data (MuJoCo 3.3.0)', 7)
for label in ('Released', 'FT-full', 'FT-codes', 'FT-reword'):
    m = FT_SMOLVLA[label]
    rows.append([label, '450M', fmt(m['all']), fmt(m['clean']), fmt(m['libero']), *smol_speed_cells])
rows += group('SmolVLA trained on teacher demonstrations (MuJoCo 3.8.1)', 7)
for name, label in (('base', 'Released'), ('v3', 'Combined-v3'), ('repair', 'Spatial repair')):
    m = smol[name]
    speed = teacher_speeds[name]
    rows.append([label, '450M', fmt(rate(m['official'])), fmt(rate(m['clean'])), fmt(m['libero']),
                 fmt(speed['per_executed_action_ms']), f'{fmt(speed["peak_gpu_mem_gb"], 2)}$^\\ddagger$'])
write('results_headline', 'Success rates (\\%), speed and memory of every evaluated model.', 'tab:headline',
      'lrrrrrr',
      r'Model & Params & \multicolumn{2}{c}{LIBERO-Plus} & LIBERO & ms per & Memory \\'
      r' \cmidrule(lr){3-4} & & Official & Clean & & action & (GB)',
      rows, wide=True,
      footnote='LIBERO-Plus: 10,030 variants, one trial each. Clean: clean instructions on the 8,493 affected variants '
               'and official instructions on the 1,537 Language variants. LIBERO: 2,000 episodes. Speed: batch 1, end '
               'to end on one A30, query latency divided by the actions executed per query (8 for OpenVLA-OFT, 12 for '
               'TurboVLA, 10 for SmolVLA). Shared speed and memory values use one profile per architecture; '
               'teacher-data SmolVLA checkpoints were profiled individually. '
               'Memory: peak GPU memory; $^\\ddagger$peak PyTorch allocation in GiB. Rates are paired within a group and, at seed '
               'seven, between OpenVLA-OFT+ and TurboVLA, but not with the SmolVLA groups (Sec.~\\ref{sec:protocol}). Published LIBERO-Plus '
               'scores~\\cite{liberoplus2025}: OpenVLA-OFT$_m$ 67.9, OpenVLA-OFT+ 79.5.')

# ---- Table: categories (official instructions) ----------------------------------------------------------------
def gain_row(label, before, after):
    cells = []
    for c, _ in CATS + [('all', 'All')]:
        keys = [k for k in category if c == 'all' or category[k] == c]
        _, _, p = clustered(official[before], official[after], keys)
        cells.append(signed(rate(official[after], keys) - rate(official[before], keys)) + ('*' if p < 0.05 else ''))
    return [label, *cells]


def cat_row(label, outcomes):
    return [label, *[f'{rate(outcomes, [k for k in category if category[k] == c]):.1f}' for c, _ in CATS],
            f'{rate(outcomes):.1f}']


rows = [cat_row('OpenVLA-OFT', official['oft']), cat_row('OpenVLA-OFT+', official['oftplus']),
        gain_row('\\quad Gain', 'oft', 'oftplus'), 'mid',
        cat_row('TurboVLA released', official['tv_released']), cat_row('TurboVLA fine-tuned', official['tv_finetuned']),
        gain_row('\\quad Gain', 'tv_released', 'tv_finetuned'), cat_row('TurboVLA R', official['tv_reword']), 'mid']
for label in ('Released', 'FT-full', 'FT-codes', 'FT-reword', 'FT-nocam'):
    m = FT_SMOLVLA[label]
    rows.append([f'SmolVLA {label.lower() if label == "Released" else label}', *[fmt(x) for x in m['cats']],
                 fmt(m['all'])])
rows += [['Variants', *[f'{n:,}' for n in counts], '10,030']]
write('results_categories', 'LIBERO-Plus success by perturbation, official instructions (\\%).', 'tab:categories',
      'l' + 'r' * 8, 'Model & ' + ' & '.join(s for _, s in CATS) + ' & All', rows, wide=True,
      footnote='Gain: change from LIBERO-Plus fine-tuning, paired by variant (OpenVLA-OFT to OpenVLA-OFT+; released to '
               'fine-tuned TurboVLA); *significant at the 5\\% level, clustered by parent task (Sec.~\\ref{sec:stats}). TurboVLA R: fine-tuned TurboVLA '
               'trained one more epoch with reworded instructions (Sec.~\\ref{sec:method-instructions}). SmolVLA rows: '
               'fine-tuned on the same data (MuJoCo 3.3.0); FT-nocam omits the moved-camera training episodes.')

# ---- Table: prompt contamination (clean minus official on affected variants) ----------------------------------
rows = []
for name, label in (('oft', 'OpenVLA-OFT'), ('oftplus', 'OpenVLA-OFT+'), ('tv_released', 'TurboVLA released'),
                    ('tv_finetuned', 'TurboVLA fine-tuned'), ('tv_reword', 'TurboVLA R')):
    keys = sorted(clean_affected[name])
    assert name in ('oftplus', 'tv_finetuned', 'tv_reword') or len(keys) == 1000
    d, h, p = clustered(official[name], clean_affected[name], keys)
    rows.append([label, f'{len(keys):,}', f'{rate(official[name], keys):.1f}', f'{rate(clean_affected[name], keys):.1f}',
                 signed_ci(d, h), fmt_p(p)])
rows.append('mid')
for name, label in (('base', 'SmolVLA released$^a$'), ('v3', 'SmolVLA Combined-v3$^a$'),
                    ('repair', 'SmolVLA Spatial repair$^a$')):
    o_, c_ = smol[name]['official'], smol[name]['clean']
    d, h, p = clustered(o_, c_, affected)
    rows.append([label, '8,493', fmt(rate(o_, affected)), fmt(rate(c_, affected)), signed_ci(d, h), fmt_p(p)])
for label in ('FT-full', 'FT-codes'):
    o, c = (100 * x / 8493 for x in FT_SMOLVLA[label]['affected'])
    rows.append([f'SmolVLA {label}$^b$', '8,493', fmt(o), fmt(c), signed(c - o), '--'])
write('results_contamination', 'Effect of removing prompt contamination on the affected variants (\\%).',
      'tab:contamination', 'lrrrrr', r'Model & $n$ & Official & Clean & Change & $p$', rows,
      footnote='$n=1{,}000$: the first 1,000 affected variants. Change: clean minus official, with 95\\% CI; $p$: paired with the same '
               'model\'s official run, clustered by parent task. $^a$Teacher-data setup (MuJoCo 3.8.1); $^b$fine-tuned on LIBERO-Plus data (MuJoCo 3.3.0), '
               'per-variant outcomes not archived.', colsep='2.8pt')

# ---- Table: per-family evaluation differences -----------------------------------------------------------------
write('protocol_families', 'Evaluation settings that differ between model families.', 'tab:protocol',
      'lrrr', r'Family & MuJoCo & Env.\ seed & Actions/query',
      [['OpenVLA-OFT, OFT+', '3.2.0', '0$^a$', '8 of 8'], ['TurboVLA', '3.2.0', '7', '12 of 12'],
       ['SmolVLA, fine-tuned', '3.3.0', '7', '10 of 50'], ['SmolVLA, teacher data', '3.8.1', '7', '10 of 50']],
      footnote='Actions/query: actions executed open loop per query, of those predicted. All families share the '
               'variant list, initial states, settling steps and step limits. $^a$OpenVLA-OFT+ was also run at seed seven '
               'for the comparison with TurboVLA (Table~\\ref{tab:turbovla-clean}).', colsep='4pt')

# ---- Table: clean vs clean, OpenVLA-OFT+ vs fine-tuned TurboVLA ----------------------------------------------
rows = []
a, b = clean['oftplus_s7'], clean['tv_finetuned']
for c, short in CATS + [('all', 'All')]:
    keys = [k for k in category if c == 'all' or category[k] == c]
    d, h, p = clustered(a, b, keys)
    rows.append([short, f'{rate(a, keys):.1f}', f'{rate(b, keys):.1f}', signed_ci(d, h), fmt_p(p)])
write('turbovla_clean', 'Clean-instruction success by perturbation, all 10,030 variants (\\%).', 'tab:turbovla-clean',
      'lrrrr', r'Perturbation & OFT+ & TurboVLA & Difference & $p$', rows,
      footnote='TurboVLA: fine-tuned. Difference: TurboVLA minus OpenVLA-OFT+. Both at environment seed seven. Difference with '
               '95\\% CI and $p$: paired by variant, clustered by parent task.')

# ---- Table: training on reworded instructions (R) vs the extra-epoch control (C) --------------------------------
rows = []
for c, short in CATS + [('all', 'All')]:
    keys = [k for k in category if c == 'all' or category[k] == c]
    d, h, p = clustered(rw_c, rw_r, keys)
    rows.append([short, f'{rate(clean["tv_finetuned"], keys):.1f}', f'{rate(rw_c, keys):.1f}',
                 f'{rate(rw_r, keys):.1f}', signed_ci(d, h), fmt_p(p)])
# LIBERO p: paired by episode from the evaluator logs, which are not archived; value from
# results/turbovla_reword/reports/libero_std_C_vs_R.md (z = 1.09, p = 0.276).
rows += ['mid', ['All, official', f'{rate(official["tv_finetuned"]):.1f}', '--', f'{rate(rw_official):.1f}', '--', '--'],
         ['LIBERO', f'{libero_mean("tv_finetuned"):.1f}', f'{libero_std("reword_C"):.1f}',
          f'{libero_std("reword_R"):.1f}', signed(libero_std('reword_R') - libero_std('reword_C')), '0.28']]
write('turbovla_reword', 'TurboVLA trained one more epoch with reworded (R) or unchanged (C) instructions (\\%).',
      'tab:turbovla-reword', 'lrrrrr', r'Perturbation & Fine-tuned & C & R & R$-$C & $p$', rows,
      footnote='LIBERO-Plus rows use clean instructions on all 10,030 variants, except ``All, official\'\'. '
               'Fine-tuned: the model of Table~\\ref{tab:headline}, the starting point of C and R. '
               'R$-$C with 95\\% CI and $p$: R paired with C by variant, clustered by parent task (LIBERO: McNemar by '
               'episode). LIBERO: 2,000 episodes.',
      colsep='4pt')

# ---- Numbers quoted in the prose, printed for checking --------------------------------------------------------
keys = list(category)
print('fine-tuning gain', round(rate(official['tv_finetuned']) - rate(official['tv_released']), 2),
      'clustered', clustered(official['tv_released'], official['tv_finetuned'], keys),
      'flips', mcnemar(official['tv_released'], official['tv_finetuned'], keys))
print('OFT -> OFT+', clustered(official['oft'], official['oftplus'], keys))
print('clean vs clean flips', mcnemar(a, b, keys), 'clustered', clustered(a, b, keys))
print('official OFT+ s7 %.2f vs TurboVLA %.2f' % (rate(official['oftplus_s7']), rate(official['tv_finetuned'])))
for name_, x, y in (('OFT+ official s0 vs s7', official['oftplus'], official['oftplus_s7']),
                    ('OFT+ clean s0 vs s7', clean['oftplus'], clean['oftplus_s7']),
                    ('OFT+ s7 official vs clean, affected', official['oftplus_s7'], clean_affected['oftplus_s7'])):
    ks = sorted(set(x) & set(y))
    print(name_, len(ks), round(rate(x, ks), 2), round(rate(y, ks), 2), mcnemar(x, y, ks), clustered(x, y, ks))
print('official vs OFT+ s7: fine-tuned', clustered(official['oftplus_s7'], official['tv_finetuned'], keys),
      'R', clustered(official['oftplus_s7'], official['tv_reword'], keys))
print('affected only: OFT+ %.1f TurboVLA %.1f p %.2g' % (rate(a, affected), rate(b, affected),
                                                         clustered(a, b, affected)[2]))

for name, a_, b_ in (('reword R vs C clean', rw_c, rw_r), ('C vs fine-tuned clean', clean['tv_finetuned'], rw_c),
                     ('R vs fine-tuned clean', clean['tv_finetuned'], rw_r),
                     ('R vs fine-tuned official', official['tv_finetuned'], rw_official)):
    for c in [c for c, _ in CATS] + ['all']:
        keys = [k for k in category if c == 'all' or category[k] == c]
        print(name, c, round(rate(a_, keys), 1), round(rate(b_, keys), 1), mcnemar(a_, b_, keys)[:2],
              'clustered %+.1f +- %.1f p %.2g' % clustered(a_, b_, keys))
for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
    keys = [k for k in category if k[0] == suite]
    print('suite', suite, 'C clean %.1f R clean %.1f R official %.1f fine-tuned official %.1f' % (
        rate(rw_c, keys), rate(rw_r, keys), rate(rw_official, keys), rate(official['tv_finetuned'], keys)))
print('affected only: R official %.1f R clean %.1f' % (rate(rw_official, affected), rate(rw_clean_affected, affected)))

# ---- Data for the success-versus-cost figure (tools/generate_success_latency_figure.py) ---------------------------
ms = {k: float(lat[k]['ms_per_executed_action']) for k in lat}
ms['smol'] = smol_speed['per_executed_action_ms']
points = [  # family, label, ms per executed action, official %, clean % or None
    ('OpenVLA-OFT', 'OpenVLA-OFT', ms['oft'], rate(official['oft']), None),
    ('OpenVLA-OFT', 'OpenVLA-OFT+', ms['oftplus'], rate(official['oftplus']), rate(clean['oftplus'])),
    ('TurboVLA', 'released', ms['tv'], rate(official['tv_released']), None),
    ('TurboVLA', 'fine-tuned', ms['tv'], rate(official['tv_finetuned']), rate(clean['tv_finetuned'])),
    ('TurboVLA', 'fine-tuned + reworded', ms['tv'], rate(official['tv_reword']), rate(clean['tv_reword'])),
    ('SmolVLA', 'released', ms['smol'], FT_SMOLVLA['Released']['all'], None),
    ('SmolVLA', 'FT-reword', ms['smol'], FT_SMOLVLA['FT-reword']['all'], None),
]
(REPORT / 'figures' / 'success_latency.json').write_text(json.dumps(
    [dict(zip(('family', 'label', 'ms_per_action', 'official', 'clean'), p)) for p in points], indent=1) + '\n')

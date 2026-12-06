"""Generate the TurboVLA / OpenVLA-OFT report tables from the archived per-variant evaluation outcomes.

    python3 tools/generate_turbovla_tables.py

Stdlib only. LIBERO-Plus rates and paired tests are recomputed from results/{turbovla,oft,robustness}/*/results*.jsonl
(one line per variant; hung episodes excluded, as in cluster/finetune_lp/compare_evals.py). Original-LIBERO rates
and speed come from docs/data/results_long.csv and docs/data/latency.csv.
"""
import csv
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


def paired_ci(a, b, keys):
    """Half-width of the 95% confidence interval of the paired difference b - a, in points."""
    d = [int(b[k]) - int(a[k]) for k in keys]
    mean = sum(d) / len(d)
    var = sum((x - mean) ** 2 for x in d) / (len(d) - 1)
    return 100 * 1.96 * math.sqrt(var / len(d))


def signed(x, digits=1):
    """Signed number with a typographic minus."""
    return f'{x:+.{digits}f}'.replace('-', '$-$')


def fmt_p(p):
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
    'tv_released': load('turbovla/lp_eval_full'),
    'tv_finetuned': load('turbovla/lp_eval_ft'),
}
for name, outcomes in official.items():
    assert set(outcomes) == set(category), f'{name}: {len(outcomes)} of 10,030 variants'
clean_affected = {  # clean-instruction runs on affected variants only
    'oft': load('robustness/lp_t1_oftL_clean'),
    'oftplus': load('robustness/lp_t1_oftplus_clean', 'robustness/lp_t1_oftplus_cleanB'),
    'tv_released': load('robustness/lp_t1_turbovlaR_clean'),
    'tv_finetuned': load('robustness/lp_t1_turbovla_clean'),
}
for name, outcomes in clean_affected.items():
    assert set(outcomes) <= set(affected), name


def clean_full(name):
    """Clean instructions on all 10,030: clean runs on the affected variants plus official Language outcomes."""
    assert set(clean_affected[name]) == set(affected), f'{name} has no full clean run'
    return {k: official[name][k] if c == LANGUAGE else clean_affected[name][k] for k, c in category.items()}


clean = {name: clean_full(name) for name in ('oftplus', 'tv_finetuned')}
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


# ---- Table: headline ------------------------------------------------------------------------------------------
rows = []
for name, label, speed_key, params in MODELS:
    lat = latency[speed_key]
    mark = r'$^\dagger$' if name == 'tv_released' else ''
    rows.append([label, params, f'{rate(official[name]):.1f}',
                 f'{rate(clean[name]):.1f}' if name in clean else '--',
                 f'{libero_mean(name):.1f}', f'{float(lat["ms_per_query_A30_batch1"]):.1f}{mark}',
                 lat['actions_per_query'], f'{lat["ms_per_executed_action"]}{mark}',
                 memory(lat['peak_gpu_gb']) + mark])
write('turbovla_headline', 'TurboVLA and OpenVLA-OFT: success rates (\\%), speed and memory.', 'tab:turbovla-headline',
      'lrrrrrrrr',
      r'Model & Params & \multicolumn{2}{c}{LIBERO-Plus} & LIBERO & \multicolumn{3}{c}{Speed} & Memory \\'
      r' \cmidrule(lr){3-4} \cmidrule(lr){6-8} & & Official & Clean & & ms/query & Actions/query & ms/action & (GB)',
      rows, wide=True,
      footnote='LIBERO-Plus: all 10,030 variants, one trial each. Clean: clean instructions on the 8,493 affected '
               'variants and official instructions on the 1,537 Language variants; measured on all variants only for '
               'OpenVLA-OFT+ and fine-tuned TurboVLA. LIBERO: 2,000 episodes. Speed: batch 1, end to end on one A30; '
               'ms/action is query latency divided by actions executed per query; memory is peak GPU memory. '
               '$^\\dagger$Not measured separately; same architecture as fine-tuned TurboVLA. Published LIBERO-Plus '
               'scores~\\cite{liberoplus2025}: OpenVLA-OFT$_m$ 67.9, OpenVLA-OFT+ 79.5.')

# ---- Table: categories (official instructions) ----------------------------------------------------------------
rows = []
for name, label, _, _ in MODELS:
    rows.append([label, *[f'{rate(official[name], [k for k in category if category[k] == c]):.1f}' for c, _ in CATS],
                 f'{rate(official[name]):.1f}'])
def gain_row(label, before, after):
    cells = []
    for c, _ in CATS + [('all', 'All')]:
        keys = [k for k in category if c == 'all' or category[k] == c]
        _, _, p = mcnemar(official[before], official[after], keys)
        cells.append(signed(rate(official[after], keys) - rate(official[before], keys)) + ('*' if p < 0.05 else ''))
    return [label, *cells]


rows += ['mid', gain_row('OFT+ gain', 'oft', 'oftplus'), gain_row('TurboVLA gain', 'tv_released', 'tv_finetuned')]
counts = [f'{sum(1 for k in category if category[k] == c):,}' for c, _ in CATS]
rows += [['Variants', *counts, f'{len(category):,}']]
write('turbovla_categories', 'LIBERO-Plus success by perturbation, official instructions (\\%).',
      'tab:turbovla-categories', 'l' + 'r' * 8,
      'Model & ' + ' & '.join(s for _, s in CATS) + ' & All', rows, wide=True,
      footnote='Gains from LIBERO-Plus fine-tuning, paired on the same variants: OpenVLA-OFT to OpenVLA-OFT+, and '
               'released to fine-tuned TurboVLA. '
               '*Significant at the 5\\% level (McNemar).')

# ---- Table: prompt contamination (clean minus official on affected variants) --------------------------------------
rows = []
stage_a = sorted(clean_affected['oft'])
for name, label, _, _ in MODELS:
    keys = sorted(clean_affected[name])
    assert name in ('oftplus', 'tv_finetuned') or len(keys) == 1000
    _, _, p = mcnemar(official[name], clean_affected[name], keys)
    o, c = rate(official[name], keys), rate(clean_affected[name], keys)
    rows.append([label, f'{len(keys):,}', f'{o:.1f}', f'{c:.1f}', signed(c - o), fmt_p(p)])
write('turbovla_contamination', 'Effect of removing prompt contamination on the affected variants (\\%).',
      'tab:turbovla-contamination',
      'lrrrrr', r'Model & $n$ & Official & Clean & Change & $p$', rows,
      footnote='$n=1{,}000$: stage A, the first 1,000 affected variants. $p$: McNemar, paired with the same model\'s official run.', colsep='4pt')

# ---- Table: clean vs clean, OpenVLA-OFT+ vs fine-tuned TurboVLA ----------------------------------------------
rows = []
a, b = clean['oftplus'], clean['tv_finetuned']
for c, short in CATS + [('all', 'All')]:
    keys = [k for k in category if c == 'all' or category[k] == c]
    _, _, p = mcnemar(a, b, keys)
    rows.append([short, f'{rate(a, keys):.1f}', f'{rate(b, keys):.1f}', signed(rate(b, keys) - rate(a, keys)),
                 fmt_p(p)])
write('turbovla_clean', 'Clean-instruction success by perturbation, all 10,030 variants (\\%).', 'tab:turbovla-clean',
      'lrrrr', r'Perturbation & OFT+ & TurboVLA & Difference & $p$', rows,
      footnote='TurboVLA: fine-tuned. Difference: TurboVLA minus OpenVLA-OFT+. $p$: McNemar, paired by variant; the '
               'environment seeds differ (zero and seven), so pairing is approximate.')

# ---- Table: training on reworded instructions (R) vs the extra-epoch control (C) --------------------------------
# Both continue fine-tuned TurboVLA for one more epoch (docs/plans/PLAN_turbovla_reword.md). C ran clean instructions
# on all 10,030 variants; R ran clean on the affected variants and official on all (Language outcomes from the latter).
rw_official = load('turbovla_reword/lp_eval_rwR')
rw_clean_affected = load('turbovla_reword/lp_t1_rwR_clean')
rw_c = load('turbovla_reword/lp_eval_rwC_clean')
assert set(rw_official) == set(category) and set(rw_clean_affected) == set(affected) and set(rw_c) == set(category)
rw_r = {k: rw_official[k] if c == LANGUAGE else rw_clean_affected[k] for k, c in category.items()}


def libero_std(run):
    runs = [json.load(open(p)) for p in sorted(glob.glob(str(RES / 'turbovla_reword/libero_std' / run / '*.json')))]
    assert len(runs) == 8 and sum(r['total_episodes'] for r in runs) == 2000
    return 100 * sum(r['total_successes'] for r in runs) / 2000


rows = []
for c, short in CATS + [('all', 'All')]:
    keys = [k for k in category if c == 'all' or category[k] == c]
    _, _, p = mcnemar(rw_c, rw_r, keys)
    rows.append([short, f'{rate(clean["tv_finetuned"], keys):.1f}', f'{rate(rw_c, keys):.1f}',
                 f'{rate(rw_r, keys):.1f}', signed(rate(rw_r, keys) - rate(rw_c, keys)), fmt_p(p)])
# LIBERO p: paired by episode from the evaluator logs, which are not archived; value from
# results/turbovla_reword/reports/libero_std_C_vs_R.md (z = 1.09, p = 0.276).
rows += ['mid', ['All, official', f'{rate(official["tv_finetuned"]):.1f}', '--', f'{rate(rw_official):.1f}', '--', '--'],
         ['LIBERO', f'{libero_mean("tv_finetuned"):.1f}', f'{libero_std("reword_C"):.1f}',
          f'{libero_std("reword_R"):.1f}', signed(libero_std('reword_R') - libero_std('reword_C')), '0.28']]
write('turbovla_reword', 'TurboVLA trained one more epoch with reworded (R) or unchanged (C) instructions (\\%).',
      'tab:turbovla-reword', 'lrrrrr', r'Perturbation & Fine-tuned & C & R & R$-$C & $p$', rows,
      footnote='LIBERO-Plus rows use clean instructions on all 10,030 variants, except ``All, official\'\'. '
               'Fine-tuned: the model of Table~\\ref{tab:turbovla-headline}, the starting point of C and R. '
               '$p$: McNemar, R paired with C by variant (LIBERO: by episode). LIBERO: 2,000 episodes.',
      colsep='4pt')

# ---- Numbers quoted in the prose, printed for checking --------------------------------------------------------
keys = list(category)
print('fine-tuning gain', round(rate(official['tv_finetuned']) - rate(official['tv_released']), 2),
      '+-', round(paired_ci(official['tv_released'], official['tv_finetuned'], keys), 2),
      'flips', mcnemar(official['tv_released'], official['tv_finetuned'], keys))
print('OFT -> OFT+', round(rate(official['oftplus']) - rate(official['oft']), 2))
print('clean vs clean flips', mcnemar(a, b, keys))
print('affected only: OFT+ %.1f TurboVLA %.1f p %.2g' % (rate(a, affected), rate(b, affected),
                                                         mcnemar(a, b, affected)[2]))

for name, a_, b_ in (('reword R vs C clean', rw_c, rw_r), ('C vs fine-tuned clean', clean['tv_finetuned'], rw_c),
                     ('R vs fine-tuned clean', clean['tv_finetuned'], rw_r),
                     ('R vs fine-tuned official', official['tv_finetuned'], rw_official)):
    for c in [c for c, _ in CATS] + ['all']:
        keys = [k for k in category if c == 'all' or category[k] == c]
        print(name, c, round(rate(a_, keys), 1), round(rate(b_, keys), 1), mcnemar(a_, b_, keys))
for suite in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
    keys = [k for k in category if k[0] == suite]
    print('suite', suite, 'C clean %.1f R clean %.1f R official %.1f fine-tuned official %.1f' % (
        rate(rw_c, keys), rate(rw_r, keys), rate(rw_official, keys), rate(official['tv_finetuned'], keys)))
print('affected only: R official %.1f R clean %.1f' % (rate(rw_official, affected), rate(rw_clean_affected, affected)))

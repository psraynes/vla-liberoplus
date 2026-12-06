"""LIBERO-Plus success against cost per executed action (Fig. success-latency).

Reads figures/success_latency.json, written by tools/generate_tables.py, and writes figures/success_latency.pdf.

    python3 tools/generate_tables.py && python3 tools/generate_success_latency_figure.py

Needs matplotlib. Filled markers: official instructions; hollow markers: clean instructions, joined to the same
model's official marker. Colours: the validated categorical palette (slots 1-3); each family also has its own marker
shape and every point a text label, so identity does not rely on colour.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPORT = Path(__file__).resolve().parents[1]
points = json.loads((REPORT / 'figures' / 'success_latency.json').read_text())

FAMILY = {  # colour, marker
    'OpenVLA-OFT': ('#257de0', 'o'),
    'TurboVLA': ('#f47230', 's'),
    'SmolVLA': ('#00b894', '^'),
}
TEXT, GRID = '#333333', '#e3e3e3'
# Points that share a latency are spread horizontally for legibility (stated in the caption), and each label is
# placed by hand: (x offset in ms, label x offset in points, label y offset in points, alignment).
LAYOUT = {
    ('OpenVLA-OFT', 'OpenVLA-OFT'): (0.0, -7, -3, 'right'),
    ('OpenVLA-OFT', 'OpenVLA-OFT+'): (0.0, -7, 3, 'right'),
    ('TurboVLA', 'released'): (0.0, 7, 0, 'left'),
    ('TurboVLA', 'fine-tuned'): (-0.45, 9, 0, 'left'),
    ('TurboVLA', 'fine-tuned + reworded'): (0.45, 7, -2, 'left'),
    ('SmolVLA', 'released'): (0.0, -7, 0, 'right'),
    ('SmolVLA', 'FT-reword'): (0.0, -7, 3, 'right'),
}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.edgecolor': '#9c9c9c', 'axes.linewidth': 0.6,
    'xtick.color': TEXT, 'ytick.color': TEXT, 'axes.labelcolor': TEXT, 'xtick.major.width': 0.6,
    'ytick.major.width': 0.6, 'pdf.fonttype': 42,
})
fig, ax = plt.subplots(figsize=(3.45, 2.45))
for p in points:
    colour, marker = FAMILY[p['family']]
    dx, lx, ly, ha = LAYOUT[(p['family'], p['label'])]
    x = p['ms_per_action'] + dx
    if p['clean'] is not None:
        ax.plot([x, x], [p['official'], p['clean']], color=colour, lw=1.2, zorder=2, solid_capstyle='butt')
        ax.scatter([x], [p['clean']], s=34, marker=marker, facecolor='white', edgecolor=colour, linewidth=1.4,
                   zorder=4)
    ax.scatter([x], [p['official']], s=34, marker=marker, color=colour, edgecolor='white', linewidth=0.8, zorder=5)
    name = p['label'] if p['family'] == 'OpenVLA-OFT' else f"{p['family']} {p['label']}"
    ax.annotate(name, (x, p['official']), xytext=(lx, ly), textcoords='offset points', ha=ha, va='center',
                fontsize=6.5, color=TEXT)

ax.set_xlim(0, 22)
ax.set_xticks([0, 5, 10, 15, 20])
ax.set_ylim(20, 90)
ax.set_xlabel('Milliseconds per executed action (A30, batch 1)')
ax.set_ylabel('LIBERO-Plus success (%)')
ax.grid(True, color=GRID, lw=0.5)
ax.set_axisbelow(True)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)

fam = [Line2D([], [], marker=m, color=c, ls='', markersize=5, label=f) for f, (c, m) in FAMILY.items()]
kind = [Line2D([], [], marker='o', color='#666666', ls='', markersize=5, label='official instructions'),
        Line2D([], [], marker='o', color='#666666', markerfacecolor='white', ls='', markersize=5,
               label='clean instructions')]
handles = [fam[0], kind[0], fam[1], kind[1], fam[2]]  # legend fills by column: families on row 1, fill on row 2
ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5,
          handletextpad=0.3, columnspacing=1.0, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
out = REPORT / 'figures' / 'success_latency.pdf'
fig.savefig(out)
fig.savefig(out.with_suffix('.png'), dpi=300)
print('wrote', out)

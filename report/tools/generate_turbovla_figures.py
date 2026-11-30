"""Build the TurboVLA / OpenVLA-OFT+ rollout grid from recorded LIBERO-Plus evaluation videos.

    python3 tools/generate_turbovla_figures.py <video root>

<video root> holds the eval-kit video sets (lp_eval_full_videos, lp_eval_ft_videos, lp_eval_oftplus_videos), named
<suite>/taskNNNN_success|failure.mp4; see docs/findings/RESULTS.md section 9. The videos are not in Git.
Requires imageio-ffmpeg, Pillow and numpy. Writes figures/turbovla_rollout_grid.png and
figures/turbovla_figure_provenance.json. Frames are cropped to the scene camera (left half of each 512x256 frame) and
otherwise unaltered; only the layout, borders and labels are added.
"""
import hashlib
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPORT = Path(__file__).resolve().parents[1]
OUT = REPORT / 'figures'
FONT = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
FONT_BOLD = '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'

# The five variants shown on the checkpoint slide: suite, task id, perturbation category.
COLUMNS = [('libero_goal', 755, 'Camera viewpoint'), ('libero_object', 2257, 'Light'),
           ('libero_goal', 1552, 'Sensor noise'), ('libero_object', 57, 'Background'),
           ('libero_spatial', 269, 'Robot initial state')]
ROWS = [('lp_eval_full_videos', 'TurboVLA\nreleased'), ('lp_eval_ft_videos', 'TurboVLA\nfine-tuned'),
        ('lp_eval_oftplus_videos', 'OpenVLA-\nOFT+')]

TILE, PAD, BORDER, LEFT, TOP = 256, 8, 6, 150, 46
GREEN, RED, GREY = (0, 128, 60), (200, 30, 30), (110, 110, 110)


def find_clip(root, run, suite, task):
    hits = sorted((root / run / suite).glob(f'task{task:04d}_*.mp4'))
    assert len(hits) == 1, f'expected one clip for {run}/{suite}/{task}, found {hits}'
    return hits[0]


def frames(path):
    reader = imageio_ffmpeg.read_frames(str(path))
    meta = next(reader)
    w, h = meta['size']
    out = [np.frombuffer(f, np.uint8).reshape(h, w, 3) for f in reader]
    return meta, out


def scene(frame):
    return Image.fromarray(frame[:, : frame.shape[1] // 2].copy()).resize((TILE, TILE), Image.LANCZOS)


def main(root):
    font, bold = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT_BOLD, 22)
    cell = TILE + 2 * BORDER + PAD
    width, height = LEFT + len(COLUMNS) * cell, TOP + (len(ROWS) + 1) * cell
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    provenance = {'description': 'Recorded LIBERO-Plus evaluation frames (scene camera only); layout, borders and '
                                 'labels added. No new rollouts, edits or generated imagery.', 'panels': []}

    def place(tile, row, col, colour):
        x, y = LEFT + col * cell, TOP + row * cell
        draw.rectangle([x, y, x + TILE + 2 * BORDER - 1, y + TILE + 2 * BORDER - 1], fill=colour)
        img.paste(tile, (x + BORDER, y + BORDER))

    for col, (suite, task, label) in enumerate(COLUMNS):
        x = LEFT + col * cell + (TILE + 2 * BORDER) // 2
        draw.text((x, TOP // 2), label, font=bold, fill='black', anchor='mm')
        for row, (run, _) in enumerate(ROWS):
            path = find_clip(root, run, suite, task)
            meta, clip = frames(path)
            success = path.stem.endswith('success')
            if row == 0:  # starting scene, from the released-model clip
                place(scene(clip[0]), 0, col, GREY)
            place(scene(clip[-1]), row + 1, col, GREEN if success else RED)
            provenance['panels'].append({
                'run': run, 'suite': suite, 'task_id': task, 'category': label, 'success': success,
                'file': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'frame_count': len(clip), 'fps': meta['fps'],
                'displayed_frames': [0, len(clip) - 1] if row == 0 else [len(clip) - 1]})

    for row, label in enumerate(['Start'] + [r[1] for r in ROWS]):
        y = TOP + row * cell + (TILE + 2 * BORDER) // 2
        draw.multiline_text((LEFT // 2 - 4, y), label, font=font, fill='black', anchor='mm', align='center')

    OUT.mkdir(exist_ok=True)
    img.save(OUT / 'turbovla_rollout_grid.png', optimize=True)
    (OUT / 'turbovla_figure_provenance.json').write_text(json.dumps(provenance, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]).expanduser())

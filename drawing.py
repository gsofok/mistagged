"""Pictures for the app: sharp digits, and a diagram of how the model decided."""
import base64
import io
from html import escape

import numpy as np
from PIL import Image

RED, GREEN, GRAY, TEXT, PANEL = "#FF7D66", "#4FD1B5", "#5B7069", "#EDF4F1", "#1A2723"
MAX_LABELS, MAX_INPUTS, MAX_LINES = 10, 8, 70


def draw_digit(pixels):
    """Turn 64 brightness values (0 to 16) into a sharp picture the table can show."""
    grid = np.pad(pixels.to_numpy(float).reshape(8, 8), 1)  # an empty border, so the digit has space around it
    small = Image.fromarray((grid * 255 / 16).astype(np.uint8))
    smooth = np.asarray(small.resize((256, 256), Image.Resampling.BICUBIC), dtype=float) / 255
    # Raising the contrast turns the blurry edges of the enlarged picture into clean ones.
    sharp = np.clip((smooth - 0.42) / 0.12, 0, 1)
    file = io.BytesIO()
    Image.fromarray((sharp * 255).astype(np.uint8)).save(file, "PNG")
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def draw_decision(chances, pushes, current, pixels=None):
    """Draw the row's inputs, the strongest clues, and the chance of each label, as an SVG."""
    suggested = chances.idxmax()
    shown = chances.nlargest(MAX_LABELS).index.union([current])
    pushes = pushes.loc[shown]
    height = 520

    def color(label):
        return GREEN if label == suggested else RED if label == current else GRAY

    parts = []
    if pixels is not None:
        cell = 40
        starts = {}
        for i, (name, value) in enumerate(pixels.items()):
            x, y = i % 8 * cell, 100 + i // 8 * cell
            starts[name] = (x + cell / 2, y + cell / 2)
            parts.append(f'<rect x="{x + 1}" y="{y + 1}" width="{cell - 2}" height="{cell - 2}" rx="4" '
                         f'fill="{TEXT}" fill-opacity="{0.06 + 0.94 * value / 16:.2f}"/>')
    else:
        strongest = pushes.abs().max().nlargest(MAX_INPUTS).index
        pushes = pushes[strongest]
        gap = height / len(strongest)
        starts = {}
        for i, name in enumerate(strongest):
            y = gap * (i + 0.5)
            starts[name] = (300, y)
            text = name if len(name) <= 26 else name[:25] + "…"
            parts.append(f'<text x="282" y="{y + 7}" text-anchor="end" font-size="20" fill="{TEXT}">{escape(text)}</text>'
                         f'<circle cx="300" cy="{y}" r="8" fill="{TEXT}"/>')

    gap = height / len(shown)
    ends = {label: (600, gap * (i + 0.5)) for i, label in enumerate(shown)}
    clues = pushes.stack()
    clues = clues[clues > 0].nlargest(MAX_LINES)
    # Weakest first, so the strongest clues end up on top.
    for (label, name), strength in clues[::-1].items():
        (x1, y1), (x2, y2) = starts[name], ends[label]
        share = strength / clues.max()
        parts.append(f'<path d="M{x1} {y1} C{(x1 + x2) / 2} {y1} {(x1 + x2) / 2} {y2} {x2} {y2}" fill="none" '
                     f'stroke="{color(label)}" stroke-width="{0.5 + 5 * share:.1f}" stroke-opacity="{0.25 + 0.6 * share:.2f}"/>')

    for label, (x, y) in ends.items():
        text = str(label) if len(str(label)) <= 12 else str(label)[:11] + "…"
        strong = label in (suggested, current)
        parts.append(f'<circle cx="{x}" cy="{y}" r="12" fill="{color(label)}"/>'
                     f'<text x="{x + 24}" y="{y + 8}" font-size="24" font-weight="{700 if strong else 400}" '
                     f'fill="{color(label) if strong else TEXT}">{escape(text)}</text>'
                     f'<rect x="770" y="{y - 8}" width="130" height="16" rx="8" fill="{PANEL}"/>'
                     f'<rect x="770" y="{y - 8}" width="{130 * chances[label]:.1f}" height="16" rx="8" fill="{color(label)}"/>'
                     f'<text x="912" y="{y + 7}" font-size="20" fill="{TEXT}">{chances[label]:.0%}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {height}" width="980" height="{height}" '
            f'font-family="sans-serif">{"".join(parts)}</svg>')

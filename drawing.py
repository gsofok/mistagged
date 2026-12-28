"""Pictures for the app: sharp digits, and a diagram of how the model decided."""
import base64
import io
from html import escape

import numpy as np
from PIL import Image, ImageOps

RED, GREEN, GRAY, TEXT, PANEL = "#FF7D66", "#4FD1B5", "#5B7069", "#EDF4F1", "#1A2723"
DARK = "#0E1614"
SIDE = 28  # the digit pictures are 28 by 28 pixels
MAX_LABELS, MAX_INPUTS, MAX_LINES = 10, 8, 70


def draw_digit(pixels):
    """Turn 784 brightness values (0 to 255) into a picture the table can show."""
    small = ImageOps.colorize(Image.fromarray(pixels.to_numpy(np.uint8).reshape(SIDE, SIDE)), PANEL, TEXT)
    file = io.BytesIO()
    small.resize((224, 224), Image.Resampling.BICUBIC).save(file, "PNG")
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
        cell = 320 / SIDE
        starts = {}
        for i, (name, value) in enumerate(pixels.items()):
            x, y = i % SIDE * cell, 100 + i // SIDE * cell
            starts[name] = (x + cell / 2, y + cell / 2)
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell - 1:.1f}" height="{cell - 1:.1f}" rx="2" '
                         f'fill="{TEXT}" fill-opacity="{0.06 + 0.94 * value / 255:.2f}"/>')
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
    ends = {label: (590, gap * (i + 0.5)) for i, label in enumerate(shown)}
    names = {label: str(label) if len(str(label)) <= 12 else str(label)[:11] + "…" for label in shown}
    tag_width = 44 + 12 * max(map(len, names.values()))
    clues = pushes.stack()
    clues = clues[clues > 0].nlargest(MAX_LINES)
    # Weakest first, so the strongest clues end up on top.
    for (label, name), strength in clues[::-1].items():
        (x1, y1), (x2, y2) = starts[name], ends[label]
        share = strength / clues.max()
        parts.append(f'<path d="M{x1} {y1} C{(x1 + x2) / 2} {y1} {(x1 + x2) / 2} {y2} {x2} {y2}" fill="none" '
                     f'stroke="{color(label)}" stroke-width="{0.5 + 5 * share:.1f}" stroke-opacity="{(0.25 + 0.6 * share) * (1 if label in (suggested, current) else 0.5):.2f}"/>')

    for label, (x, y) in ends.items():
        # Each label is a paper tag, and the clues are the strings tied to its hole.
        strong = label in (suggested, current)
        tag = f"M{x - 12} {y} L{x + 4} {y - 18} H{x + tag_width - 20} V{y + 18} H{x + 4} Z"
        parts.append(f'<path d="{tag}" fill="{color(label) if strong else PANEL}" '
                     f'stroke="{color(label)}" stroke-width="2" stroke-linejoin="round"/>'
                     f'<circle cx="{x + 4}" cy="{y}" r="4" fill="{DARK}"/>'
                     f'<text x="{x + 18}" y="{y + 7}" font-size="20" font-weight="{600 if strong else 400}" '
                     f'fill="{DARK if strong else TEXT}">{escape(names[label])}</text>'
                     f'<rect x="780" y="{y - 4}" width="120" height="8" rx="4" fill="{PANEL}"/>'
                     f'<rect x="780" y="{y - 4}" width="{120 * chances[label]:.1f}" height="8" rx="4" fill="{color(label)}"/>'
                     f'<text x="912" y="{y + 7}" font-size="20" fill="{TEXT}">{chances[label]:.0%}</text>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 {height}" width="980" height="{height}" '
            f'font-family="sans-serif">{"".join(parts)}</svg>')

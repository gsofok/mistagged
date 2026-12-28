"""Pictures for the app: sharp digits, and a diagram of how the model decided."""
import base64
import io
from html import escape

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps

RED, GREEN, GRAY, TEXT, PANEL = "#FF7D66", "#4FD1B5", "#5B7069", "#EDF4F1", "#1A2723"
DARK = "#0E1614"
SIDE = 28  # the digit pictures are 28 by 28 pixels
MAX_LABELS, MAX_INPUTS = 10, 8


def draw_digit(pixels, paper=True):
    """Turn 784 brightness values (0 to 255) into a sharp picture.

    On paper, the digit is dark ink and fills the picture. Otherwise it is light, and every pixel keeps its place.
    """
    small = Image.fromarray(pixels.to_numpy(np.uint8).reshape(SIDE, SIDE))
    left, top, right, bottom = 0, 0, SIDE, SIDE
    if paper and (box := small.point(lambda value: 255 * (value > 60)).getbbox()):
        size = max(box[2] - box[0], box[3] - box[1]) + 5
        left, top = (box[0] + box[2] - size) / 2, (box[1] + box[3] - size) / 2
        right, bottom = left + size, top + size
    large = small.transform((224, 224), Image.Transform.EXTENT, (left, top, right, bottom), Image.Resampling.BICUBIC)
    # Enlarging blurs the edges. Smoothing and then raising the contrast gives clean, sharp ones.
    smooth = large.filter(ImageFilter.GaussianBlur(4 if paper else 2.5))
    sharp = smooth.point(lambda value: (value / 255 - 0.4) / 0.12 * 255 + 127)
    file = io.BytesIO()
    background, ink = (TEXT, DARK) if paper else (PANEL, TEXT)
    ImageOps.colorize(sharp, background, ink).save(file, "PNG")
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def draw_hero(rows):
    """Draw a row of digit pictures, each with its label on a hanging tag. The last tag is the wrong one."""
    parts = []
    for i, (_, row) in enumerate(rows.iterrows()):
        wrong = i == len(rows) - 1
        x = i * 144
        parts.append(f'<clipPath id="c{i}"><rect x="{x}" width="116" height="116" rx="12"/></clipPath>'
                     f'<image x="{x}" width="116" height="116" clip-path="url(#c{i})" href="{draw_digit(row.drop("label"))}"/>'
                     f'<g transform="translate({x + 58} 116)"><g class="{"wrong" if wrong else ""}">'
                     f'<path d="M0 0 V34" stroke="{RED if wrong else GRAY}" stroke-width="2"/>'
                     f'<path d="M0 22 L18 38 V84 H-18 V38 Z" fill="{RED if wrong else PANEL}" '
                     f'stroke="{RED if wrong else GRAY}" stroke-width="2" stroke-linejoin="round"/>'
                     f'<circle cy="36" r="4" fill="{DARK}"/>'
                     f'<text y="72" text-anchor="middle" font-size="26" font-weight="600" '
                     f'fill="{DARK if wrong else TEXT}">{escape(str(row["label"]))}</text></g></g>')
    # The wrong tag swings once when the page opens, then hangs crooked.
    style = """.wrong { transform: rotate(-14deg); animation: swing 1.8s cubic-bezier(0.22, 1, 0.36, 1) }
        @keyframes swing { 0% { transform: rotate(0) } 25% { transform: rotate(-32deg) } 50% { transform: rotate(-2deg) }
                           75% { transform: rotate(-19deg) } }
        @media (prefers-reduced-motion: reduce) { .wrong { animation: none } }"""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 206" width="980" height="206" '
            f'font-family="sans-serif"><style>{style}</style>{"".join(parts)}</svg>')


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
        # The model adds up one small clue per pixel, so a square's clue is the sum of its 4 by 4 pixels.
        left, top, cell = 30, 80, 400 / 7
        squares = [f"{'ABCDEFG'[i // SIDE // 4]}{i % SIDE // 4 + 1}" for i in range(SIDE * SIDE)]
        pushes = pushes[pixels.index].T.groupby(squares).sum().T
        starts = {name: (left + (int(name[1]) - 0.5) * cell, top + ("ABCDEFG".index(name[0]) + 0.5) * cell)
                  for name in pushes.columns}
        # Only the strongest strings to the two labels in question, so that each one can be followed.
        clues = pd.concat([pushes.loc[[label]].stack().nlargest(count)
                           for label, count in {current: 4, suggested: 8}.items()])
        parts.append(f'<clipPath id="digit"><rect x="{left}" y="{top}" width="400" height="400" rx="12"/></clipPath>'
                     f'<g clip-path="url(#digit)"><image x="{left}" y="{top}" width="400" height="400" '
                     f'href="{draw_digit(pixels, paper=False)}"/>')
        for i in range(1, 7):
            parts.append(f'<path d="M{left + i * cell:.1f} {top} V{top + 400} M{left} {top + i * cell:.1f} H{left + 400}" '
                         f'stroke="{GRAY}" stroke-width="1.5"/>')
        parts.append('</g>')
        for i in range(7):
            parts.append(f'<text x="{left + (i + 0.5) * cell:.1f}" y="{top - 12}" text-anchor="middle" font-size="20" '
                         f'fill="{TEXT}">{i + 1}</text><text x="{left - 14}" y="{top + (i + 0.5) * cell + 7:.1f}" '
                         f'text-anchor="middle" font-size="20" fill="{TEXT}">{"ABCDEFG"[i]}</text>')
        for (label, name), strength in clues[clues > 0].items():
            x, y = starts[name]
            parts.append(f'<rect x="{x - cell / 2 + 2:.1f}" y="{y - cell / 2 + 2:.1f}" width="{cell - 4:.1f}" '
                         f'height="{cell - 4:.1f}" rx="6" fill="{color(label)}" fill-opacity="0.3" '
                         f'stroke="{color(label)}" stroke-width="3"/>')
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
    if pixels is None:
        clues = pushes.stack()
    clues = clues[clues > 0].sort_values(ascending=False)
    # Weakest first, so the strongest clues end up on top.
    for (label, name), strength in clues[::-1].items():
        (x1, y1), (x2, y2) = starts[name], ends[label]
        share = strength / clues.max()
        parts.append(f'<path d="M{x1} {y1} C{(x1 + x2) / 2} {y1} {(x1 + x2) / 2} {y2} {x2} {y2}" fill="none" '
                     f'stroke="{color(label)}" stroke-width="{0.5 + 5 * share:.1f}" stroke-opacity="{(0.25 + 0.6 * share) * (1 if label in (suggested, current) else 0.5):.2f}"/>'
                     f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="6" fill="{color(label)}" stroke="{DARK}" stroke-width="2"/>')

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

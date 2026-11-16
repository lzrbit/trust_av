"""Unified figure style for the manuscript figures (version 10).

One palette and one set of typographic rules for every main and supplementary
figure. Within a figure a colour has one meaning:

* scenario identity (LC, SVM, HB, MB) always uses ``SCENARIO``;
* trust items (overall, ACC, LKS) always use ``ITEM``;
* signed quantities use ``DIVERGING`` (navy - neutral grey - vermilion), and the
  direction of an input change uses ``DIRECTION``;
* magnitudes on a continuous scale (heatmaps, densities) use ``SEQUENTIAL``;
* ordered factor levels (distance, speed, braking, ACC style) use single-hue
  light-to-dark ramps from ``ramp``. Ramps are not used for unordered
  categories or merely to separate adjacent bars;
* unordered categories use distinct hues: ``MODEL`` (reference, Ridge,
  LightGBM), ``FAMILY`` (the seven input families; Okabe-Ito based),
  ``SUPPORT`` (common-support categories) and ``PREDICTED``/``OBSERVED``;
* country sample-size groups use ``SAMPLE``: plum for n >= 30, light plum for
  2 <= n < 30 and a hollow marker with a plum outline for n = 1.

Categorical sets were checked for colour-vision-deficiency separation
(OKLab Delta E, Machado et al. 2009 simulation).
"""
from __future__ import annotations

import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap, to_rgb

MM = 1 / 25.4

# ---------------------------------------------------------------- neutrals
INK = '#1F2328'         # text, axes, primary neutral marks
SLATE = '#4A525B'       # dark neutral data colour
GREY = '#8C959F'        # secondary data, small samples
GREY_LIGHT = '#C9CFD5'  # tertiary fills, reference marks
RULE = '#D5DAE0'        # zero lines and other reference rules
WASH = '#EEF1F4'        # background bands, shading

# ------------------------------------------------------- categorical roles
SCENARIO = {'LC': '#2F5597', 'SVM': '#0E9F87', 'HB': '#DD4F3D', 'MB': '#D9952A'}
SCENARIO_KEYS = {'B1': 'LC', 'B2': 'SVM', 'B3': 'HB', 'B4': 'MB'}
ITEM = {'overall': '#4A525B', 'acc': '#A0478E', 'lks': '#2F92C9'}
# Signed direction of an input edit or of a contrast (matches DIVERGING poles)
DIRECTION = {'decrease': '#3A64A8', 'increase': '#C9503E'}
# Sample-size groups in country displays: fill colours, plus the outline of the
# hollow n = 1 marker
SAMPLE = {'large': '#793974', 'small': '#D3B1CF', 'single': 'white', 'single_edge': '#A572A0'}
# The seven input families of the risk model (display names), Okabe-Ito based
FAMILY = {
    'Stimulus identity': '#3F4A56',
    'Demographics': '#D55E00',
    'Reported country': '#CC79A7',
    'Initial trust': '#56B4E9',
    'Initial acceptance': '#009E73',
    'Automation use': '#0072B2',
    'Driving habits': '#E69F00',
}
# LC lateral behaviour (nominal categories; same colours in Supplementary Figs S7b, S8b and S24b).
# Keys are the display labels; the saved keys are '1m/s', '3m/s', 'Fragmented' and 'Abortion'.
LATERAL = {'Normal, 1 m/s': '#3F4A56', 'Normal, 3 m/s': '#56B4E9', 'Fragmented': '#CC79A7', 'Aborted': '#5E3C99'}
# Common-support categories of the one-point input changes (exclusion steps, then eligible)
SUPPORT = {'boundary': '#E4DDD3', 'radius': '#EBC48E', 'neighbours': '#DE9A7E', 'eligible': '#2C7A8C'}

# ------------------------------------------------------------------ OKLCH

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gam(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def oklch(colour):
    """Return (L, C, H in degrees) of a colour."""
    lab = _M2 @ np.cbrt(_M1 @ _lin(to_rgb(colour)))
    return float(lab[0]), float(np.hypot(lab[1], lab[2])), float(np.degrees(np.arctan2(lab[2], lab[1])) % 360)


def from_oklch(L, C, H):
    """Hex colour for an OKLCH triple, reducing chroma until it is in gamut."""
    for k in np.linspace(1, 0, 201):
        lab = np.array([L, C * k * np.cos(np.radians(H)), C * k * np.sin(np.radians(H))])
        rgb = _gam(np.linalg.solve(_M1, np.linalg.solve(_M2, lab) ** 3))
        if (rgb >= -1e-6).all() and (rgb <= 1 + 1e-6).all():
            rgb = np.clip(np.round(rgb * 255), 0, 255).astype(int)
            return '#%02X%02X%02X' % tuple(rgb)
    return '#000000'


def ramp(colour, n, light=0.82, dark=0.46, chroma=(0.55, 1.0)):
    """n light-to-dark steps of one hue (monotone OKLCH lightness).

    Used for ordered levels and for adjacent bars that should read as a
    gradient. ``chroma`` scales the anchor chroma from the light to the dark end.
    """
    L0, C0, H = oklch(colour)
    if n == 1:
        return [colour]
    Ls = np.linspace(light, dark, n)
    Cs = np.linspace(chroma[0], chroma[1], n) * C0
    return [from_oklch(L, C, H) for L, C in zip(Ls, Cs)]


def scenario_ramp(scenario, n, **kw):
    key = SCENARIO_KEYS.get(scenario, scenario)
    return ramp(SCENARIO[key], n, **kw)


# Prediction models: neutral reference, then two distinct hues
MODEL = {'reference': '#C4CAD0', 'ridge': '#E7C440', 'lightgbm': '#5E3C99'}
# Model predictions (LightGBM) and observed values
PREDICTED = MODEL['lightgbm']
OBSERVED = INK

# ----------------------------------------------------------------- colormaps
DIVERGING = LinearSegmentedColormap.from_list(
    'nhb_diverging', ['#22406F', '#3F67A6', '#8FA8D0', '#F2F2F0', '#EBA28F', '#CC4E3A', '#8E2A1E'])
SEQUENTIAL = LinearSegmentedColormap.from_list(
    'nhb_sequential', ['#F5F8FC', '#D3E0F1', '#A4BFE3', '#7298CF', '#4874B5', '#2C5594', '#1A3767'])
SEQUENTIAL_WARM = LinearSegmentedColormap.from_list(
    'nhb_sequential_warm', ['#FBF6F1', '#F6DCCB', '#EFB497', '#E3826A', '#CC5641', '#A43A29', '#6E2318'])
for _cm in (DIVERGING, SEQUENTIAL, SEQUENTIAL_WARM):
    try:
        matplotlib.colormaps.register(_cm)
    except ValueError:
        pass

# ---------------------------------------------------------------- typography
FONT_SIZE = 6.5          # tick labels, legends, annotations
LABEL_SIZE = 7.0         # axis labels
SMALL_SIZE = 6.0         # dense annotations (counts on bars, cell values)
PANEL_LABEL_SIZE = 8.0   # bold lowercase panel letters
LINE = 0.8               # default data line width (pt)
AXIS_LINE = 0.5          # spines and ticks (pt)


def rc(font='Arial'):
    """rcParams for every figure; call before drawing."""
    return {
        'font.family': font, 'font.sans-serif': [font], 'font.size': FONT_SIZE,
        'axes.labelsize': LABEL_SIZE, 'axes.titlesize': LABEL_SIZE, 'axes.linewidth': AXIS_LINE,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'axes.labelpad': 2.0,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.labelsize': FONT_SIZE, 'ytick.labelsize': FONT_SIZE, 'xtick.color': INK, 'ytick.color': INK,
        'xtick.major.size': 2.0, 'ytick.major.size': 2.0, 'xtick.major.width': AXIS_LINE,
        'ytick.major.width': AXIS_LINE, 'xtick.major.pad': 1.5, 'ytick.major.pad': 1.5,
        'xtick.minor.visible': False, 'ytick.minor.visible': False,
        'legend.fontsize': FONT_SIZE, 'legend.frameon': False, 'legend.handlelength': 1.2,
        'legend.handletextpad': 0.4, 'legend.borderaxespad': 0.2, 'legend.columnspacing': 1.0,
        'lines.linewidth': LINE, 'lines.markersize': 3.0, 'patch.linewidth': 0.5,
        'text.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 300, 'figure.facecolor': 'white', 'axes.facecolor': 'none',
        'mathtext.fontset': 'custom', 'mathtext.rm': font, 'mathtext.it': font + ':italic',
        'mathtext.bf': font + ':bold', 'mathtext.fallback': None,
        'hatch.linewidth': 0.5,
    }


# --------------------------------------------------------------- panel labels

def _bbox_mm(fig, artists, renderer):
    """Union of tight bounding boxes (in mm from the bottom-left of the figure)."""
    boxes = []
    for a in artists:
        if hasattr(a, 'get_tightbbox'):
            bb = a.get_tightbbox(renderer)
        else:
            bb = a.get_window_extent(renderer)
        if bb is not None and bb.width > 0 and bb.height > 0:
            boxes.append(bb)
    if not boxes:
        raise ValueError('panel has no visible artists')
    x0 = min(b.x0 for b in boxes); y0 = min(b.y0 for b in boxes)
    x1 = max(b.x1 for b in boxes); y1 = max(b.y1 for b in boxes)
    k = 25.4 / fig.dpi
    return np.array([x0 * k, y0 * k, x1 * k, y1 * k])


def label_panels(fig, groups, dx=1.2, dy=0.4, row_tol=2.5, col_tol=2.5, align=True):
    """Place bold lowercase panel letters tight against each panel.

    ``groups`` is an ordered list of ``(letter, [artists])``; the artists are
    the axes (and colourbars, insets, legends) that make up the panel. Each
    letter is placed ``dx`` mm left of, and ``dy`` mm above, the top-left corner
    of the panel's tight bounding box (tick labels and axis labels included).
    Letters whose panels start at similar heights (within ``row_tol`` mm) share
    one baseline, and letters in the same column share one left edge, so rows
    and columns of letters line up.

    Returns ``{letter: bbox_mm}``; the boxes are reused for standalone panel
    export.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_mm, h_mm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    boxes = {letter: _bbox_mm(fig, artists, renderer) for letter, artists in groups}
    tops = {k: b[3] for k, b in boxes.items()}
    lefts = {k: b[0] for k, b in boxes.items()}
    if align:
        letters = list(boxes)
        for k in letters:  # align rows to the highest top in the row
            row = [j for j in letters if abs(tops[j] - tops[k]) <= row_tol]
            tops[k] = max(boxes[j][3] for j in row)
        for k in letters:  # align columns to the leftmost edge in the column
            col = [j for j in letters if abs(lefts[j] - lefts[k]) <= col_tol]
            lefts[k] = min(boxes[j][0] for j in col)
    fig._panel_letters = []
    for letter, _ in groups:
        x = max(lefts[letter] - dx, 0.3)
        y = min(tops[letter] + dy, h_mm - 0.3)
        t = fig.text(x / w_mm, y / h_mm, letter, fontsize=PANEL_LABEL_SIZE, fontweight='bold',
                     ha='left', va='top' if y >= h_mm - 3 else 'baseline', color=INK)
        t._is_panel_letter = True
        fig._panel_letters.append(t)
    fig._panel_boxes = boxes
    return boxes


def despine(ax, left=True, bottom=True):
    ax.spines['left'].set_visible(left)
    ax.spines['bottom'].set_visible(bottom)
    if not left:
        ax.tick_params(axis='y', length=0)
    if not bottom:
        ax.tick_params(axis='x', length=0)


def zero_line(ax, axis='x', value=0.0, **kw):
    kw = {'color': RULE, 'lw': 0.6, 'zorder': 0, **kw}
    return ax.axvline(value, **kw) if axis == 'x' else ax.axhline(value, **kw)


def colorbar(fig, mappable, cax, label='', orientation='vertical', ticks=None, fmt='%g'):
    from matplotlib.ticker import FormatStrFormatter
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, ticks=ticks)
    if label:
        if orientation == 'vertical':
            cb.ax.set_title(label, fontsize=FONT_SIZE, pad=3, loc='left')
        else:
            cb.set_label(label, fontsize=FONT_SIZE, labelpad=2)
    cb.ax.tick_params(labelsize=FONT_SIZE, length=1.5, width=AXIS_LINE, pad=1.5)
    cb.outline.set_linewidth(0.3)
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
    axis = cb.ax.yaxis if orientation == 'vertical' else cb.ax.xaxis
    axis.set_major_formatter(FormatStrFormatter(fmt))
    return cb


def label_panels_below(fig, groups, dy=1.0, row_tol=2.5):
    """Supplementary convention: bold lowercase letters centred below each panel.

    Each letter sits ``dy`` mm below the bottom of the panel's tight bounding
    box (tick labels and axis labels included). Letters of panels whose
    bottoms lie within ``row_tol`` mm share one baseline. Returns
    ``{letter: bbox_mm}`` of the panels (letters excluded) for panel export.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_mm, h_mm = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    boxes = {letter: _bbox_mm(fig, artists, renderer) for letter, artists in groups}
    bottoms = {k: b[1] for k, b in boxes.items()}
    for k in boxes:
        row = [j for j in boxes if abs(boxes[j][1] - boxes[k][1]) <= row_tol]
        bottoms[k] = min(boxes[j][1] for j in row)
    fig._panel_letters = []
    for letter, _ in groups:
        b = boxes[letter]
        x = (b[0] + b[2]) / 2
        y = max(bottoms[letter] - dy, 0.3)
        t = fig.text(x / w_mm, y / h_mm, letter, fontsize=PANEL_LABEL_SIZE, fontweight='bold',
                     ha='center', va='top', color=INK)
        t._is_panel_letter = True
        fig._panel_letters.append(t)
    fig._panel_boxes = boxes
    return boxes

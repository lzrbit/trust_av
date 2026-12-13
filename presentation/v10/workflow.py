"""General study workflow for main Fig. 1a, drawn entirely as vectors.

The four rounded stages share heading, illustration and text baselines; the
analysis stage is wider than the other three.
Chart glyphs are schematic, with trust segments retaining the reported change
directions; sample volumes come from the saved sample-flow table. Detailed
stimulus drawings and rating-screen mechanics belong to the supplementary figures.
"""
from __future__ import annotations

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.interpolate import CubicSpline

from .. import style_v10 as S


# Stage tints group the workflow; they do not encode study variables.
_STAGE_COLOURS = (
    ("#F6F9FE", "#C4D3E7"),  # blue
    ("#F5FBF7", "#C2DCCA"),  # green
    ("#FFFBF1", "#E6D9B3"),  # amber
    ("#FAF7FD", "#D8CBE6"),  # lilac
)
_QUESTIONNAIRE_ACCENT = "#397A75"
_RISK_ANCHORS = ("#2B9A66", "#E6AE38", "#C94745")  # safe, risky, almost crash
_STAGE_HEADING_Y = 25.5
_LABEL_BASELINE = 2.8


def _text(ax, x, y, text, size=6.5, **kwargs):
    return ax.text(x, y, text, fontsize=size, ha=kwargs.pop("ha", "center"),
                   va=kwargs.pop("va", "center"), color=kwargs.pop("color", S.INK), **kwargs)


def _stage_label(ax, x, text):
    """Place every bottom label on the same typographic baseline."""
    return _text(ax, x, _LABEL_BASELINE, text, va="baseline")


def _line(ax, x, y, colour=S.SLATE, **kwargs):
    return ax.plot(x, y, color=colour, lw=kwargs.pop("lw", 0.7),
                   solid_capstyle="butt", **kwargs)


def _road_pictogram(ax, cx, bottom, scenario):
    """A 10-mm road icon; all four share lane width, length and vehicle scale."""
    scale = 10 / 7.5
    ramp = scenario in ("SVM", "MB")
    left = cx - (2.8 if ramp else 1.8) * scale
    height = 7.5
    colour = S.SCENARIO[scenario]

    def line(xs, ys, colour=S.GREY):
        _line(ax, [left + x * scale for x in xs], [bottom + y * scale for y in ys], colour,
              lw=0.6 if colour == S.GREY else 0.7)

    outline = [(0, 0), (5.6 if ramp else 3.6, 0)]
    if ramp:
        outline += [(5.6, 1.5), (3.6, 6.0)]
    outline += [(3.6, height), (0, height)]
    ax.add_patch(Polygon([(left + x * scale, bottom + y * scale) for x, y in outline],
                         closed=True, facecolor=S.WASH, edgecolor="none", zorder=0))
    line([0, 0], [0, height])
    line([1.8, 1.8], [0, height])
    if ramp:
        line([5.6, 5.6, 3.6, 3.6], [0, 1.5, 6.0, height])
        line([3.6, 3.6], [0, 2.7])
    else:
        line([3.6, 3.6], [0, height])

    def vehicle(x, y, fill):
        ax.add_patch(FancyBboxPatch((left + (x - 0.4) * scale, bottom + y * scale),
                                   0.8 * scale, 1.6 * scale,
                                   boxstyle=f"round,pad=0,rounding_size={0.15 * scale}",
                                   facecolor=fill, edgecolor="none", zorder=4))

    def trajectory(points):
        path = Path([(left + x * scale, bottom + y * scale) for x, y in points],
                    [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>",
                                    mutation_scale=3.0, color=colour, lw=0.7,
                                    shrinkA=0, shrinkB=0, zorder=3))

    vehicle(4.6 if scenario == "SVM" else 2.7, 0.45, S.SLATE)
    if scenario == "LC":
        trajectory([(0.9, 2.0), (0.9, 5.0), (2.7, 3.8), (2.7, 6.9)])
    elif scenario == "SVM":
        trajectory([(4.6, 2.2), (4.6, 4.1), (2.7, 4.7), (2.7, 6.9)])
    elif scenario == "HB":
        vehicle(2.7, 5.25, colour)
        for y in (4.2, 4.7):
            line([2.1, 3.3], [y, y], colour)
    else:
        trajectory([(4.6, 0.9), (4.6, 3.3), (2.7, 3.8), (2.7, 5.5)])
        for y in (6.0, 6.5):
            line([2.1, 3.3], [y, y], colour)


def _scenario_design(ax, left, width):
    # The final ramp is wider than the first road; centre the complete row.
    row_offset = 2 / 3
    for i, scenario in enumerate(("LC", "SVM", "HB", "MB")):
        x = left + width * (i + 0.5) / 4 - row_offset
        _text(ax, x, 21.3, scenario, color=S.SCENARIO[scenario])
        _road_pictogram(ax, x, 8.8, scenario)
    _stage_label(ax, left + width / 2, "105 events")


def _questionnaire_design(ax, left, width):
    # A clipboard with question rows and selected rating circles is a generic
    # questionnaire, not a reconstruction of the study's actual response form.
    x = left + width * 0.27
    paper_left = x - 6
    ax.add_patch(Rectangle((paper_left, 6.1), 12, 14.8, facecolor="white",
                           edgecolor=S.SLATE, linewidth=0.7))
    ax.add_patch(Rectangle((x - 1.9, 20.1), 3.8, 1.7, facecolor="white",
                           edgecolor=S.SLATE, linewidth=0.7))
    _line(ax, [paper_left + 2, paper_left + 10], [18.7, 18.7])
    for row, selected in enumerate((1, 3, 2, 1)):
        y = 16.8 - row * 2.6
        _line(ax, [paper_left + 2, paper_left + 6], [y, y], lw=0.6)
        for choice in range(5):
            ax.add_patch(Circle((paper_left + 2 + choice * 2, y - 1.1), 0.32,
                                facecolor=_QUESTIONNAIRE_ACCENT if choice == selected else "white",
                                edgecolor=_QUESTIONNAIRE_ACCENT, linewidth=0.6))
    _stage_label(ax, x, "Attitudes")

    # A coloured video frame and three risk anchors indicate clip-wise ratings.
    # No thumb or needle: the study does not record a default slider position.
    x = left + width * 0.73
    ax.add_patch(Rectangle((x - 6.3, 12.5), 12.6, 8.4, facecolor="#DCEFE9",
                           edgecolor=_QUESTIONNAIRE_ACCENT, linewidth=0.7))
    ax.add_patch(Polygon([(x - 1.1, 15), (x - 1.1, 18.4), (x + 1.6, 16.7)],
                         closed=True, facecolor=_QUESTIONNAIRE_ACCENT, edgecolor="none"))
    gap = 0.35
    segment = (10.6 - 2 * gap) / 3
    for i, colour in enumerate(_RISK_ANCHORS):
        ax.add_patch(Rectangle((x - 5.3 + i * (segment + gap), 7.5), segment, 1.4,
                               facecolor=colour, edgecolor="none"))
    _stage_label(ax, x, "Risk ratings")


def _data_collection(ax, left, width, counts):
    upper_baseline = (_STAGE_HEADING_Y + _LABEL_BASELINE) / 2
    values = (
        (0.25, upper_baseline, f"{counts['completed_licensed']:,}", "drivers"),
        (0.75, upper_baseline, f"{counts['all_countries']:,}", "countries"),
        (0.25, _LABEL_BASELINE, "16", "events each"),
        (0.75, _LABEL_BASELINE, f"{counts['valid_nonzero_risk_ratings']:,}", "ratings"),
    )
    for fraction, label_y, value, label in values:
        x = left + width * fraction
        _text(ax, x, label_y + 4.4, value, size=9.5, fontweight="bold")
        _text(ax, x, label_y, label, va="baseline")


_REGION = {"Southern": "#D55E00", "Eastern": "#0072B2",
           "Western": "#009E73", "Northern": "#CC79A7"}


def _mini_axes(ax, x0, x1, y0, y1, xticks=(), yticks=()):
    """Thin L-shaped axis with short outward ticks; no tick labels."""
    _line(ax, [x0, x0, x1], [y1, y0, y0], S.GREY, lw=0.55, zorder=1)
    for tick in xticks:
        _line(ax, [tick, tick], [y0, y0 - 0.5], S.GREY, lw=0.55, zorder=1)
    for tick in yticks:
        _line(ax, [x0 - 0.5, x0], [tick, tick], S.GREY, lw=0.55, zorder=1)


def _analysis(ax, left, width):
    # Three mini-charts sit directly on the stage tint and share one axis
    # frame (12.6 x 12.4 mm). Shapes are schematic; only the palettes and the
    # directions of the two trust changes follow the results.
    chart_width, y0, y1 = 12.6, 8.3, 20.7
    step = (width - 3 * chart_width) / 3 + chart_width
    centres = [left + width / 2 + (i - 1) * step for i in range(3)]

    # Risk profiles: four regional samples follow one course at slightly
    # different levels (region colours as in Figs 2 and 4).
    x = centres[0]
    x0, x1 = x - chart_width / 2, x + chart_width / 2
    clips = np.linspace(x0 + 1.3, x1 - 0.9, 6)
    _mini_axes(ax, x0, x1, y0, y1, xticks=clips, yticks=(11.2, 14.6, 18.0))
    positions = np.arange(1, 7)
    fine_positions = np.linspace(1, 6, 201)
    fine_x = np.linspace(clips[0], clips[-1], 201)
    for region, offset in (("Western", 1.5), ("Southern", 1.0),
                           ("Northern", 0.5), ("Eastern", 0.0)):
        values = 10.0 + offset + 7.2 * np.exp(-((positions - 3.6) / 1.45) ** 2)
        curve = CubicSpline(positions, values, bc_type="natural")(fine_positions)
        line, = ax.plot(fine_x, curve, color=_REGION[region], lw=0.8,
                        solid_capstyle="round", solid_joinstyle="round", zorder=2)
        line.get_path().should_simplify = False
    _stage_label(ax, x, "Risk profiles")

    # Trust change: an open marker before and filled markers after the videos,
    # as in Fig. 3a; ACC falls and LKS rises from a similar starting level.
    x = centres[1]
    x0, x1 = x - chart_width / 2, x + chart_width / 2
    before_x, after_x = x0 + 2.6, x1 - 5.2
    _mini_axes(ax, x0, x1, y0, y1, xticks=(before_x, after_x), yticks=(11.2, 14.6, 18.0))
    start = 14.9  # ACC and LKS trust began at similar levels
    for item, after, label in (("acc", 11.2, "ACC"), ("lks", 18.6, "LKS")):
        colour = S.ITEM[item]
        ax.plot([before_x, after_x], [start, after], color=colour, lw=0.8,
                solid_capstyle="round", zorder=2)
        ax.plot([after_x], [after], ls="", marker="o", markersize=2.6,
                markerfacecolor=colour, markeredgecolor=colour,
                markeredgewidth=0.7, zorder=3)
        _text(ax, after_x + 1.2, after, label, size=5.5, color=colour, ha="left")
    ax.plot([before_x], [start], ls="", marker="o", markersize=2.6,
            markerfacecolor="white", markeredgecolor=S.SLATE,
            markeredgewidth=0.7, zorder=4)
    _stage_label(ax, x, "Trust change")

    # Prediction: one dominant stimulus bar and shorter personal families.
    x = centres[2]
    x0, x1 = x - chart_width / 2, x + chart_width / 2
    _mini_axes(ax, x0, x1, y0, y1, xticks=x0 + np.array([0, 3.9, 7.8, 11.7]))
    for i, (length, family) in enumerate((
        (11.3, "Stimulus identity"), (2.9, "Demographics"),
        (2.5, "Reported country"), (2.0, "Initial trust"),
        (1.4, "Automation use"),
    )):
        ax.barh(19.2 - i * 2.35, length, left=x0 + 0.28, height=1.35,
                color=S.FAMILY[family], linewidth=0, zorder=2)
    _stage_label(ax, x, "Prediction")


def draw_workflow(builder, fig, box_mm):
    """Draw four study stages in a 29-mm-high panel and return its axes."""
    counts = builder.table("d2_sample_flow").set_index("measure")["n"].astype(int).to_dict()
    assert counts["completed_licensed"] == 2164 and counts["all_countries"] == 29
    assert counts["valid_nonzero_risk_ratings"] == 179966
    assert counts["completed_licensed"] * 16 == counts["assigned_events"]
    assert counts["completed_licensed"] * (4 * 6 + 12 * 5) == counts["administered_window_slots"]
    assert counts["valid_nonzero_risk_ratings"] + counts["zero_no_operation_windows"] == counts["administered_window_slots"]
    assert 0 < counts["events_with_nonzero_risk"] <= counts["assigned_events"]
    assert counts["respondents_with_nonzero_risk"] == counts["completed_licensed"]

    width, height = box_mm[2:]
    assert height == 29
    ax = builder.ax(fig, *box_mm)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    gutter = 4.5
    # The analysis stage is wider so that its three charts read at print size.
    columns = (33.0, 33.0, 33.0, width - 3 * gutter - 99.0)
    starts = [sum(columns[:i]) + i * gutter for i in range(4)]
    titles = ("Scenario design", "Questionnaire design", "Data collection", "Data analysis")
    for left, column, title, (fill, edge) in zip(starts, columns, titles, _STAGE_COLOURS):
        ax.add_patch(FancyBboxPatch((left + 0.2, 0.35), column - 0.4, height - 0.7,
                                   boxstyle="round,pad=0,rounding_size=1.75",
                                   facecolor=fill, edgecolor=edge, linewidth=0.6, zorder=-2))
        _text(ax, left + column / 2, _STAGE_HEADING_Y, title, size=7, fontweight="bold")
    for left, column in zip(starts[:-1], columns[:-1]):
        ax.add_patch(FancyArrowPatch((left + column + 0.6, height / 2),
                                    (left + column + gutter - 0.6, height / 2),
                                    arrowstyle="->", mutation_scale=4,
                                    lw=0.7, color=S.SLATE, shrinkA=0, shrinkB=0))
    _scenario_design(ax, starts[0], columns[0])
    _questionnaire_design(ax, starts[1], columns[1])
    _data_collection(ax, starts[2], columns[2], counts)
    _analysis(ax, starts[3], columns[3])
    return [ax]

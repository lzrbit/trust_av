"""Supplementary scenario library and rating/procedure illustrations.

Layout coordinates are millimetres. Road geometry is defined in metres and
uses the same scale in every scenario. Protocol constants follow Job F;
saved sample-flow accounting checks are retained without displaying counts.
Only the original stimulus camera view is raster artwork.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from matplotlib.path import Path as MplPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from .. import style_v10 as S


ITEMS = ("Overall trust", "ACC trust", "LKS trust", "Delegation",
         "Supervision need", "Non-driving activities")
SCREENSHOT = Path(__file__).resolve().parents[1] / "assets" / "driver_view_screenshot.png"
ROAD_SCALE = 1.04  # mm per illustrative metre; shared by both figures
LANE_WIDTH = 3.6
ROAD_LENGTH = 21.0


def _canvas(builder, fig, box):
    ax = builder.ax(fig, *box)
    ax.set(xlim=(0, box[2]), ylim=(0, box[3]))
    ax.axis("off")
    return ax


def _text(ax, x, y, text, size=6.5, **kwargs):
    return ax.text(x, y, text, fontsize=size, va=kwargs.pop("va", "center"),
                   color=kwargs.pop("color", S.INK), **kwargs)


def _arrow(ax, start, end, colour=S.GREY, lw=0.65, head=4.0):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=head,
                            linewidth=lw, color=colour, shrinkA=0, shrinkB=0)
    ax.add_patch(patch)
    return patch


def _car(ax, x, y, colour, scale=ROAD_SCALE, later=False):
    """One solid top-view silhouette, 1.8 m wide and 4.5 m long.

    Short chamfers distinguish the nose without windows, outlines around a
    second body, or ornament. Dashed outlines indicate later positions only.
    """
    vertices = np.array([[-.9, -1.9], [-.65, -2.25], [.65, -2.25],
                         [.9, -1.9], [.9, 1.6], [.58, 2.25],
                         [-.58, 2.25], [-.9, 1.6]])
    patch = Polygon(vertices * scale + (x, y), closed=True,
                    facecolor="none" if later else colour,
                    edgecolor=colour if later else "none",
                    linewidth=.6, linestyle=(0, (1.8, 1.4)) if later else "-",
                    zorder=4)
    ax.add_patch(patch)
    return patch


def _road(ax, cx, y, scenario):
    """Equal 3.6-m motorway lanes and a tapered on-ramp where required.

    The diagram is an illustrative plan view, not a reconstruction of a
    particular factor combination. All travel is upward. The LC drawing
    shows the cut-in example; aborted manoeuvres remain explicit in the table.
    """
    s = ROAD_SCALE
    ramp = scenario in ("SVM", "MB")
    x = cx - (5.4 if ramp else 3.6) * s
    colour = S.SCENARIO[scenario]

    def xy(a, b):
        return x + a * s, y + b * s

    def line(points, **kwargs):
        points = np.array([xy(*p) for p in points])
        ax.plot(points[:, 0], points[:, 1], **kwargs)

    def car(a, b, fill, later=False):
        _car(ax, *xy(a, b), fill, later=later)

    def brake_marks(a, b):
        # Both scenarios use the same offsets from the braking car's rear.
        rear = b - 2.25
        for offset in (.55, 1.35):
            line([(a - 1.2, rear - offset), (a + 1.2, rear - offset)],
                 color=colour, lw=.7)

    def path(points, dashed=False):
        p = MplPath([xy(*p) for p in points],
                    [MplPath.MOVETO] + [MplPath.CURVE4] * 3)
        patch = FancyArrowPatch(path=p, arrowstyle="-|>", mutation_scale=4.2,
                                lw=.7, color=colour,
                                linestyle=(0, (2, 1.5)) if dashed else "-", zorder=3)
        ax.add_patch(patch)

    outline = [(0, 0), (10.8 if ramp else 7.2, 0)]
    if ramp:
        outline += [(10.8, 4), (7.2, 20)]
    outline += [(7.2, ROAD_LENGTH), (0, ROAD_LENGTH)]
    ax.add_patch(Polygon([xy(*p) for p in outline], closed=True,
                         facecolor=S.WASH, edgecolor="none", zorder=0))
    line([(0, 0), (0, ROAD_LENGTH)], color=S.GREY, lw=.6)
    line([(LANE_WIDTH, 0), (LANE_WIDTH, ROAD_LENGTH)], color=S.SLATE,
         lw=.5, dashes=(2.5, 2.5))
    if ramp:
        line([(10.8, 0), (10.8, 4), (7.2, 20), (7.2, ROAD_LENGTH)],
             color=S.GREY, lw=.6)
        line([(7.2, 0), (7.2, 14)], color=S.SLATE,
             lw=.5, dashes=(2.5, 2.5))
    else:
        line([(7.2, 0), (7.2, ROAD_LENGTH)], color=S.GREY, lw=.6)

    if scenario == "LC":
        car(5.4, 3, S.SLATE)
        car(1.8, 9, colour)
        path([(1.8, 11.4), (1.8, 15), (5.4, 14), (5.4, 19.2)])
    elif scenario == "SVM":
        car(9, 3, S.SLATE)
        for a, b in [(1.8, 4), (1.8, 11.2), (1.8, 18.5), (5.4, 8), (5.4, 18.5)]:
            car(a, b, S.GREY)
        path([(9, 5.4), (9, 10), (5.4, 11), (5.4, 15.7)])
    elif scenario == "HB":
        car(5.4, 3, S.SLATE)
        car(5.4, 15, colour)
        brake_marks(5.4, 15)
    else:
        car(5.4, 3, S.SLATE)
        car(9, 5.7, colour)
        path([(9, 8.1), (9, 11), (5.4, 11), (5.4, 13.4)])
        car(5.4, 18.5, colour, later=True)
        brake_marks(5.4, 18.5)


def _flow(builder):
    counts = builder.table("d2_sample_flow").set_index("measure")["n"].astype(int).to_dict()
    assert counts["completed_licensed"] * 16 == counts["assigned_events"]
    assert counts["completed_licensed"] * (4 * 6 + 12 * 5) == counts["administered_window_slots"]
    assert counts["valid_nonzero_risk_ratings"] + counts["zero_no_operation_windows"] == counts["administered_window_slots"]
    assert 0 < counts["events_with_nonzero_risk"] <= counts["assigned_events"]
    assert counts["respondents_with_nonzero_risk"] == counts["completed_licensed"]
    return counts


def _glyph_key(ax, center, y, other_traffic=False):
    """One centred row with equal gaps between glyph–label groups."""
    entries = [("car", "Automated vehicle")]
    if other_traffic:
        entries.append(("traffic", "Other traffic"))
    entries += [("later", "Later position"), ("brake", "Braking")]
    labels = [_text(ax, 0, y, label, size=6.5) for _, label in entries]
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    widths = [t.get_window_extent(renderer).width * 25.4 / ax.figure.dpi
              for t in labels]
    glyph_w, label_gap, item_gap = 2.4, 1.2, 7.0
    group_widths = [glyph_w + label_gap + width for width in widths]
    x = center - (sum(group_widths) + item_gap * (len(entries) - 1)) / 2
    for (kind, _), label, width in zip(entries, labels, group_widths):
        cx = x + glyph_w / 2
        if kind == "brake":
            for yy in (y - .4, y + .4):
                ax.plot([x, x + glyph_w], [yy, yy], color=S.SLATE, lw=.7)
        else:
            glyph = _car(ax, cx, y, S.GREY if kind == "traffic" else S.SLATE,
                         scale=.48, later=kind == "later")
            glyph.set_clip_on(False)
        label.set_x(x + glyph_w + label_gap)
        x += width + item_gap


def _slider(ax, x, y, w, compact=False, centered_anchors=False):
    ax.plot([x, x + w], [y, y], color=S.SLATE, lw=1.5,
            solid_capstyle="round")
    values = (0, 5, 10) if compact else range(11)
    for value in values:
        xx = x + w * value / 10
        ax.plot([xx, xx], [y - .55, y + .55], color=S.SLATE, lw=.5)
        _text(ax, xx, y - 2.2, str(value), ha="center")
    anchors = [(0, "Safe", "left"), (.5, "Risky", "center"),
               (1, "Almost crash", "right")]
    for frac, label, align in anchors:
        _text(ax, x + w * frac, y + 1.5, label,
              ha="center" if centered_anchors else align, va="bottom", linespacing=1.05)


def _library(builder, fig, box):
    ax = _canvas(builder, fig, box)
    w, h = box[2:]
    stub = 37.0
    cw = (w - stub) / 4
    centers = [stub + (i + .5) * cw for i in range(4)]
    # One grid links each header, descriptor, road and column of table cells.
    descriptions = ["Cut-in or abort", "Merge into dense traffic",
                    "Hard braking, then cruising", "Merge ahead, then brake"]
    for cx, name, description in zip(centers, S.SCENARIO, descriptions):
        _text(ax, cx, 78.2, name, size=7.5, fontweight="bold",
              color=S.SCENARIO[name], ha="center")
        _text(ax, cx, 75.1, description, ha="center")
        ax.plot([cx - 6, cx + 6], [72.8, 72.8], color=S.SCENARIO[name],
                lw=.8, solid_capstyle="butt")
        _road(ax, cx, 49.0, name)
    _glyph_key(ax, w / 2, 45.4, other_traffic=True)

    # Row heights are shared by all columns; distance meanings are explicit
    # within their cells rather than conflated into one ambiguous factor.
    rows = [
        ("Distance (m)", ["Neighbouring merge\n5, 15", "Ego merge\n5, 15, 25",
                          "Initial braking\n5, 15, 25", "Merge\n5, 15, 25"], 5.6),
        ("Lateral behaviour", ["Normal 1 or 3 m/s\nFragmented, aborted", "–", "–", "–"], 5.6),
        ("ACC style", ["Cautious, mild, aggressive", "–", "–", "–"], 3.3),
        ("Cruising speed (km/h)", ["–", "80, 100, 120", "80, 100, 120", "80, 100, 120"], 3.3),
        ("Braking (m/s²)", ["–", "−2, −5, −8", "−2, −5, −8", "−2, −5, −8"], 3.3),
        ("Events in library", ["24", "27", "27", "27"], 3.3),
        ("Clips per event", ["6", "5", "5", "5"], 3.3),
        ("Duration (s)", ["36", "30", "30", "30"], 3.3),
    ]
    _text(ax, 0, 41.7, "Design factors", size=7, fontweight="bold", color=S.SLATE)
    top = 39.5
    ax.plot([0, w], [top, top], color=S.RULE, lw=.35)
    for label, cells, rh in rows:
        if label == "Events in library":
            _text(ax, 0, 15.4, "Events", size=7, fontweight="bold", color=S.SLATE)
            top = 13.2
            ax.plot([0, w], [top, top], color=S.RULE, lw=.35)
        yy = top - rh / 2
        _text(ax, 0, yy, label, color=S.SLATE)
        for cx, value in zip(centers, cells):
            _text(ax, cx, yy, value, ha="center", linespacing=1.1)
        top -= rh
        ax.plot([0, w], [top, top], color=S.RULE, lw=.35)
    _text(ax, w / 2, 1.1, "Viewed per participant: 4 per scenario (16 in total)", ha="center")
    return [ax]


def _interface(builder, fig, box):
    ax = _canvas(builder, fig, box)
    if SCREENSHOT.exists():
        with Image.open(SCREENSHOT) as image:
            camera = np.asarray(image.convert("RGB"))[:, 249:1117]
    else:
        # Without the stimulus frame, draw a neutral placeholder of the same size so that
        # the rest of the figure still renders.
        camera = np.full((370, 868, 3), 226, dtype=np.uint8)
    camera_w = 65.0
    camera_h = camera_w * camera.shape[0] / camera.shape[1]
    assert camera.shape[1] / (camera_w / 25.4) >= 300
    camera_x = (box[2] - camera_w) / 2
    camera_top = box[3]
    ax.imshow(camera, extent=(camera_x, camera_x + camera_w, camera_top - camera_h, camera_top),
              aspect="auto", interpolation="none")
    if not SCREENSHOT.exists():
        _text(ax, camera_x + camera_w / 2, camera_top - camera_h / 2, "Stimulus frame not found",
              ha="center")
    _text(ax, box[2] / 2, 16.25, "How risky do you perceive the clip above?", size=7, ha="center")
    _text(ax, box[2] / 2, 13.55, "Rate its most dangerous moment.", ha="center")
    _slider(ax, camera_x, 8.35, camera_w, centered_anchors=True)
    _text(ax, box[2] / 2, 2.5,
          "Ratings of 1–10 were analysed; a recorded 0\n"
          "(slider not moved) was treated as missing.",
          size=6, ha="center", linespacing=1.1)
    return [ax]


def _procedure_vertical(builder, fig, box):
    """Four equal-width stage boxes; preparation has no internal sequence."""
    ax = _canvas(builder, fig, box)
    cx = box[2] / 2
    width, stage_gap = 70.0, 4.0
    heights = [9.0, 13.3, 8.0, 6.0]
    top = (box[3] + sum(heights) + 3 * stage_gap) / 2
    bounds = []
    for height in heights:
        bottom = top - height
        ax.add_patch(FancyBboxPatch((cx - width / 2, bottom), width, height,
                     boxstyle="round,pad=0,rounding_size=0.65",
                     edgecolor=S.SLATE, facecolor="white", linewidth=.6))
        bounds.append((bottom, top))
        top = bottom - stage_gap

    bottom, top = bounds[0]
    _text(ax, cx, bottom + 6.1, "Online recruitment (Prolific)", size=7, ha="center")
    _text(ax, cx, bottom + 2.6, "11 July–19 September 2023", size=6, ha="center")
    bottom, top = bounds[1]
    _text(ax, cx, top - 2.4, "Before the videos", size=7, ha="center")
    for x, y, label in [(cx - 17, top - 5.5, "Consent and eligibility"),
                        (cx + 17, top - 5.5, "Background questions"),
                        (cx - 17, top - 8.2, "Training"),
                        (cx + 17, top - 8.2, "Six attitudes, 0–10")]:
        _text(ax, x, y, label, ha="center")
    _text(ax, cx, top - 11.0, "Order not recorded", size=6, ha="center")
    bottom, top = bounds[2]
    _text(ax, cx, bottom + 5.65, "16 videos", size=7, ha="center")
    _text(ax, cx, bottom + 2.45, "four per scenario, random order", ha="center")
    bottom, top = bounds[3]
    _text(ax, cx, (bottom + top) / 2, "Same six attitudes, 0–10", size=7, ha="center")

    # Centre three identical visible arrows within equal inter-box gaps.
    arrow_length = 3.0
    arrows = [_arrow(ax, (cx, 0), (cx, -arrow_length), colour=S.SLATE, head=3.5)
              for _ in range(3)]
    fig.canvas.draw()
    visible_length = arrows[0].get_path().get_extents().height
    clearance = (stage_gap - visible_length) / 2
    for arrow, (bottom, _) in zip(arrows, bounds):
        start = bottom - clearance
        arrow.set_positions((cx, start), (cx, start - arrow_length))
    return [ax]


def _supplementary_details():
    """Retained source descriptions for the three surviving panels."""
    return {
        "a": ("Scripted motorway event library", "105 IPG CarMaker events: LC 24 (2 neighbouring-vehicle "
              "merging distances, 4 lateral behaviours, 3 ACC styles); SVM/HB/MB 27 each (3 distances, "
              "3 cruising speeds, 3 braking levels). Common schematic road scale: 1.04 mm per metre; "
              "3.6-m lanes and 4.5 by 1.8-m vehicles. Dark slate automated vehicles, scenario-coloured "
              "interacting vehicles and trajectories, light-grey other traffic. All travel upward. "
              "LC shows a cut-in example after lateral approach; aborted manoeuvres are included in the "
              "factor table. SVM shows the automated vehicle merging into dense traffic; HB the lead "
              "vehicle braking hard before cruising; MB another vehicle merging then braking. Short paired "
              "crossbars at identical offsets behind each braking car indicate braking; HB has no forward "
              "motion arrow. The dashed MB vehicle is its later position. Scenario drawings, descriptions "
              "and table cells share one column grid. Bold scenario-coloured abbreviations, descriptors "
              "and short coloured header rules identify the four columns. The table has Design factors "
              "and Events groups, slate row labels and light hairline separators, without row shading. "
              "One centred row of neutral glyphs identifies the automated "
              "vehicle, other traffic, later position and braking. The "
              "table distinguishes events in the library from four viewed per scenario. Distance wording "
              "is unchanged; definitions are in Supplementary Section S1.2. Sample-flow assertions retained."),
        "c": ("Risk-rating interface", "Original stimulus screenshot presentation/assets/driver_view_screenshot.png, "
              "cropped to native central camera columns 249:1117 (868 by 370 px), displayed at 65 mm "
              "wide (339 dpi source resolution). Exact question and the Safe, Risky and Almost crash "
              "anchors reproduced below the screenshot and question with a rounded vector 0–10 slider track "
              "matching the 65-mm screenshot width. Anchor labels are centred on their ticks. "
              "The analysis note wraps within this width. The rating screen is panel a of the new "
              "rating/procedure figure, beside the vertical four-stage flowchart. "
              "No thumb or default response is illustrated. Ratings 1–10 were analysed; a recorded 0 "
              "(slider not moved) was treated as missing."),
        "d": ("Recruitment and paired questionnaires", "Four stages per corrected Feedback F3: online "
              "recruitment on Prolific (11 July–19 September 2023), preparation before videos, 16 videos, "
              "and the same six attitudes. Consent and eligibility, background questions, a brief training module "
              "and pre-task attitudes are an unordered list: their within-stage order was not recorded. Six 0–10 items are "
              "Overall trust, ACC trust, LKS trust, Delegation, Supervision need and Non-driving activities. "
              "Before the task they concern the described system; afterwards the system shown in videos. "
              "Each participant sees 16 randomly selected and ordered events, four per scenario. "
              "Attitude zero remains a valid score. Four equal-width white boxes with slightly rounded "
              "corners and 0.6-pt slate outlines contain the stages. Three equal-length arrows are centred "
              "in equal gaps between boxes; preparation has no internal connector. The displayed notes "
              "are shortened to 'Order not recorded' and 'four per scenario, random order'."),
    }


def render_figS1(builder):
    """Publication Fig. S1: the single, unlettered scenario/factor panel."""
    _flow(builder)
    fig = builder.figure(86, 180)
    axes = _library(builder, fig, (5, 3, 170, 80))
    title, detail = _supplementary_details()["a"]
    builder.panel("FigS1", "a", title, ["tables/d2_sample_flow.csv"], detail)
    builder.finish(fig, [("a", axes)], allow_raster=False, label=False)


def render_figS2(builder):
    """Supplementary Fig. S2: rating interface (a) and procedure (b)."""
    _flow(builder)
    fig = builder.figure(62, 180)
    groups = [
        ("a", _interface(builder, fig, (5, 8, 87, 45.5))),
        ("b", _procedure_vertical(builder, fig, (98, 8, 77, 49))),
    ]
    details = _supplementary_details()
    for letter, old_letter in [("a", "c"), ("b", "d")]:
        title, detail = details[old_letter]
        sources = ["tables/d2_sample_flow.csv"]
        if letter == "a" and SCREENSHOT.exists():
            sources.append(str(SCREENSHOT))
        builder.panel("FigS2", letter, title, sources, detail)
    builder.finish(fig, groups, allow_raster=True, label_position="below")

"""Figure 1: study design, reported sample and stimulus sensitivity.

The display consumes saved estimates only.  The source checks and the
participant-level unit of the HB distributions follow ``FigureBuilder.dataset``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .. import style_v10 as S
from .workflow import draw_workflow


_COUNTRY_SHORT = {
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United States of America": "United States",
}


def _country_panel(builder, fig, flow):
    countries = builder.table("d2_country_coverage")
    n = countries.n_completed_licensed.to_numpy()
    assert len(countries) == int(flow["all_countries"])
    assert int(n.sum()) == int(flow["completed_licensed"])
    y = np.arange(len(countries))
    ax = builder.ax(fig, 29, 13, 62, 86)
    fill_colours = np.where(n >= 30, S.SAMPLE["large"],
                            np.where(n > 1, S.SAMPLE["small"], S.SAMPLE["single"]))
    edge_colours = np.where(n == 1, S.SAMPLE["single_edge"], fill_colours)
    ax.hlines(y, 0, n, color=fill_colours, lw=0.7)
    ax.scatter(n, y, s=10, facecolors=fill_colours,
               edgecolors=edge_colours, linewidths=0.6, zorder=3)
    ax.set_yticks(y, [_COUNTRY_SHORT.get(c, c) for c in countries.country])
    ax.set(ylim=(len(countries) - 0.45, -0.7), xlim=(-15, 655),
           xticks=[0, 200, 400, 600], xlabel="Participants (n)")
    ax.tick_params(axis="y", length=0, pad=3, labelsize=S.FONT_SIZE)
    for yy, count in zip(y, n):
        ax.annotate(f"{count:,}", (count, yy), xytext=(3.5, 0),
                    textcoords="offset points", va="center", fontsize=S.SMALL_SIZE)
    S.despine(ax, left=False)

    handles = [
        Line2D([], [], ls="", marker="o", ms=3, mfc=S.SAMPLE["large"], mec=S.SAMPLE["large"], mew=0.6, label="n ≥ 30"),
        Line2D([], [], ls="", marker="o", ms=3, mfc=S.SAMPLE["small"], mec=S.SAMPLE["small"], mew=0.6, label="2 ≤ n < 30"),
        Line2D([], [], ls="", marker="o", ms=3, mfc=S.SAMPLE["single"], mec=S.SAMPLE["single_edge"], mew=0.6, label="n = 1"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.98, 0.045),
              handletextpad=0.45, labelspacing=0.45, borderaxespad=0)
    builder.panel(1, "b", "Reported countries", ["tables/d2_country_coverage.csv"],
                  "All 29 reported countries retained in their saved order. Lines connect zero to the exact "
                  "participant count, with stems matching marker fills. Filled plum marks indicate n ≥ 30, "
                  "filled light-plum marks indicate 2 ≤ n < 30, and hollow marks with plum outlines "
                  "indicate n = 1; these groups are descriptive only.")

    inset = builder.ax(fig, 56, 36, 33, 29)
    risk = builder.table("d2_risk_score_distribution").query("scenario == 'All'").sort_values("risk_score")
    assert list(risk.risk_score) == list(range(1, 11))
    assert risk.n_valid_ratings.eq(flow["valid_nonzero_risk_ratings"]).all()
    assert int(risk.n_ratings.sum()) == int(flow["valid_nonzero_risk_ratings"])
    assert risk.n_zero_no_operation.eq(flow["zero_no_operation_windows"]).all()
    # One dark neutral colour separates the rating distribution from sample-size groups.
    inset.vlines(risk.risk_score, 0, risk.proportion_valid_ratings * 100,
                 color=S.SLATE, lw=1.0)
    inset.scatter(risk.risk_score, risk.proportion_valid_ratings * 100,
                  color=S.SLATE, s=7, linewidths=0, zorder=3)
    inset.set(xticks=[1, 3, 5, 7, 9], yticks=[0, 20, 40], xlim=(0.5, 10.5),
              ylim=(0, 42), xlabel="Perceived risk", ylabel="Valid ratings (%)")
    inset.tick_params(labelsize=S.SMALL_SIZE, pad=1)
    inset.xaxis.label.set_fontsize(S.FONT_SIZE)
    inset.yaxis.label.set_fontsize(S.FONT_SIZE)
    inset.yaxis.labelpad = 1
    inset.text(0.5, 1.065, f"{int(flow['valid_nonzero_risk_ratings']):,} valid ratings",
               transform=inset.transAxes, ha="center", va="bottom", fontsize=S.SMALL_SIZE)
    builder.panel(1, "b-inset", "Risk-score distribution", ["tables/d2_risk_score_distribution.csv"],
                  f"Inset in panel b: {int(flow['valid_nonzero_risk_ratings'])} repeated valid scores 1–10; "
                  f"{int(flow['zero_no_operation_windows'])} recorded zeros denote no slider movement and are omitted. "
                  "Integer-score stems have no smoothing; all stems and markers use a single dark-slate colour.")
    return [ax, inset]


def _age_panel(builder, fig, flow):
    participants = pd.read_parquet(builder.data / "participants.parquet")
    assert len(participants) == int(flow["completed_licensed"])
    ax = builder.ax(fig, 111, 69, 62, 30)
    h = ax.hexbin(participants.age, participants.driving_exp_years, gridsize=24,
                  mincnt=1, cmap=S.SEQUENTIAL, linewidths=0.15, rasterized=False)
    ax.set(xlabel="Age (years)", ylabel="Driving experience (years)")
    # Explicit in-range ticks prevent invisible off-axis locator labels from
    # being included in the figure exporter's canvas-boundary audit.
    for axis, limits, bins in [(ax.xaxis, ax.get_xlim(), 5), (ax.yaxis, ax.get_ylim(), 4)]:
        ticks = MaxNLocator(nbins=bins, integer=True).tick_values(*limits)
        axis.set_ticks(ticks[(ticks >= limits[0]) & (ticks <= limits[1])])
    # The upper-left triangle contains no data: keep the colour key inside it.
    cax = builder.ax(fig, 117, 93, 21, 1.6)
    cb = S.colorbar(fig, h, cax, label="Participants", orientation="horizontal")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.xaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    cb.ax.xaxis.labelpad = 2
    builder.panel(1, "c", "Age and driving experience", ["data/participants.parquet"],
                  "Original age and driving-experience values, one row per participant.",
                  transform="Hexbin gridsize 24, unchanged from previous display.")
    return [ax, cax]


def _hb_panel(builder, fig):
    boxes = pd.read_csv(builder.input("figure_1h_hb_distance_boxstats.csv"))
    assert len(boxes) == 15 and set(boxes.level) == {5, 15, 25}
    assert boxes.scenario.eq("B3").all() and boxes.factor.eq("design_distance").all()
    colours = S.scenario_ramp("HB", 3)
    ax = builder.ax(fig, 111, 13, 62, 37)
    for level, colour, offset in zip([5, 15, 25], colours, [-0.24, 0, 0.24]):
        q = boxes[boxes.level == level].sort_values("clip")
        assert list(q["clip"]) == [1, 2, 3, 4, 5]
        stats = [{"q1": r.q1, "med": r.median, "q3": r.q3,
                  "whislo": r.whisker_low, "whishi": r.whisker_high,
                  "fliers": json.loads(r.fliers_json)} for r in q.itertuples()]
        ax.bxp(stats, positions=q["clip"].to_numpy() + offset, widths=0.20,
               showfliers=True, showmeans=False, patch_artist=True, manage_ticks=False,
               boxprops={"facecolor": colour, "edgecolor": colour, "linewidth": 0.65, "alpha": 0.7},
               medianprops={"color": S.INK, "linewidth": 0.8},
               whiskerprops={"color": colour, "linewidth": 0.65},
               capprops={"color": colour, "linewidth": 0.65},
               flierprops={"marker": "o", "markersize": 0.75, "markeredgewidth": 0,
                           "markerfacecolor": colour, "alpha": 0.16})
    ax.set(xlim=(0.48, 5.52), ylim=(0.7, 13.25), yticks=[1, 3, 5, 7, 9],
           xlabel="Clip", ylabel="Participant mean risk")
    ax.set_xticks(range(1, 6), [f"{k}\n{(k - 1) * 6}–{k * 6} s" for k in range(1, 6)])
    ax.tick_params(axis="x", labelsize=S.SMALL_SIZE)
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=c, alpha=0.7, label=f"{v} m")
               for v, c in zip([5, 15, 25], colours)]
    ax.legend(handles=handles, title="HB initial braking distance", title_fontsize=S.FONT_SIZE,
              loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3,
              columnspacing=1.2, handlelength=1.2, handletextpad=0.5, borderaxespad=0)
    tests = pd.read_csv(builder.input("figure_1h_hb_distance_paired_tests.csv"))
    assert len(tests) == 15 and tests.family_size.eq(195).all()
    assert set(tests["clip"]) == {1, 2, 3, 4, 5}
    positions = {5: -0.24, 15: 0, 25: 0.24}
    for r in tests.itertuples():
        rank = {(15, 5): 0, (25, 15): 1, (25, 5): 2}[(r.comparison_level, r.reference_level)]
        y = 10.45 + rank * 0.84
        x1 = r.clip + positions[r.reference_level]
        x2 = r.clip + positions[r.comparison_level]
        ax.plot([x1, x1, x2, x2], [y, y + 0.12, y + 0.12, y],
                color=S.INK, lw=0.45, clip_on=False)
        ax.text((x1 + x2) / 2, y + 0.15, r.significance, ha="center", va="bottom",
                fontsize=S.SMALL_SIZE, color=S.INK)
    builder.panel(1, "d", "HB initial braking distance: participant distributions", [
        "saved/figure_1h_hb_distance_boxstats.csv",
        "saved/figure_1h_hb_distance_paired_tests.csv"],
        "Fifteen boxes cross five clips and three initial braking distances (5/15/25 m). "
        "Each point underlying a box is the available-event mean within person, distance and clip. "
        "Brackets show paired participant-mean differences; Holm adjustment spans all 195 pairwise "
        "factor-level/clip tests across all four scenarios. This panel contains 15 of that complete family. "
        "Selection used physical interpretability, coverage and temporal structure, before computing the new p-values.",
        "Median, linear quartiles, most extreme observed values within 1.5 IQR, and all fliers. "
        "These are descriptive spread, not confidence intervals.",
        n=f"varies from {int(boxes.n_participants.min())} to {int(boxes.n_participants.max())}")
    return [ax]


def render(builder):
    fig = builder.figure(139, 180)
    flow = builder.table("d2_sample_flow").set_index("measure")["n"].to_dict()
    a = draw_workflow(builder, fig, (11.5, 106, 162.5, 29))
    builder.panel(1, "a", "General study workflow", ["tables/d2_sample_flow.csv"],
                  "Four equal rounded boxes with light blue, green, amber and lilac tints show scenario design, "
                  "questionnaire design, data collection and data analysis, connected by arrows between the boxes. "
                  "LC, SVM, HB and MB retain their scenario colours in equally scaled road pictograms labelled "
                  "105 events (scripted motorway events simulated in IPG CarMaker with controlled distance, speed "
                  "and braking). A clipboard with coloured rating dots represents the attitude questionnaire. "
                  "A coloured video frame and a green–amber–red scale represent clip-wise risk ratings and the "
                  "Safe, Risky and Almost crash anchors, without a slider thumb or needle. "
                  "Six attitudes are rated before and after the videos on 0–10 scales; perceived risk is rated "
                  "on a 0–10 slider after each 6-s clip. The online Prolific experiment in 2023 includes "
                  "2,164 licensed drivers, 29 reported countries, 16 events per driver and 179,966 valid risk ratings. "
                  "All stage-bottom labels share one typographic baseline, including the lower data-volume row. "
                  "Three equal white rounded tiles labelled Risk dynamics, Trust and Prediction contain miniature "
                  "charts: four scenario-coloured curves across six clip positions with dots, ticks and a faint "
                  "band around one curve; a Pre/Post slope chart with ACC falling, LKS rising and overall trust "
                  "nearly flat in their item colours; and six family-coloured contribution bars, with stimulus "
                  "identity longest. Chart shapes, band width and bar lengths are illustrative, not saved "
                  "estimates or confidence intervals. A 29-mm panel-a box keeps figure height "
                  "at 139 mm while retaining the "
                  "geometry of panels b–d. Saved sample-flow accounting assertions are retained. "
                  "A response of zero denotes no slider movement and is not a valid risk rating.")
    groups = [("a", a), ("b", _country_panel(builder, fig, flow)),
              ("c", _age_panel(builder, fig, flow)), ("d", _hb_panel(builder, fig))]
    builder.finish(fig, groups, allow_raster=False)

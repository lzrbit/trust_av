"""Function-specific trust and perceived risk, from saved study estimates.

All geometry is in millimetres.  Source assertions intentionally mirror the
legacy dataset()/trust() panels; no estimates or uncertainty are refitted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

from .. import style_v10 as S


ITEMS = ["overall", "acc", "lks"]
NAMES = ["Overall trust", "ACC trust", "LKS trust"]
PROTOCOLS = [
    ("participant_5fold", "New participants", "o", "-"),
    ("leave_country_out", "Held-out country", "s", "--"),
]


def _transitions(builder, ax, item):
    """The original fixed-band Sankey geometry, in an item-specific ramp."""
    t = builder.table("d2_item_transitions_fixed_bands")
    t = t[(t.family == "trust") & (t.item == item)]
    bands = ["0–3", "4–6", "7–10"]
    counts = t.pivot(index="pre_bin", columns="post_bin", values="n").reindex(
        index=bands, columns=bands
    ).to_numpy()
    assert counts.shape == (3, 3) and np.isfinite(counts).all()
    assert counts.sum() == 2164 and t.n_pairs.eq(2164).all()
    total = counts.sum()
    scale, gap = .78 / total, .048
    colours = S.ramp(S.ITEM[item], 3)

    def starts(s):
        return np.r_[.025, .025 + np.cumsum(s[:-1]) * scale + np.arange(1, 3) * gap]

    left, right = starts(counts.sum(1)), starts(counts.sum(0))
    lc, rc = left.copy(), right.copy()
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    for a in range(3):
        for b in range(3):
            h = counts[a, b] * scale
            vertices = [(.18, lc[a]), (.42, lc[a]), (.58, rc[b]), (.82, rc[b]),
                        (.82, rc[b] + h), (.58, rc[b] + h), (.42, lc[a] + h),
                        (.18, lc[a] + h), (.18, lc[a])]
            ax.add_patch(PathPatch(Path(vertices, codes), facecolor=colours[a],
                                   edgecolor="none", alpha=.32))
            lc[a] += h
            rc[b] += h
    for j in range(3):
        for x, y, n, align, tx in [
            (.14, left[j], counts[j].sum(), "right", .115),
            (.82, right[j], counts[:, j].sum(), "left", .885),
        ]:
            ax.add_patch(Rectangle((x, y), .04, n * scale,
                                   facecolor=colours[j], edgecolor="none"))
            ax.text(tx, y + n * scale / 2, f"{bands[j]}\n{n / total:.0%}",
                    ha=align, va="center", fontsize=S.FONT_SIZE, linespacing=1.1)
    ax.text(.16, .99, "Pre-task", ha="center", fontsize=S.FONT_SIZE)
    ax.text(.84, .99, "Post-task", ha="center", fontsize=S.FONT_SIZE)
    ax.text(.5, -.13, f"{item.upper()} trust", ha="center", fontsize=S.LABEL_SIZE)
    ax.set(xlim=(-.12, 1.12), ylim=(-.015, 1.065))
    ax.axis("off")


def _frequencies(builder, changes):
    """Verify saved counts against participant deltas, without changing inputs."""
    p = pd.read_parquet(builder.data / "participants.parquet")
    frequency = []
    for item in ITEMS:
        delta = p["trust_post_" + item] - p["trust_pre_" + item]
        assert len(delta) == 2164 and delta.notna().all()
        assert delta.eq(np.round(delta)).all() and delta.between(-10, 10).all()
        counts = delta.value_counts().reindex(range(-10, 11), fill_value=0)
        assert int(counts.sum()) == 2164
        for score, n in counts.items():
            frequency.append({"item": item, "post_minus_pre": int(score), "n": int(n),
                              "n_participants": 2164, "proportion": n / 2164})
        assert np.isclose(delta.mean(), changes.loc[item, "delta"], atol=1e-12)
    frequency = pd.DataFrame(frequency)
    saved = pd.read_csv(builder.input("trust_delta_frequencies.csv"))
    key = ["item", "post_minus_pre"]
    actual = frequency.set_index(key).sort_index()
    saved = saved.set_index(key).sort_index()
    assert actual.index.equals(saved.index)
    assert np.array_equal(actual[["n", "n_participants"]], saved[["n", "n_participants"]])
    assert np.allclose(actual.proportion, saved.proportion, rtol=0, atol=1e-12)
    return frequency


def _protocol_key(ax, y=1.16):
    handles = [Line2D([], [], color=S.SLATE, marker=m, ls="none",
                      ms=3, label=label) for _, label, m, _ in PROTOCOLS]
    return ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-.03, y),
                     borderaxespad=0, borderpad=0, fontsize=S.FONT_SIZE, handlelength=1.2,
                     labelspacing=.35)


def render(builder):
    fig = builder.figure(160, 180)
    groups = []

    # a: the six original attitude items; zero remains a valid rating.
    ph = pd.read_csv(builder.input("prepost_dispersion.csv"))
    order = ITEMS + ["delegate", "monitor_raw", "distract"]
    ph = ph.set_index("item").reindex(order)
    assert len(ph) == 6 and ph.n.eq(2164).all() and ph.zero_is_valid.all()
    assert ph.bootstrap_draws.eq(2000).all() and ph.seed.eq(20261012).all()
    labels = NAMES + ["Delegation", "Supervision need", "Non-driving activities"]
    ax = builder.ax(fig, 28.5, 118, 51.5, 32)
    for i, (item, r) in enumerate(ph.iterrows()):
        colour = S.ITEM.get(item, S.SLATE)
        light = S.ramp(colour, 2)[0]
        ax.plot([r.pre_mean, r.post_mean], [i - .16, i + .16], color=S.RULE, lw=.8)
        for metric, col, offset in [("pre", light, -.16), ("post", colour, .16)]:
            mean, sd = r[metric + "_mean"], r[metric + "_sd"]
            lo, hi = r[metric + "_ci_low"], r[metric + "_ci_high"]
            ax.hlines(i + offset, mean - sd, mean + sd, color=colour, lw=.65,
                      alpha=.25 if metric == "pre" else .42)
            ax.errorbar(mean, i + offset, xerr=[[mean - lo], [hi - mean]],
                        fmt="o", color=col, mfc="white" if metric == "pre" else colour,
                        mec=col, mew=.7, ms=2.8, elinewidth=.8, capsize=1)
    ax.set(yticks=range(6), yticklabels=labels, xlim=(0, 10.5), ylim=(5.6, -.6),
           xticks=[0, 5, 10], xlabel="Score (0–10)")
    ax.tick_params(axis="y", length=0)
    S.despine(ax, left=False)
    ax.legend(handles=[
        Line2D([], [], marker="o", mfc="white", mec=S.GREY, color=S.GREY,
               lw=.8, ms=3, label="Pre-task"),
        Line2D([], [], marker="o", mfc=S.SLATE, mec=S.SLATE, color=S.SLATE,
               lw=.8, ms=3, label="Post-task"),
    ], loc="lower left", bbox_to_anchor=(-.02, 1.05), ncol=2, borderaxespad=0)
    groups.append(("a", [ax]))
    builder.panel(3, "a", "Trust and acceptance", ["saved/prepost_dispersion.csv"],
                  "Six separate original items; zero valid; supervision retained in raw direction. "
                  "Harmonized saved analysis SEED=20261012; no re-estimation by figure builder.",
                  ci="Thin pale horizontal bars = mean ±1 SD across participants (ddof=1); "
                  "thicker pointwise 95% participant-bootstrap mean intervals reuse 2000 draws. "
                  "SD intervals can exceed the 0–10 item range and are not quantiles.")

    # b–c: paired descriptive display bands, with fixed item-colour ramps.
    for letter, item, x in [("b", "acc", 91), ("c", "lks", 138)]:
        ax = builder.ax(fig, x, 118, 39, 35)
        _transitions(builder, ax, item)
        groups.append((letter, [ax]))
        builder.panel(3, letter, f"{item.upper()} score transitions",
                      ["tables/d2_item_transitions_fixed_bands.csv"],
                      "2164 paired participants; display bands 0-3, 4-6, 7-10 are arbitrary "
                      "descriptive bins, not validated categories. Labels are marginal band percentages.")

    # d: exact integer distributions and their separately aligned mean CIs.
    changes = builder.table("a2_trust_changes").set_index("item").reindex(ITEMS)
    frequency = _frequencies(builder, changes)
    ax = builder.ax(fig, 20, 68, 51, 33)
    for i, item in enumerate(ITEMS):
        colour = S.ITEM[item]
        vals = frequency[frequency.item == item].proportion.to_numpy()
        base = 2 - i
        ax.stairs(base + vals * 1.8, np.arange(-10.5, 11.5), baseline=base,
                  fill=True, color=colour, alpha=.24, lw=.7)
        ax.stairs(base + vals * 1.8, np.arange(-10.5, 11.5), baseline=None,
                  color=colour, lw=.8)
    S.zero_line(ax)
    ax.set(yticks=[2, 1, 0], yticklabels=NAMES, xlim=(-10.5, 10.5),
           xticks=[-10, -5, 0, 5, 10], ylim=(-.1, 2.85), xlabel="Post − pre score (points)")
    ax.tick_params(axis="y", length=0)
    S.despine(ax, left=False)
    ax.plot([-9, -9], [.12, .48], color=S.SLATE, lw=.7)
    ax.text(-8.3, .30, "20%", fontsize=S.SMALL_SIZE, va="center", color=S.SLATE)
    meanax = builder.ax(fig, 79, 68, 18, 33)
    for i, item in enumerate(ITEMS):
        r = changes.loc[item]
        meanax.errorbar(r.delta, 2 - i,
                        xerr=[[r.delta - r.ci_low], [r.ci_high - r.delta]],
                        fmt="o", color=S.ITEM[item], ms=3, elinewidth=.8, capsize=1.5)
    S.zero_line(meanax)
    meanax.set(xlim=(-.55, .55), ylim=ax.get_ylim(), yticks=[], xticks=[-.5, 0, .5],
               xlabel="Mean change\n(points)")
    meanax.text(.5, 1.02, "95% CI", transform=meanax.transAxes,
                ha="center", va="bottom", fontsize=S.FONT_SIZE)
    S.despine(meanax, left=False)
    groups.append(("d", [ax, meanax]))
    builder.panel(3, "d", "Trust-rating changes",
                  ["data/participants.parquet", "tables/a2_trust_changes.csv",
                   "saved/trust_delta_frequencies.csv"],
                  "Three integer post-minus-pre distributions, each n=2164. Original 0-10 item "
                  "zeros remain valid. Separate aligned mean-change interval inset. Saved aggregate "
                  "frequencies checked against participant deltas without modifying the input file.",
                  ci="Inset reuses saved pointwise 95% participant bootstrap intervals, 2000 draws. "
                  "No new uncertainty estimates.",
                  transform="Exact integer frequency counts; step ridgelines use a shared "
                  "frequency-height factor of 1.8, with a 20% scale bar; no KDE or other smoothing.")

    # e: four mutually adjusted risk summaries, estimates per predictor SD.
    associations = builder.table("a2_trust_risk_associations")
    features = ["mean_risk", "excursion", "late_change", "positive_fraction"]
    matrix = associations.pivot(index="feature", columns="item", values="estimate").reindex(
        index=features, columns=ITEMS).to_numpy()
    assert matrix.shape == (4, 3) and np.isfinite(matrix).all()
    ax = builder.ax(fig, 125, 68, 41, 33)
    mesh = ax.pcolormesh(np.arange(4) - .5, np.arange(5) - .5, matrix,
                         cmap=S.DIVERGING, norm=TwoSlopeNorm(vmin=-.4, vcenter=0, vmax=.4),
                         rasterized=False, linewidth=0)
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{matrix[i, j]:+.3f}".replace("-", "−"),
                    ha="center", va="center", fontsize=S.FONT_SIZE,
                    color="white" if abs(matrix[i, j]) > .25 else S.INK)
    ax.set(ylim=(3.5, -.5), xticks=range(3),
           xticklabels=["Overall\ntrust", "ACC\ntrust", "LKS\ntrust"],
           yticks=range(4), yticklabels=["Mean risk", "Excursion", "Late change", "Response fraction"])
    ax.tick_params(length=0)
    S.despine(ax, left=False, bottom=False)
    cax = builder.ax(fig, 171, 68, 2, 33)
    cb = S.colorbar(fig, mesh, cax, label="β per SD", ticks=[-.4, 0, .4])
    cb.formatter = FuncFormatter(lambda value, _: f"{value:g}".replace("-", "−"))
    cb.update_ticks()
    cb.ax.set_title("", loc="left")
    cb.ax.set_title("β per SD", loc="right", fontsize=S.FONT_SIZE, pad=3)
    groups.append(("e", [ax, cax]))
    builder.panel(3, "e", "Adjusted post-trust associations",
                  ["tables/a2_trust_risk_associations.csv"],
                  "Twelve saved point estimates per predictor SD, printed to three decimals. "
                  "Outcome-specific pre-trust, age, experience, gender, country and four risk "
                  "summaries adjusted. No significance stars.",
                  ci="Pointwise HC1 robust 95% intervals are retained in the source and SI Table S6; "
                  "heatmap encodes point estimates only.", n=2158)

    # f: a direct within-person contrast, drawn in neutral ink.
    s = pd.read_csv(builder.input("within_person_trust_contrast_risk3.csv"))
    s = s.set_index("term").reindex(["mean_risk_z", "excursion_z", "late_change_z"])
    assert len(s) == 3 and s.n.eq(2158).all()
    ax = builder.ax(fig, 23, 13, 35, 31)
    ax.errorbar(s.estimate, range(3), xerr=[s.estimate - s.ci_low, s.ci_high - s.estimate],
                fmt="o", ms=3, color=S.INK, elinewidth=.8, capsize=1.5)
    S.zero_line(ax)
    ax.set(yticks=range(3), yticklabels=["Mean risk", "Excursion", "Late change"],
           ylim=(2.5, -.5), xlabel="LKS − ACC change\n(points per risk SD)",
           xlim=(-.55, .2), xticks=[-.5, -.25, 0])
    ax.legend(handles=[Line2D([], [], marker="o", color=S.INK, lw=.8, ms=3,
                              label="95% HC1 interval")],
              loc="lower left", bbox_to_anchor=(-.03, 1.29), borderaxespad=0,
              borderpad=0, fontsize=S.FONT_SIZE, handlelength=1.5)
    groups.append(("f", [ax]))
    builder.panel(3, "f", "Risk associations with within-person LKS-minus-ACC trust change",
                  ["saved/within_person_trust_contrast_risk3.csv"],
                  "Post-review exploratory single direct outcome D = (post LKS − pre LKS) − "
                  "(post ACC − pre ACC). Three coefficients per predictor SD, jointly adjusted for "
                  "risk summaries, response fraction, all six original pre-task attitudes, "
                  "demographics and country. No outcome coefficient is inferred from separate "
                  "significance tests.",
                  ci="Saved HC1 robust pointwise 95% intervals; BH q across the fixed "
                  "three-risk-coefficient family of this post-review exploratory model retained "
                  "in the source table.", n=2158)

    # g: colour identifies the item; protocol is position, shape and line style.
    inc = builder.table("a2_trust_cv_increment")
    ax = builder.ax(fig, 80, 13, 38, 31)
    for k, (protocol, _, marker, ls) in enumerate(PROTOCOLS):
        s = inc[(inc.protocol == protocol)
                & (inc.reference_feature_set == "pre_task_plus_response")
                & (inc.feature_set == "pre_task_plus_both")].set_index("item").reindex(ITEMS)
        y = np.arange(3) + (k - .5) * .30
        for j, item in enumerate(ITEMS):
            r, col = s.loc[item], S.ITEM[item]
            ax.plot([r.r2_reference, r.r2_expanded], [y[j], y[j]], color=col, lw=.8, ls=ls)
            ax.plot(r.r2_reference, y[j], marker=marker, ms=3, mfc="white", mec=col,
                    mew=.7, ls="none", zorder=3)
            ax.plot(r.r2_expanded, y[j], marker=marker, ms=3, mfc=col, mec=col,
                    mew=.7, ls="none", zorder=3)
            ax.text(1.04, y[j], f"{r.delta_r2:+.3f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                    va="center", fontsize=S.SMALL_SIZE, color=col)
    ax.set(ylim=(2.6, -.6), xlim=(.255, .374), xticks=[.26, .31, .36],
           yticks=range(3), yticklabels=NAMES, xlabel="Out-of-fold R²")
    ax.text(1.04, 1.03, "ΔR²", transform=ax.transAxes, fontsize=S.FONT_SIZE)
    protocol_key = _protocol_key(ax)
    ax.add_artist(protocol_key)
    ax.legend(handles=[
        Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=S.SLATE,
               mew=.7, label="Reference"),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=S.SLATE, mec=S.SLATE,
               label="Expanded"),
    ], loc="lower left", bbox_to_anchor=(-.03, 1.02), borderaxespad=0, ncol=2,
        borderpad=0, fontsize=S.FONT_SIZE, columnspacing=.7, handlelength=.8)
    groups.append(("g", [ax, protocol_key]))
    builder.panel(3, "g", "Added risk summaries", ["tables/a2_trust_cv_increment.csv"],
                  "Six paired R² comparisons: pre-task attributes plus response fraction versus "
                  "the same baseline plus all three risk summaries. Open marker = reference; "
                  "filled = expanded. Colour denotes trust item; circle/solid/upper = new "
                  "participants, square/dashed/lower = held-out country. Connecting lines link "
                  "fixed estimates and are not confidence intervals. Paired differences printed "
                  "to three decimals.",
                  ci="Paired-participant pointwise 95% ΔR² intervals, 2000 fixed-OOF draws, remain "
                  "in source and SI Table S5; no interval is assigned to the connecting line.")

    # h: the same protocols; both saved interval types, without reconstruction.
    mult = builder.table("a2_shape_increment_multiplicity_sensitivity")
    ax = builder.ax(fig, 145, 13, 32, 31)
    for k, (protocol, _, marker, ls) in enumerate(PROTOCOLS):
        s = inc[(inc.protocol == protocol)
                & (inc.reference_feature_set == "pre_task_plus_mean_risk_response")
                & (inc.feature_set == "pre_task_plus_both")].set_index("item").reindex(ITEMS)
        wide = mult[mult.protocol == protocol].set_index("item").reindex(ITEMS)
        assert np.allclose(s.delta_r2, wide.delta_r2, atol=1e-12)
        y = np.arange(3) + (k - .5) * .30
        for j, item in enumerate(ITEMS):
            r, w, col = s.loc[item], wide.loc[item], S.ITEM[item]
            ax.errorbar(r.delta_r2, y[j],
                        xerr=[[r.delta_r2 - w.ci_low_bonferroni_6],
                              [w.ci_high_bonferroni_6 - r.delta_r2]],
                        fmt="none", color=col, elinewidth=.65, capsize=1, capthick=.65)
            ax.plot([r.delta_ci_low, r.delta_ci_high], [y[j], y[j]],
                    color=col, lw=2.2, solid_capstyle="butt")
            ax.plot(r.delta_r2, y[j], marker=marker, ms=3, mfc="white", mec=col,
                    mew=.7, ls="none", zorder=3)
    S.zero_line(ax)
    ax.set(ylim=(2.6, -.6), yticks=range(3), yticklabels=NAMES,
           xlim=(-.006, .0145), xticks=[0, .01], xlabel="Added out-of-fold R²")
    protocol_key = _protocol_key(ax)
    ax.add_artist(protocol_key)
    ax.legend(handles=[
        Line2D([], [], color=S.SLATE, lw=2.2, solid_capstyle="butt", label="95%"),
        Line2D([], [], color=S.SLATE, lw=.65, label="Six-comparison"),
    ], loc="lower left", bbox_to_anchor=(-.4, 1.02), borderaxespad=0,
        borderpad=0, ncol=2, fontsize=S.FONT_SIZE, columnspacing=.8, handlelength=.9)
    groups.append(("h", [ax, protocol_key]))
    builder.panel(3, "h", "Shape above mean",
                  ["tables/a2_trust_cv_increment.csv", "tables/a2_shape_increment_multiplicity_sensitivity.csv"],
                  "All six outcome/protocol contrasts shown; pre-task-plus-mean-risk-and-response "
                  "baseline versus plus both dynamics. Training-only peak selection. Colour "
                  "denotes trust item; upper circle = new participants, lower square = held-out country.",
                  ci="Thick: pointwise 95% paired participant intervals, 2000 fixed-OOF draws. "
                  "Thin: saved exploratory Bonferroni-six percentile sensitivity, 6000 draws. "
                  "LOCO LKS sensitivity interval [-0.0001480743,0.0127383183] includes zero.",
                  transform="Nested intervals are two saved uncertainty summaries; no resampling "
                  "or interval reconstruction.")

    for letter, _ in groups:
        builder.heading(fig, letter, next(p["description"] for p in builder.panels
                                         if p["figure"] == builder.current["id"] and p["panel"] == letter))
    builder.finish(fig, groups)

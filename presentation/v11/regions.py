"""Regional figures: perceived risk across European regions (main Fig. 2) and trust changes
and risk-trust associations across regions (main Fig. 4).

Both figures are drawn from the saved outputs of the ``regional`` analysis stage, the country
reference and the country level table. The map in Fig. 2a uses Natural Earth 1:50m country
boundaries (public domain; ``data/geo``) in a Lambert azimuthal equal-area projection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .. import style_v10 as S

REPO = Path(__file__).resolve().parents[2]
GEO = REPO / "data" / "geo" / "ne_50m_admin_0_countries.geojson"
A = CORE = FIG = None  # set from the builder by _paths


def _paths(builder):
    global A, CORE, FIG
    CORE = builder.root / "outputs"
    A = CORE / "regional" / "tables"
    FIG = builder.figdir


REG = {"Southern Europe": "#D55E00", "Eastern Europe": "#0072B2", "Western Europe": "#009E73", "Northern Europe": "#CC79A7"}
SHORT = {"Southern Europe": "Southern", "Eastern Europe": "Eastern", "Western Europe": "Western", "Northern Europe": "Northern"}
UK = "United Kingdom of Great Britain and Northern Ireland"
TILES = {"Iceland": ("IS", 0, 0), "Norway": ("NO", 4, 0), "Sweden": ("SE", 5, 0), "Finland": ("FI", 6, 0), "Denmark": ("DK", 4, 1), "Estonia": ("EE", 6, 1),
         UK: ("GB", 1, 2), "Netherlands": ("NL", 3, 2), "Germany": ("DE", 4, 2), "Poland": ("PL", 5, 2), "Latvia": ("LV", 6, 2),
         "Belgium": ("BE", 3, 3), "Czech Republic": ("CZ", 4, 3), "Ukraine": ("UA", 6, 3), "France": ("FR", 2, 4), "Switzerland": ("CH", 3, 4),
         "Austria": ("AT", 4, 4), "Hungary": ("HU", 5, 4), "Portugal": ("PT", 0, 5), "Spain": ("ES", 1, 5), "Italy": ("IT", 3, 5), "Slovenia": ("SI", 4, 5), "Greece": ("GR", 5, 6)}
ITEMS = [("acc", "ACC"), ("lks", "LKS"), ("overall", "Overall")]

def axes_mm(fig, x, y, w, h):
    W, H = fig.get_figwidth() * 25.4, fig.get_figheight() * 25.4
    return fig.add_axes([x / W, y / H, w / W, h / H])

def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    plt.close(fig)

def render_regions(builder):
    _paths(builder)
    plt.rcParams.update(S.rc())
    counts = pd.read_csv(A / "r1_region_country_counts.csv"); prof = pd.read_csv(A / "r2_region_profiles.csv")
    sim = pd.read_csv(A / "r2_region_shape_similarity.csv").set_index("region"); lev = pd.read_csv(A / "r2_region_level_difference.csv").set_index("region")
    cref = pd.read_csv(CORE / "country_reference/tables/country_shape_random_group_reference.csv").set_index("country")
    clev = pd.read_csv(CORE / "core/tables/a2_country_stimulus_standardized.csv").set_index("country")
    summ = json.loads((A / "summary.json").read_text()); c2r = dict(zip(counts.country, counts.region)); n_c = dict(zip(counts.country, counts.n))
    fig = plt.figure(figsize=(180 * S.MM, 122 * S.MM))
    # a, map of Europe (Natural Earth 1:50m, Lambert azimuthal equal-area centred on 10 E, 52 N)
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    geo = json.loads(GEO.read_text())
    lon0, lat0 = np.radians(10.0), np.radians(52.0)
    def proj(lon, lat):
        lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
        k = np.sqrt(2 / (1 + np.sin(lat0) * np.sin(lat) + np.cos(lat0) * np.cos(lat) * np.cos(lon - lon0)))
        return k * np.cos(lat) * np.sin(lon - lon0), k * (np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon - lon0))
    NE = {"Czech Republic": "Czechia", UK: "United Kingdom"}; name2c = {NE.get(c, c): c for c in TILES}
    ax = axes_mm(fig, 2, 60, 58, 60); ax.axis("off"); ax.set_aspect("equal")
    x0, y0 = proj(-33, 36); x1, y1 = proj(40, 36); _, ytop = proj(10, 71.5); _, ybot = proj(10, 34.5)
    ax.set_xlim(x0, x1 * 0.70); ax.set_ylim(ybot, ytop)
    for ft in geo["features"]:
        pr = ft["properties"]; g = ft["geometry"]; polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        if pr["LABEL_X"] < -40 or pr["LABEL_X"] > 70 or pr["LABEL_Y"] < 20: continue
        c = name2c.get(pr["NAME"]); verts = []; codes = []
        for poly in polys:
            for ring in poly:
                a = np.asarray(ring, float)
                if a[:, 0].min() > 60 or a[:, 0].max() < -30 or a[:, 1].max() < 28 or a[:, 1].min() > 74: continue
                x, y = proj(a[:, 0], a[:, 1]); verts += list(zip(x, y)); codes += [MPath.MOVETO] + [MPath.LINETO] * (len(a) - 2) + [MPath.CLOSEPOLY]
        if not verts: continue
        if c is None: fc = S.WASH
        else: fc = REG[c2r[c]] if n_c[c] >= 30 else S.ramp(REG[c2r[c]], 3)[0]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=fc, ec="white", lw=.35, clip_on=True, zorder=2 if c else 1))
    OFF = {"Portugal": (-4.6, 0.2), "Netherlands": (-3.6, 2.9), "Greece": (-4.0, -1.2), "Italy": (-3.6, -2.4), "Hungary": (1.2, -2.6), "France": (0, 0.3)}
    OUTSIDE = {"Portugal", "Netherlands", "Greece", "Italy", "Hungary"}
    lab = {NE.get(c, c): c for c in TILES}
    for ft in geo["features"]:
        c = lab.get(ft["properties"]["NAME"])
        if c is None or n_c[c] < 30: continue
        dx, dy = OFF.get(c, (0, 0)); x, y = proj(ft["properties"]["LABEL_X"] + dx, ft["properties"]["LABEL_Y"] + dy)
        dark = n_c[c] >= 30 and c not in OUTSIDE
        ax.text(x, y, f"{TILES[c][0]} {n_c[c]:,}", ha="center", va="center", fontsize=S.SMALL_SIZE - 0.8, color="white" if dark else S.INK, fontweight="bold", zorder=5)
    lx, ly = ax.get_xlim()[0] + 0.01, ax.get_ylim()[0] + 0.62 * (ax.get_ylim()[1] - ax.get_ylim()[0]); dyl = 0.052 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    for i2, (r, col) in enumerate(REG.items()):
        ax.plot([lx + 0.012], [ly - i2 * dyl], "s", color=col, ms=3.4, zorder=6); ax.text(lx + 0.035, ly - i2 * dyl, f"{SHORT[r]} ({summ['region_n'][r]:,})", va="center", fontsize=S.SMALL_SIZE, zorder=6)
    ax.text(lx, ax.get_ylim()[0] + 0.012, f"Outside Europe: {summ['outside_europe_countries']} countries, n = {summ['outside_europe_n']}", fontsize=S.SMALL_SIZE, color=S.SLATE, va="bottom", zorder=6)
    groups = [("a", [ax])]
    # b-e, regional profiles per scenario
    x0 = 72; pw = 23.5; gap = 4.2
    for i, sc in enumerate(["LC", "SVM", "HB", "MB"]):
        a2 = axes_mm(fig, x0 + i * (pw + gap), 70, pw, 42)
        for r, col in REG.items():
            d = prof[(prof.region == r) & (prof.scenario == sc)].sort_values("clip")
            a2.fill_between(d["clip"], d.ci_low, d.ci_high, color=col, alpha=.16, lw=0); a2.plot(d["clip"], d["mean"], color=col, marker="o", ms=2.2, lw=.9, label=SHORT[r])
        a2.set_title(sc, color=S.SCENARIO[sc], fontweight="bold", pad=2); a2.set_xticks(sorted(prof[prof.scenario == sc]["clip"].unique())); a2.set_ylim(1.4, 5.6); a2.set_xlabel("Clip")
        if i == 0: a2.set_ylabel("Mean perceived risk (points)")
        else: a2.set_yticklabels([])
        if i == 1: a2.legend(loc="upper left", fontsize=S.SMALL_SIZE, handlelength=1.0, borderaxespad=0.1)
        groups.append(("bcde"[i], [a2]))
    # f, similarity of temporal shape
    nine = [c for c in cref.index if cref.loc[c, "n_participants"] >= 30]
    rows = [(SHORT[r], sim.loc[r, "shape_r"], sim.loc[r, "ref_p2_5"], sim.loc[r, "ref_median"], REG[r], True) for r in REG] + \
           [(c, cref.loc[c, "shape_r"], cref.loc[c, "reference_q025"], cref.loc[c, "reference_median"], REG[c2r[c]], False) for c in nine]
    ax = axes_mm(fig, 22, 10, 40, 42); y = np.arange(len(rows))
    for k, (lab, r, q, med, col, isreg) in enumerate(rows):
        ax.plot([q, 1.0], [k, k], color=S.GREY_LIGHT, lw=3.2, solid_capstyle="butt", zorder=1)
        ax.plot([med], [k], marker="|", color=S.SLATE, ms=4, zorder=2)
        ax.plot([r], [k], marker="D" if isreg else "o", color=col, ms=3.6 if isreg else 3.0, zorder=3)
    ax.axhline(3.5, color=S.RULE, lw=.6); ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0.972, 1.001); ax.set_xticks([0.98, 0.99, 1.0])
    ax.set_xlabel("Correlation with the profile\nof all other participants")
    groups.append(("f", [ax]))
    # g, level differences
    rows = [(SHORT[r], lev.loc[r, "level_difference"], lev.loc[r, "ci_low"], lev.loc[r, "ci_high"], REG[r], True) for r in REG] + \
           [(c, clev.loc[c, "stimulus_adjusted_difference"], clev.loc[c, "ci_low"], clev.loc[c, "ci_high"], REG[c2r[c]], False) for c in nine]
    ax = axes_mm(fig, 82, 10, 40, 42)
    S.zero_line(ax)
    for k, (lab, m, lo, hi, col, isreg) in enumerate(rows):
        ax.plot([lo, hi], [k, k], color=col, lw=1.0); ax.plot([m], [k], marker="D" if isreg else "o", color=col, ms=3.6 if isreg else 3.0)
    ax.axhline(3.5, color=S.RULE, lw=.6); ax.set_yticks(np.arange(len(rows)), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("Difference from others' ratings of\nthe same event and clip (points)")
    groups.append(("g", [ax]))
    # h, variance shares
    r5 = summ["r5"]; ax = axes_mm(fig, 141, 10, 34, 42)
    labs = ["Event and clip", "Participant", "Country", "Region", "Unexplained"]; vals = [r5["stimulus_share"], r5["participant_share"], r5["country_share_of_total"], r5["region_share_of_total"], r5["residual_share"]]
    cols = [S.FAMILY.get("Stimulus identity", S.SLATE) if isinstance(S.FAMILY, dict) else S.SLATE, S.SAMPLE["large"], S.GREY, S.GREY, S.GREY_LIGHT]
    ax.barh(np.arange(5), [100 * v for v in vals], color=cols, height=.62)
    for k, v in enumerate(vals): ax.text(100 * v + 1, k, f"{100 * v:.1f}%", va="center", fontsize=S.SMALL_SIZE)
    ax.set_yticks(np.arange(5), labs); ax.invert_yaxis(); ax.set_xlim(0, 52); ax.set_xlabel("Share of variance in\nclip ratings (%)")
    groups.append(("h", [ax]))
    S.label_panels(fig, groups); save(fig, "figure_2_regions")

def forest(ax, d, groups, colours, labels):
    S.zero_line(ax)
    for gi, g in enumerate(groups):
        for k, (item, lab) in enumerate(ITEMS):
            r = d[(d.group == g) & (d.item == item)].iloc[0]; y = gi + (k - 1) * .24
            ax.plot([r.ci_low, r.ci_high], [y, y], color=S.ITEM[item], lw=1.0); ax.plot([r["mean"]], [y], "o", color=S.ITEM[item], ms=3.0, label=lab if gi == 0 else None)
    ax.set_yticks(np.arange(len(groups)), labels); ax.invert_yaxis()
    for t, c in zip(ax.get_yticklabels(), colours): t.set_color(c)

def render_regional_trust(builder):
    _paths(builder)
    plt.rcParams.update(S.rc())
    t = pd.read_csv(A / "r3_trust_by_region_country.csv"); sl = pd.read_csv(A / "r4_risk_trust_slopes_by_region.csv")
    counts = pd.read_csv(A / "r1_region_country_counts.csv"); c2r = dict(zip(counts.country, counts.region)); summ = json.loads((A / "summary.json").read_text())
    fig = plt.figure(figsize=(180 * S.MM, 66 * S.MM)); regs = list(REG)
    ax = axes_mm(fig, 30, 11, 36, 50); forest(ax, t[t.level == "region"], regs, [REG[r] for r in regs], [f"{SHORT[r]}\n(n = {summ['region_n'][r]:,})" for r in regs])
    ax.set_xlabel("Change in trust after the task\n(post minus pre, points)"); ax.legend(loc="upper right", fontsize=S.SMALL_SIZE, borderaxespad=0.1)
    g = [("a", [ax])]
    nine = summ["large_countries"]; ax = axes_mm(fig, 89, 11, 36, 50); d = t[t.level == "country"]
    forest(ax, d, nine, [REG[c2r[c]] for c in nine], [f"{c} ({int(d[(d.group == c) & (d.item == 'acc')].n.iloc[0])})" for c in nine])
    ax.set_xlabel("Change in trust after the task\n(post minus pre, points)"); g.append(("b", [ax]))
    ax = axes_mm(fig, 141, 11, 34, 50); S.zero_line(ax)
    for gi, r in enumerate(regs):
        for k, (item, lab) in enumerate(ITEMS):
            q = sl[(sl.region == r) & (sl.item == item)].iloc[0]; y = gi + (k - 1) * .24
            ax.plot([q.ci_low, q.ci_high], [y, y], color=S.ITEM[item], lw=1.0); ax.plot([q.slope_per_sd], [y], "o", color=S.ITEM[item], ms=3.0)
    ax.set_yticks(np.arange(4), [SHORT[r] for r in regs]); ax.invert_yaxis()
    for tl, r in zip(ax.get_yticklabels(), regs): tl.set_color(REG[r])
    ax.set_xlabel("Post-task trust per s.d. of\nmean perceived risk (points)"); g.append(("c", [ax]))
    S.label_panels(fig, g); save(fig, "figure_4_regional_trust")

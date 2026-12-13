"""Supplementary tables of the regional analyses (stage ``regional``).

``table_regions.tex`` gives, for each regional sample, the shape correlation with its random-group
reference, the level difference and the trust changes; ``table_region_tests.tex`` gives the tests of
differences between regions and between the larger country samples. Saved values are formatted;
nothing is estimated here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HEAD_REGIONS = '\\begin{table}[htbp]\\centering\\footnotesize\n\\caption{\\textbf{Regional samples.} $r$, correlation with the profile of all other participants; unshared, $100(1-r^2)$; reference, 2.5th percentile and median of $r$ in 2,000 random groups of the same size. Level and trust changes are in rating points with 95\\% bootstrap intervals (2,000 participant resamples).}\\label{tab:s24_regions}\n\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrrrrlll}\n\\toprule\nRegion & $n$ & Countries & $r$ & Unshared (\\%) & Ref.\\ 2.5\\% & Ref.\\ median & Level difference & ACC change & LKS change \\\\\n\\midrule\n'
FOOT_REGIONS = '\\bottomrule\n\\end{tabular}}\n\\end{table}\n'
HEAD_TESTS = '\\begin{table}[htbp]\\centering\\footnotesize\n\\caption{\\textbf{Differences between regions and between countries.} Heteroskedasticity-robust Wald tests of group indicators for the four European regions (3 degrees of freedom; $n=2,154$) and the nine countries with at least 30 participants (8 degrees of freedom; $n=1,967$), with the share of outcome variance between groups ($\\eta^2$). The last three rows test the interaction between mean risk and region in the model of post-task trust.}\\label{tab:s25_heterogeneity}\n\\begin{tabular}{lrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Regions} & \\multicolumn{3}{c}{Countries} \\\\\nOutcome & $\\chi^2$ & $P$ & $\\eta^2$ (\\%) & $\\chi^2$ & $P$ & $\\eta^2$ (\\%) \\\\\n\\midrule\n'
FOOT_TESTS = '\\bottomrule\n\\end{tabular}\n\\end{table}\n'
OUTCOMES = {"overall": "Change in overall trust", "acc": "Change in ACC trust", "lks": "Change in LKS trust",
            "lks_minus_acc": "LKS minus ACC change", "pre_overall": "Initial overall trust",
            "pre_acc": "Initial ACC trust", "pre_lks": "Initial LKS trust", "mean_risk": "Mean perceived risk"}


def _f(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace("-", "$-$")


def _p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def build(workspace: Path) -> list[Path]:
    source = Path(workspace) / "outputs" / "regional" / "tables"
    dest = Path(workspace) / "outputs" / "presentation" / "tables"
    dest.mkdir(parents=True, exist_ok=True)
    sim = pd.read_csv(source / "r2_region_shape_similarity.csv")
    lev = pd.read_csv(source / "r2_region_level_difference.csv").set_index("region")
    tr = pd.read_csv(source / "r3_trust_by_region_country.csv")
    het = pd.read_csv(source / "r3_heterogeneity_tests.csv")
    inter = pd.read_csv(source / "r4_interaction_tests.csv")
    summary = json.loads((source / "summary.json").read_text())

    def interval(mean, low, high):
        return f"{_f(mean)} ({_f(low)} to {_f(high)})"

    def change(region, item):
        r = tr[(tr.level == "region") & (tr.group == region) & (tr.item == item)].iloc[0]
        return interval(r["mean"], r.ci_low, r.ci_high)

    rows = []
    for r in sim.itertuples():
        level = lev.loc[r.region]
        rows.append(f"{r.region} & {r.n:,} & {summary['countries_per_region'][r.region]} & {r.shape_r:.3f} & "
                    f"{r.unshared_pct:.1f} & {r.ref_p2_5:.3f} & {r.ref_median:.3f} & "
                    f"{interval(level.level_difference, level.ci_low, level.ci_high)} & "
                    f"{change(r.region, 'acc')} & {change(r.region, 'lks')} \\\\")
    regions = dest / "table_regions.tex"
    regions.write_text(HEAD_REGIONS + "\n".join(rows) + "\n" + FOOT_REGIONS)

    def test(outcome, level):
        r = het[(het.outcome == outcome) & (het.level == level)].iloc[0]
        return f"{r.wald_chi2:.1f} & {_p(r.p)} & {100 * r.eta2:.1f}"

    rows = [f"{label} & {test(key, 'region')} & {test(key, 'country')} \\\\" for key, label in OUTCOMES.items()]
    rows.append("\\midrule")
    for item, r in zip(("overall", "ACC", "LKS"), inter.itertuples()):
        rows.append(f"Mean risk $\\times$ region, post-task {item} trust & {r.wald_chi2:.1f} & {_p(r.p)} & & & & \\\\")
    tests = dest / "table_region_tests.tex"
    tests.write_text(HEAD_TESTS + "\n".join(rows) + "\n" + FOOT_TESTS)
    return [regions, tests]

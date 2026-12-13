#!/usr/bin/env python3
"""Regional comparisons (stage ``regional``): European subregions and the larger country samples.

Reported countries are grouped into the United Nations M49 subregions of Europe. Participants who
reported a country outside Europe are described but excluded from the tests between regions. The stage
writes, to ``outputs/regional/tables`` in the workspace: sample counts; regional risk profiles with
bootstrap intervals; the correlation of each regional profile with that of all other participants and
its random-group reference; level differences; trust changes by region and by country with tests of
between-group differences; risk-trust associations by region; and the apportionment of rating variance
between events, participants, countries and regions (``summary.json``). No risk model is refitted.
"""
import json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from settings import DATA_DIR, WORKSPACE
from analyse_dynamics import BLOCKS, NPOS, profile_matrix
from country_reference import centre, group_r

OUT = WORKSPACE / "outputs/regional/tables"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261126; B = 2000
UK = "United Kingdom of Great Britain and Northern Ireland"
REGIONS = {
    "Southern Europe": ["Portugal", "Italy", "Spain", "Greece", "Slovenia"],
    "Eastern Europe": ["Poland", "Hungary", "Czech Republic", "Ukraine"],
    "Western Europe": ["Germany", "Netherlands", "France", "Belgium", "Austria", "Switzerland"],
    "Northern Europe": ["Sweden", "Finland", "Norway", "Denmark", "Iceland", "Estonia", "Latvia", UK],
}
EU4 = list(REGIONS)
C2R = {c: r for r, cs in REGIONS.items() for c in cs}
SCEN = {"B1": "LC", "B2": "SVM", "B3": "HB", "B4": "MB"}

def boot_ci(a, rng, b=B):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if len(a) < 2: return np.nan, np.nan
    idx = rng.integers(0, len(a), size=(b, len(a)))
    return tuple(np.quantile(a[idx].mean(1), [.025, .975]))

def wald(model, terms):
    names = list(model.params.index); sel = [n for n in names if any(t in n for t in terms)]
    Rm = np.zeros((len(sel), len(names)))
    for i, n in enumerate(sel): Rm[i, names.index(n)] = 1
    w = model.wald_test(Rm, scalar=True, use_f=False)
    return float(w.statistic), int(len(sel)), float(w.pvalue)

def variance_component(y, g):
    """One-way random-effects (ANOVA) estimate of the between-group variance share."""
    d = pd.DataFrame({"y": y, "g": g}).dropna(); k = d.g.nunique(); N = len(d)
    n = d.groupby("g").size(); m = d.groupby("g").y.mean(); grand = d.y.mean()
    msb = float((n * (m - grand) ** 2).sum() / (k - 1)); msw = float(((d.y - d.g.map(m)) ** 2).sum() / (N - k))
    n0 = (N - (n ** 2).sum() / N) / (k - 1); vb = max((msb - msw) / n0, 0.0)
    return dict(groups=int(k), n=int(N), var_between=vb, var_within=msw, icc=vb / (vb + msw), eta2=float((n * (m - grand) ** 2).sum() / ((d.y - grand) ** 2).sum()))

def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(DATA_DIR / "participants.parquet").set_index("participant_id", drop=False)
    w = pd.read_parquet(DATA_DIR / "windows.parquet"); w["risk"] = w.risk.astype(float)
    p["region"] = p.country.map(C2R).fillna("Outside Europe")
    assert p.region.isin(EU4 + ["Outside Europe"]).all()
    # R1 ------------------------------------------------------------------ regions
    r1 = p.groupby(["region", "country"]).size().rename("n").reset_index().sort_values(["region", "n"], ascending=[True, False])
    r1.to_csv(OUT / "r1_region_country_counts.csv", index=False)
    rc = p.region.value_counts()
    europe_n = int(rc[EU4].sum()); europe_countries = int(p[p.region != "Outside Europe"].country.nunique())
    # R2 ------------------------------------------------------------------ risk profiles
    mat = profile_matrix(w, p.index); X = mat.to_numpy(float); Mk = np.isfinite(X).astype(float); X0 = np.where(np.isfinite(X), X, 0.0)
    sum_all, cnt_all = X0.sum(0), Mk.sum(0)
    rows = []; sim = []
    for reg in EU4 + ["Outside Europe"]:
        mask = (p.region == reg).to_numpy(); sub = X[mask]
        idx = rng.integers(0, mask.sum(), size=(1000, mask.sum()))
        with np.errstate(invalid="ignore"): bm = np.stack([np.nanmean(sub[i], 0) for i in idx]) if mask.sum() >= 30 else None
        for j, (blk, k) in enumerate(mat.columns):
            lo, hi = (np.nanquantile(bm[:, j], [.025, .975]) if bm is not None else (np.nan, np.nan))
            rows.append(dict(region=reg, scenario=SCEN[blk], clip=k, n=int(Mk[mask, j].sum()), mean=float(np.nanmean(sub[:, j])), ci_low=lo, ci_high=hi))
        obs = group_r(sum_all, cnt_all, X0[mask].sum(0), Mk[mask].sum(0))
        n = int(mask.sum()); ref = []
        for _ in range(B):
            g = rng.choice(len(p), size=n, replace=False); ref.append(group_r(sum_all, cnt_all, X0[g].sum(0), Mk[g].sum(0)))
        ref = np.array(ref)
        sim.append(dict(region=reg, n=n, shape_r=obs, unshared_pct=100 * (1 - obs ** 2), ref_p2_5=np.quantile(ref, .025), ref_median=np.median(ref),
                        ref_unshared_median_pct=100 * (1 - np.median(ref) ** 2), share_random_groups_below=float((ref <= obs).mean())))
    pd.DataFrame(rows).to_csv(OUT / "r2_region_profiles.csv", index=False)
    sim = pd.DataFrame(sim); sim.to_csv(OUT / "r2_region_shape_similarity.csv", index=False)
    # pairwise correlations between the centred profiles of the four regions
    prof = {reg: centre(np.nanmean(X[(p.region == reg).to_numpy()], 0)) for reg in EU4}
    pair = pd.DataFrame([[np.corrcoef(prof[a], prof[b])[0, 1] for b in EU4] for a in EU4], index=EU4, columns=EU4); pair.to_csv(OUT / "r2_region_pairwise_r.csv")
    # level difference from other regions' ratings of the same event and clip
    v = w.dropna(subset=["risk"]).copy(); v["region"] = v.participant_id.map(p.region); key = ["event_key", "window_index"]
    tot = v.groupby(key).risk.agg(ts="sum", tn="size").reset_index(); own = v.groupby(["region", *key]).risk.agg(os_="sum", on="size").reset_index()
    v = v.merge(tot, on=key).merge(own, on=["region", *key]); v = v[v.tn > v.on]
    v["resid"] = v.risk - (v.ts - v.os_) / (v.tn - v.on)
    cell = v.groupby(["participant_id", "scenario", "window_index"]).resid.mean().unstack(["scenario", "window_index"]).reindex(p.index).mean(axis=1)
    lev = []
    for reg in EU4 + ["Outside Europe"]:
        a = cell[p.region == reg].dropna().to_numpy(); lo, hi = boot_ci(a, rng)
        lev.append(dict(region=reg, n=len(a), level_difference=a.mean(), ci_low=lo, ci_high=hi))
    pd.DataFrame(lev).to_csv(OUT / "r2_region_level_difference.csv", index=False)
    # R3 ------------------------------------------------------------------ trust changes
    p["delta_lks_minus_acc"] = p.trust_delta_lks - p.trust_delta_acc
    items = {"overall": "trust_delta_overall", "acc": "trust_delta_acc", "lks": "trust_delta_lks", "lks_minus_acc": "delta_lks_minus_acc"}
    big = p.country.value_counts(); big = list(big[big >= 30].index)
    tr = []
    for level, groups in [("region", EU4 + ["Outside Europe"]), ("country", big)]:
        for gname in groups:
            sub = p[p[level] == gname]
            for item, col in items.items():
                a = sub[col].dropna().to_numpy(); lo, hi = boot_ci(a, rng)
                tr.append(dict(level=level, group=gname, item=item, n=len(a), mean=a.mean(), ci_low=lo, ci_high=hi))
            for item in ["overall", "acc", "lks"]:
                a = sub[f"trust_pre_{item}"].dropna().to_numpy(); lo, hi = boot_ci(a, rng)
                tr.append(dict(level=level, group=gname, item=f"pre_{item}", n=len(a), mean=a.mean(), ci_low=lo, ci_high=hi))
    pd.DataFrame(tr).to_csv(OUT / "r3_trust_by_region_country.csv", index=False)
    eu = p[p.region.isin(EU4)].copy(); nine = p[p.country.isin(big)].copy(); het = []
    for item, col in {**items, "pre_overall": "trust_pre_overall", "pre_acc": "trust_pre_acc", "pre_lks": "trust_pre_lks", "mean_risk": "risk_person_mean"}.items():
        for level, data in [("region", eu), ("country", nine)]:
            m = smf.ols(f"{col} ~ C({level})", data=data).fit(cov_type="HC1"); stat, df, pv = wald(m, [f"C({level})"])
            vc = variance_component(data[col], data[level])
            het.append(dict(outcome=item, level=level, groups=vc["groups"], n=vc["n"], wald_chi2=stat, df=df, p=pv, eta2=vc["eta2"], icc=vc["icc"]))
    het = pd.DataFrame(het); het.to_csv(OUT / "r3_heterogeneity_tests.csv", index=False)
    # R4 ------------------------------------------------------------------ risk-trust association by region
    df = eu.copy(); df["mean_risk"] = mat.mean(axis=1).reindex(df.index)
    ref = p.copy(); ref["mean_risk"] = mat.mean(axis=1)
    df["mean_risk_z"] = (df.mean_risk - ref.mean_risk.mean()) / ref.mean_risk.std(ddof=1)
    df["age_10"] = (df.age - p.age.mean()) / 10; df["experience_10"] = (df.driving_exp_years - p.driving_exp_years.mean()) / 10
    df["gender"] = df.gender.fillna("Missing").astype(str)
    assoc = []; inter = []
    for item in ["overall", "acc", "lks"]:
        base = f"trust_post_{item} ~ trust_pre_{item} + age_10 + experience_10 + C(gender)"
        m = smf.ols(base + " + mean_risk_z * C(region)", data=df).fit(cov_type="HC1"); stat, k, pv = wald(m, ["mean_risk_z:C(region)"])
        inter.append(dict(item=item, n=int(m.nobs), wald_chi2=stat, df=k, p=pv))
        for reg in EU4:
            mr = smf.ols(base + " + mean_risk_z", data=df[df.region == reg]).fit(cov_type="HC1"); ci = mr.conf_int().loc["mean_risk_z"]
            assoc.append(dict(region=reg, item=item, n=int(mr.nobs), slope_per_sd=mr.params["mean_risk_z"], ci_low=ci[0], ci_high=ci[1]))
    pd.DataFrame(assoc).to_csv(OUT / "r4_risk_trust_slopes_by_region.csv", index=False); pd.DataFrame(inter).to_csv(OUT / "r4_interaction_tests.csv", index=False)
    # R5 ------------------------------------------------------------------ variance decomposition of clip ratings
    r = w.dropna(subset=["risk"]).copy(); r["region"] = r.participant_id.map(p.region); r["country2"] = r.participant_id.map(p.country)
    total = r.risk.var(ddof=0); stim = r.groupby(["event_key", "window_index"]).risk.transform("mean"); res1 = r.risk - stim
    pm = res1.groupby(r.participant_id).transform("mean"); res2 = res1 - pm
    n_i = r.groupby("participant_id").size(); person_mean = res1.groupby(r.participant_id).mean()
    noise = res2.var(ddof=0) * len(r) / (len(r) - len(n_i))
    var_person = max(person_mean.var(ddof=1) - noise * (1 / n_i).mean(), 0)
    pe = pd.DataFrame({"y": person_mean, "country": p.country.reindex(person_mean.index), "region": p.region.reindex(person_mean.index)})
    vc_c = variance_component(pe.y, pe.country); e4 = pe[pe.region.isin(EU4)]; vc_r = variance_component(e4.y, e4.region)
    r5 = dict(total_variance=total, stimulus_share=float(stim.var(ddof=0) / total), participant_share=float(var_person / total),
              residual_share=float(noise / total), country_share_of_participant_variance=vc_c["icc"], region_share_of_participant_variance=vc_r["icc"],
              country_share_of_total=float(vc_c["var_between"] / total), region_share_of_total=float(vc_r["var_between"] / total),
              n_ratings=int(len(r)), n_stimulus_cells=int(r.groupby(["event_key", "window_index"]).ngroups))
    summary = dict(seed=SEED, bootstrap=B, europe_n=europe_n, europe_countries=europe_countries, outside_europe_n=int(rc.get("Outside Europe", 0)),
                   outside_europe_countries=int(p[p.region == "Outside Europe"].country.nunique()), region_n={k: int(v) for k, v in rc.items()},
                   countries_per_region={k: int(p[p.region == k].country.nunique()) for k in rc.index}, r5=r5, large_countries=big)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()

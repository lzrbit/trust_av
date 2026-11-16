#!/usr/bin/env python3
"""Random-group reference for the country shape correlations (manuscript v10:
main Fig. 2g, Supplementary Section S12 and Table S23).

Frozen specification: config/country_reference.json. The stage first reproduces the
saved country shape correlations of the dynamics stage (a2_country_shape_similarity.csv)
to 1e-12, then draws, for each distinct country size n, 2,000 groups of n participants
uniformly without replacement from all participants (country ignored) and computes the
same correlation between each group's scenario-centred profile and that of the remaining
participants. One random stream per size: numpy default_rng([seed, n]).
Prerequisite stage: dynamics.
"""
from settings import WORKSPACE as ROOT, DATA_DIR, REPO, relative_label
from analyse_dynamics import BLOCKS, NPOS, profile_matrix
from pathlib import Path
import hashlib, json, platform
import numpy as np, pandas as pd

CONFIG = REPO / 'config/country_reference.json'
OUT = ROOT / 'outputs/country_reference'

SLICES = []
_o = 0
for _b in BLOCKS:
    SLICES.append(slice(_o, _o + NPOS[_b])); _o += NPOS[_b]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def centre(v):
    v = v.copy()
    for s in SLICES:
        v[s] = v[s] - np.nanmean(v[s]) if np.isfinite(v[s]).any() else v[s]
    return v


def corr(a, b):
    good = np.isfinite(a) & np.isfinite(b)
    if good.sum() <= 3:
        return np.nan
    x, y = a[good], b[good]
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def group_r(sum_all, cnt_all, sum_g, cnt_g):
    """r between a group's profile and the profile of all other participants."""
    with np.errstate(invalid='ignore', divide='ignore'):
        g = np.where(cnt_g > 0, sum_g / np.where(cnt_g > 0, cnt_g, 1), np.nan)
        rest = cnt_all - cnt_g
        r = np.where(rest > 0, (sum_all - sum_g) / np.where(rest > 0, rest, 1), np.nan)
    return corr(centre(g), centre(r))


def main():
    cfg = json.loads(CONFIG.read_text())
    seed, draws, atol = cfg['seed'], cfg['draws_per_size'], cfg['observed_reproduction_atol']
    sources = {'participants': DATA_DIR / 'participants.parquet', 'windows': DATA_DIR / 'windows.parquet',
               'observed': ROOT / 'outputs/core/tables/a2_country_shape_similarity.csv'}
    p = pd.read_parquet(sources['participants'])
    w = pd.read_parquet(sources['windows'])
    saved = pd.read_csv(sources['observed'])
    w['risk'] = w['risk'].astype(float)
    mat = profile_matrix(w, p['participant_id'].to_numpy())
    X = mat.to_numpy(float)
    M = np.isfinite(X).astype(float)
    X0 = np.where(np.isfinite(X), X, 0.0)
    sum_all, cnt_all = X0.sum(0), M.sum(0)
    country = p['country'].to_numpy()

    rows = []
    for r in saved.itertuples():
        mask = country == r.country
        obs = group_r(sum_all, cnt_all, X0[mask].sum(0), M[mask].sum(0))
        assert int(mask.sum()) == int(r.n_participants), r.country
        assert np.isclose(obs, r.shape_r, rtol=0, atol=atol), (r.country, obs, r.shape_r)
        rows.append({'country': r.country, 'n_participants': int(r.n_participants), 'shape_r': obs})
    obs = pd.DataFrame(rows)

    sizes = sorted(obs['n_participants'].unique(), reverse=True)
    ref, N = {}, len(X0)
    for n in sizes:
        rng = np.random.default_rng([seed, int(n)])
        vals = np.empty(draws)
        for b in range(draws):
            idx = rng.choice(N, size=int(n), replace=False)
            vals[b] = group_r(sum_all, cnt_all, X0[idx].sum(0), M[idx].sum(0))
        ref[int(n)] = vals

    out = []
    for r in obs.itertuples():
        v = ref[r.n_participants]
        valid = v[np.isfinite(v)]
        q025, q50, q975 = np.quantile(valid, [.025, .5, .975])
        out.append({'country': r.country, 'n_participants': r.n_participants, 'shape_r': r.shape_r,
                    'reference_q025': q025, 'reference_median': q50, 'reference_q975': q975,
                    'percentile_rank_observed': float(np.mean(valid <= r.shape_r)),
                    'below_reference_q025': bool(r.shape_r < q025),
                    'reference_draws_attempted': draws, 'reference_draws_valid': int(len(valid)), 'seed': seed})
    out = pd.DataFrame(out)
    (OUT / 'tables').mkdir(parents=True, exist_ok=True)
    (OUT / 'reports').mkdir(parents=True, exist_ok=True)
    table = OUT / 'tables/country_shape_random_group_reference.csv'
    out.to_csv(table, index=False, float_format='%.17g')
    large = out[out['n_participants'] >= cfg['large_sample_threshold']]
    report = {'status': 'pass', 'config_sha256': sha(CONFIG), 'observed_reproduced_atol': atol,
              'n_countries': len(out), 'n_below_q025_all': int(out['below_reference_q025'].sum()),
              'countries_below_q025': out.loc[out['below_reference_q025'], 'country'].tolist(),
              'n_large': len(large), 'n_large_below_q025': int(large['below_reference_q025'].sum()),
              'draws_per_size': draws, 'sizes': [int(s) for s in sizes],
              'inputs': {k: {'path': relative_label(v), 'sha256': sha(v)} for k, v in sources.items()},
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
              'script_sha256': sha(__file__), 'output_sha256': sha(table)}
    (OUT / 'reports/country_shape_reference_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ['n_countries', 'n_below_q025_all', 'n_large', 'n_large_below_q025']}))


if __name__ == '__main__':
    main()

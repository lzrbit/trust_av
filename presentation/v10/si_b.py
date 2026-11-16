"""Supplementary Figures S14–S27 from the reviewed, saved numeric results.

Display-only calculations preserve the original samples, pair aggregation,
support rules, intervals and Holm family. All marks remain native vectors.
"""
from __future__ import annotations

from itertools import combinations
import json

import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .. import style_v10 as S
from ..figures import LABELS as ORIGINAL_LABELS, SHORT


LABELS = {**ORIGINAL_LABELS, 'km_12m': 'Past-year driving distance'}
ATTITUDES = ['trust_pre_overall', 'trust_pre_acc', 'trust_pre_lks',
             'accept_pre_delegate', 'accept_pre_monitor_raw', 'accept_pre_distract']
FAMILIES = {
    'Questionnaire identity': 'Stimulus identity',
    'Demographics and experience': 'Demographics',
    'Reported country': 'Reported country',
    'Initial trust': 'Initial trust',
    'Automation experience': 'Automation use',
    'Driving history and habits': 'Driving habits',
    'Initial acceptance items': 'Initial acceptance',
}
FACTORS = {
    'LC': ['design_distance', 'lateral_behaviour', 'acc_style'],
    **{key: ['design_distance', 'design_speed', 'design_braking']
       for key in ['SVM', 'HB', 'MB']},
}


def _panel(b, f, letter, title, sources, detail, **kwargs):
    b.heading(f, letter, title)
    b.panel(b.current['id'], letter, title, sources, detail, **kwargs)


def _finish(b, f, groups, single=False):
    # The shared save audit also checks tick artists outside the view limits.
    for ax in f.axes:
        for axis, limits in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
            low, high = sorted(limits)
            ticks = axis.get_majorticklocs()
            if any(v < low or v > high for v in ticks):
                axis.set_ticks([v for v in ticks if low <= v <= high])
    return b.finish(f, groups, label=not single, label_position='below')


def _tag(ax, text, color=S.INK, x=.04, y=.95):
    return ax.text(x, y, text, transform=ax.transAxes, ha='left', va='top',
                   color=color, fontsize=S.FONT_SIZE)


def render_full_importance(b):
    f = b.figure(132, 120)
    d = b.table('m2_shap_global_importance').sort_values('mean_abs_shap')
    assert len(d) == 26
    ax = b.ax(f, 44, 13, 72, 114)
    ax.barh(np.arange(26), d.mean_abs_shap, height=.65,
            color=[S.FAMILY[FAMILIES[family]] for family in d.family])
    ax.set(yticks=np.arange(26), yticklabels=[LABELS.get(v, v) for v in d.feature],
           ylim=(-.7, 25.7), xlim=(0, float(d.mean_abs_shap.max()) * 1.04),
           xlabel='Mean |SHAP| (risk points)')
    ax.set_xticks([0, .1, .2, .3, .4])
    S.despine(ax, left=False)
    handles = [Patch(facecolor=S.FAMILY[family], edgecolor='none', label=family)
               for family in FAMILIES.values()]
    legend = ax.legend(handles=handles, loc='center right', bbox_to_anchor=(.97, .40),
                       title='Input family', title_fontsize=S.FONT_SIZE,
                       handlelength=1.2, labelspacing=.6)
    _panel(b, f, '', 'All model-feature attributions', ['tables/m2_shap_global_importance.csv'],
           'All 26 source variables, including stimulus identifiers and reported country; '
           'saved mean absolute TreeSHAP contributions across 34566 held-out event rows. '
           'No uncertainty interval.', transform='Full saved rank and unchanged variable aggregation; '
           'bar length encodes magnitude; distinct hues encode the saved input family using '
           'the same family colours as main Fig. 4c,d.')
    _finish(b, f, [('', [ax, legend])], single=True)


def render_dependence(b):
    f = b.figure(133)
    d = pd.read_parquet(b.source / 'prediction/m2_oof_shap.parquet').sample(6000, random_state=20261001)
    assert len(d) == 6000 and d.participant_id.nunique() == 2057
    features = ['trust_pre_overall', 'trust_pre_acc', 'accept_pre_delegate',
                'accept_pre_monitor_raw', 'accept_pre_distract']
    positions = [(15, 85), (75, 85), (135, 85), (45, 20), (105, 20)]
    groups = []
    for i, (feature, (x, y)) in enumerate(zip(features, positions)):
        ax = b.ax(f, x, y, 41, 43)
        color = S.ITEM['overall'] if i == 0 else S.ITEM['acc'] if i == 1 else S.SLATE
        ax.scatter(d['value__' + feature], d['shap__' + feature], s=3,
                   alpha=.13, color=color, lw=0, rasterized=False)
        S.zero_line(ax, 'y')
        label = LABELS[feature] if feature == 'trust_pre_acc' else LABELS[feature].lower()
        ax.set(xlabel='Initial ' + label + '\n(points)',
               xticks=[0, 2, 4, 6, 8, 10])
        if i in [0, 3]:
            ax.set_ylabel('SHAP contribution (risk points)')
        ax.yaxis.set_major_locator(MaxNLocator(4))
        groups.append(('abcde'[i], [ax]))
        _panel(b, f, 'abcde'[i], LABELS[feature] + ' SHAP dependence',
               ['prediction/m2_oof_shap.parquet'],
               'Same fixed 6000 held-out event-row sample from 2057 people as main Fig. 4e–h. '
               'Numeric pre-task score versus its saved TreeSHAP contribution, not an intervention '
               'effect. A person can contribute multiple rows.',
               transform='Original event rows without jitter, resampling or new exclusions; '
               'display sample random_state 20261001.', n=2057)
    _finish(b, f, groups)


def render_full_pair_matrix(b):
    f = b.figure(151, 164)
    d = b.table('m2_global_pair_interactions')
    features = b.table('m2_shap_global_importance').feature.tolist()
    assert len(features) == 26 and len(d) == 325
    expected = {frozenset(x) for x in combinations(features, 2)}
    assert {frozenset((r.feature_a, r.feature_b)) for r in d.itertuples()} == expected
    matrix = np.full((26, 26), np.nan)
    for r in d.itertuples():
        i, j = features.index(r.feature_a), features.index(r.feature_b)
        matrix[i, j] = matrix[j, i] = r.mean_abs_pair_contribution
    ax = b.ax(f, 35, 10, 124, 124)
    mesh = ax.pcolormesh(np.arange(27)-.5, np.arange(27)-.5,
                         np.ma.masked_invalid(matrix), cmap=S.SEQUENTIAL, vmin=0, rasterized=False)
    ax.set(ylim=(25.5, -.5), yticks=range(26),
           yticklabels=[f'{i+1:02d}  {LABELS.get(v, v)}' for i, v in enumerate(features)],
           xticks=range(26), xticklabels=[str(i+1) for i in range(26)],
           xlabel='Input number (same order as rows)')
    ax.tick_params(length=0, pad=2)
    S.despine(ax, left=False, bottom=False)
    cax = b.ax(f, 52, 144, 90, 2)
    S.colorbar(f, mesh, cax, 'Mean |pair SHAP| (risk points)', orientation='horizontal',
               ticks=[0, .02, .04])
    _panel(b, f, '', 'All true pair contributions',
           ['tables/m2_global_pair_interactions.csv', 'tables/m2_shap_global_importance.csv'],
           'All 325 unordered pairs among 26 model source variables; symmetric display of mean '
           'absolute twice-off-diagonal TreeSHAP interaction from 400 held-out event rows, '
           '100 people. Diagonal masked, not zero-valued estimated main effects.',
           transform='Symmetric matrix, each saved unordered pair appears twice for alignment; '
           'white diagonal is masked. Column numbers refer to the complete row labels.', n=100)
    _finish(b, f, [('', [ax, cax])], single=True)


def render_pair_maps(b):
    f = b.figure(80)
    pairs = pd.read_parquet(b.source / 'prediction/m2_sampled_true_interactions.parquet')
    groups = []
    for i, feature in enumerate(['driving_exp_years', 'trust_pre_lks', 'trust_pre_acc']):
        rows = pairs[(pairs.feature_a == 'age') & (pairs.feature_b == feature)]
        assert len(rows) == 400 and rows.groupby('participant_id').size().eq(4).all()
        d = rows.groupby('participant_id', as_index=False).agg(
            value_a=('value_a', 'first'), value_b=('value_b', 'first'),
            pair_contribution=('pair_contribution', 'mean'))
        assert len(d) == 100
        xx, yy = d.value_a.to_numpy(), d.value_b.to_numpy()
        if i:
            rng = np.random.default_rng(20261001)
            if d.value_a.nunique() < 15:
                xx = xx + rng.uniform(-.1, .1, len(xx))
            if d.value_b.nunique() < 15:
                yy = yy + rng.uniform(-.1, .1, len(yy))
        lim = max(d.pair_contribution.abs().quantile(.99), 1e-5)
        x = 14 + 60*i
        ax = b.ax(f, x, 19, 41, 43)
        sc = ax.scatter(xx, yy, c=d.pair_contribution, cmap=S.DIVERGING,
                        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                        s=9 if not i else 12, alpha=.85 if not i else .8, lw=0,
                        rasterized=False)
        ax.set(xlabel='Age (years)', ylabel='Driving experience (years)' if not i
               else 'Initial ' + LABELS[feature] + ' (points)')
        ax.xaxis.set_major_locator(MaxNLocator(4))
        if i:
            ax.set(ylim=(-.5, 10.5), yticks=[0, 2, 4, 6, 8, 10])
        cax = b.ax(f, x, 73, 41, 2)
        cb = S.colorbar(f, sc, cax, 'Pair SHAP (risk points)', orientation='horizontal',
                       ticks=[-lim, 0, lim], fmt='%.3f')
        # FormatStrFormatter does not substitute the typographic minus sign.
        cb.ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, position: f'{value:.3f}'.replace('-', '−')))
        groups.append(('abc'[i], [ax, cax]))
        _panel(b, f, 'abc'[i], 'Age by ' + LABELS[feature] + ' pair contribution',
               ['prediction/m2_sampled_true_interactions.parquet'],
               '100 held-out participants; 400 sampled event rows, four per person. Each point '
               'uses saved true pair contributions averaged over that participant’s four sampled events.',
               transform='Per-participant averaging; ' +
               ('no jitter. ' if not i else 'deterministic uniform ±0.1 trust-axis jitter '
                '(seed 20261001); age positions unchanged. ') +
               f'Symmetric colour limits ±{lim:.17g}, the original 99th absolute percentile; '
               'values outside are colour-clipped only.', n=100)
    _finish(b, f, groups)


def render_country_attributions(b):
    f = b.figure(145)
    d = b.table('m2_country_attributions')
    countries = b.table('d2_country_coverage').country.tolist()
    counts = d.groupby('country').n_participants.first()
    mag = b.table('m2_shap_family_importance').sort_values('mean_abs_grouped_shap')
    colors = {family: S.FAMILY[FAMILIES[family]] for family in mag.family}
    order = mag.family.tolist()[::-1]
    wide = d.pivot(index='country', columns='family', values='mean_absolute_contribution').reindex(countries)
    assert wide.shape == (29, 7) and not wide.isna().any().any()
    ax = b.ax(f, 37, 26, 138, 113)
    left = np.zeros(29)
    for fam in order:
        ax.barh(range(29), wide[fam], left=left, color=colors[fam], height=.72,
                label=FAMILIES[fam], edgecolor='white', linewidth=.2)
        left += wide[fam].to_numpy()
    ax.set(yticks=range(29), yticklabels=[f'{SHORT.get(c, c)}  {counts[c]}' for c in countries],
           ylim=(28.6, -.7), xlabel='Mean |family SHAP| (risk points)')
    ax.xaxis.set_major_locator(MaxNLocator(5))
    S.despine(ax, left=False)
    handles, labels = ax.get_legend_handles_labels()
    legend = f.legend(handles, labels, loc='lower center', bbox_to_anchor=(.52, .04),
                      ncol=4, columnspacing=1.1, handlelength=1.2)
    _panel(b, f, '', 'Family attribution by reported country',
           ['tables/m2_country_attributions.csv', 'tables/d2_country_coverage.csv',
            'tables/m2_shap_family_importance.csv'],
           'All 29 countries in descending participant count; seven stacked mean absolute '
           'signed family sums. Known-country participant-held-out models, not country-held-out '
           'explanations. No new uncertainty interval.',
           transform='Exact saved magnitudes. Stack and legend follow the descending global '
           'family order of Fig. 4c; distinct hues identify the seven input families using '
           'the shared S.FAMILY palette. Country labels include participant n.')
    _finish(b, f, [('', [ax, legend])], single=True)


def render_substitution(b):
    f = b.figure(68)
    d = b.table('m2_age_experience_sensitivity_attribution')
    full = b.table('m2_shap_global_importance').set_index('feature')
    ax = b.ax(f, 33, 17, 49, 45)
    for j, (spec, feature) in enumerate([('without_age', 'driving_exp_years'),
                                       ('without_driving_exp_years', 'age')]):
        q = d[(d.specification == spec) & (d.feature == feature)]
        base = float(full.loc[feature, 'mean_abs_shap'])
        removed = float(np.average(q.mean_abs_shap, weights=q.n))
        ax.plot([base, removed], [j, j], color=S.GREY_LIGHT, lw=1)
        ax.scatter(base, j, s=14, color=S.MODEL['lightgbm'],
                   label='Full model' if j == 0 else None, zorder=3)
        ax.scatter(removed, j, s=16, facecolor='white', edgecolor=S.SLATE,
                   marker='D', lw=.8, label='Other input removed' if j == 0 else None, zorder=3)
    ax.set(yticks=range(2), yticklabels=['Driving experience\n(age removed)',
           'Age\n(experience removed)'], ylim=(1.6, -.6), xlim=(0, .13),
           xticks=[0, .05, .10], xlabel='Mean |SHAP| (risk points)')
    ax.legend(loc='upper left', bbox_to_anchor=(.02, .99), ncol=1, borderaxespad=0)
    _panel(b, f, 'a', 'Correlated-attribute attribution substitution',
           ['tables/m2_age_experience_sensitivity_attribution.csv',
            'tables/m2_shap_global_importance.csv'],
           'Saved fold-specific mean absolute SHAP weighted by event count; '
           'identical saved refits, no new fitting.',
           transform='Full LightGBM model shown by filled violet circles; omission models '
           'by hollow slate diamonds. Numeric summaries unchanged.')
    perf = b.table('m2_performance')
    base = perf[(perf.protocol == 'participant_5fold') & (perf.model == 'LightGBM')].iloc[0]
    ab = b.table('m2_age_experience_sensitivity_metrics').set_index('model')
    rows = [base, ab.loc['LightGBM_without_age'], ab.loc['LightGBM_without_driving_exp_years']]
    bx = b.ax(f, 126, 17, 48, 45)
    for i, row in enumerate(rows):
        bx.errorbar(row.r2, i, xerr=[[row.r2-row.r2_ci_low], [row.r2_ci_high-row.r2]],
                    fmt='o' if not i else 'D', ms=3, color=S.MODEL['lightgbm'] if not i else S.SLATE,
                    mfc=S.MODEL['lightgbm'] if not i else 'white', lw=.75, capsize=1.5)
    bx.set(yticks=range(3), yticklabels=['Full model', 'Without age', 'Without experience'],
           ylim=(2.6, -.6), xlabel='Held-out R²', xlim=(.20, .245), xticks=[.20, .22, .24])
    _panel(b, f, 'b', 'Held-out performance after feature removal',
           ['tables/m2_performance.csv', 'tables/m2_age_experience_sensitivity_metrics.csv'],
           'Saved LightGBM participant-held-out performance: full, age omitted, or driving-experience '
           'omitted. 34566 event means; no additional tuning or refitting. Intervals are marginal '
           'per-model intervals, not a CI for the difference.',
           ci='Saved pointwise 95% participant-cluster bootstrap intervals; fixed held-out predictions.',
           transform='Full LightGBM model shown by filled violet circles; omission models '
           'by hollow slate diamonds. Numeric summaries unchanged.')
    _finish(b, f, [('a', [ax]), ('b', [bx])])


def render_whatif_support(b):
    f = b.figure(81)
    d = pd.read_csv(b.input('whatif_support_coverage.csv'))
    d = d[(d.analysis == 'primary') & (d.min_count == 10) & (d.country == 'ALL')]
    d = d.set_index('context').reindex(ATTITUDES)
    assert len(d) == 6
    keys = ['n_boundary_excluded', 'n_radius_excluded_after_boundary',
            'n_count_excluded_after_boundary_radius', 'n_eligible']
    labels = ['Outside score boundary', 'Outside neighbour radius',
              'Insufficient local neighbours', 'Eligible common support']
    values = d[keys].to_numpy(float)
    assert np.isfinite(values).all() and np.all(values.sum(1) == 2164)
    ax = b.ax(f, 35, 24, 139, 51)
    left = np.zeros(6)
    colors = [S.SUPPORT[key] for key in ['boundary', 'radius', 'neighbours', 'eligible']]
    for key, label, color in zip(keys, labels, colors):
        ax.barh(range(6), d[key], left=left, color=color, height=.65, label=label)
        left += d[key].to_numpy()
    for i, n in enumerate(d.n_eligible):
        ax.text(2164-n/2, i, f'n = {int(n)}', ha='center', va='center',
                fontsize=S.FONT_SIZE, color='white')
    ax.set(yticks=range(6), yticklabels=[LABELS[x] for x in ATTITUDES], ylim=(5.6, -.6),
           xlim=(0, 2164), xticks=[0, 500, 1000, 1500, 2000], xlabel='Participants (n)')
    S.despine(ax, left=False)
    legend = ax.legend(loc='lower center', bbox_to_anchor=(.43, -.40), ncol=2,
                       handlelength=1.4, columnspacing=1.5)
    _panel(b, f, '', 'Support coverage for primary one-point what-if comparisons',
           ['saved/whatif_support_coverage.csv'],
           'Six one-item common support populations at minimum-neighbour count 10. Exclusions are '
           'sequential and mutually exclusive: boundary, then radius among boundary-valid people, '
           'then neighbour count among boundary-and-radius-valid people. Each stack totals 2164. '
           'Marginal radius/local-count validity fields are not treated as a sequential funnel.',
           transform='Exact source counts; no new support rule or eligibility filtering. '
           'Distinct S.SUPPORT colours identify the three exclusion stages and eligible support; '
           'white labels give the eligible participant count.')
    _finish(b, f, [('', [ax, legend])], single=True)


def render_whatif_dose(b):
    f = b.figure(76)
    d = pd.read_csv(b.input('whatif_dose.csv'))
    d = d[d.scope == 'pooled']
    groups = []
    for j, (feature, item) in enumerate([('trust_pre_acc', 'acc'), ('trust_pre_lks', 'lks')]):
        q = d[d.context == feature].sort_values('contrast')
        assert len(q) == 5 and q.n_eligible.nunique() == 1
        ax = b.ax(f, 18+90*j, 19, 64, 51)
        S.zero_line(ax, 'y')
        ax.errorbar(q.contrast, q.estimate, yerr=[q.estimate-q.ci_low, q.ci_high-q.estimate],
                    fmt='o-', color=S.ITEM[item], ms=3, lw=.8, elinewidth=.7, capsize=1.5)
        ax.set(xlabel='Change to initial score (points)', ylabel='Predicted-risk change (points)',
               xticks=[-2, -1, 0, 1, 2])
        ax.yaxis.set_major_locator(MaxNLocator(4))
        _tag(ax, f'{item.upper()} trust\nCommon support: n = {int(q.n_eligible.iloc[0])}',
             x=.42)
        groups.append(('ab'[j], [ax]))
        _panel(b, f, 'ab'[j], item.upper() + ' model-response dose profile',
               ['saved/whatif_dose.csv'],
               'Fixed-model responses to score changes −2, −1, 0, +1, +2 on the common support '
               'set for all five settings. Joining segments connect discrete evaluated settings '
               'and do not establish a smooth dose-response relationship.',
               ci='Saved pointwise 95% participant-bootstrap intervals.', n=int(q.n_eligible.iloc[0]))
    _finish(b, f, groups)


def render_whatif_sensitivity(b):
    f = b.figure(123)
    d = pd.concat([pd.read_csv(b.input('whatif_support_sensitivity.csv')),
                   pd.read_csv(b.input('whatif_primary.csv'))], ignore_index=True)
    d = d[(d.scope == 'pooled') & d.min_count.isin([5, 10, 20])]
    lo, hi = float(d.ci_low.min()), float(d.ci_high.max())
    margin = .12*(hi-lo)
    groups = []
    for i, feature in enumerate(ATTITUDES):
        ax = b.ax(f, 15+60*(i % 3), 74-58*(i // 3), 41, 40)
        q = d[d.context == feature]
        assert len(q) == 6
        for step, color in [(-1, S.DIRECTION['decrease']), (1, S.DIRECTION['increase'])]:
            ss = q[q.contrast == step].sort_values('min_count')
            ax.errorbar(ss.min_count, ss.estimate,
                        yerr=[ss.estimate-ss.ci_low, ss.ci_high-ss.estimate], fmt='o-',
                        ms=3, color=color, lw=.8, elinewidth=.7, capsize=1.5,
                        label=f'{step:+d} point'.replace('-', '−'))
        for threshold in sorted(q.loc[q.estimate.isna(), 'min_count'].unique()):
            assert q[q.min_count == threshold].estimate.isna().all()
            # Reporting threshold is MIN_N = 30 in analyse_whatif.py; no new filtering.
            assert q[q.min_count == threshold].n_eligible.lt(30).all()
            ax.annotate('Not estimated\n(n < 30)', xy=(threshold, .67), xycoords=('data', 'axes fraction'),
                        ha='right', va='center', fontsize=S.SMALL_SIZE, color=S.SLATE)
        counts = q[q.contrast == 1].set_index('min_count').n_eligible
        ax.set(xticks=[5, 10, 20], xticklabels=[f'{v}\nn = {int(counts.loc[v])}' for v in [5, 10, 20]],
               xlim=(4, 21), ylim=(lo-margin, hi+margin), xlabel='Minimum neighbours')
        S.zero_line(ax, 'y')
        ax.tick_params(axis='x', labelsize=S.SMALL_SIZE)
        ax.set_yticks([v for v in [-.04, 0, .04, .08, .12] if lo-margin <= v <= hi+margin])
        if i % 3 == 0:
            ax.set_ylabel('Predicted-risk change (points)')
        _tag(ax, LABELS[feature])
        groups.append(('abcdef'[i], [ax]))
        _panel(b, f, 'abcdef'[i], LABELS[feature] + ' support-threshold sensitivity',
               ['saved/whatif_primary.csv', 'saved/whatif_support_sensitivity.csv'],
               'Pooled fixed-model responses to one-point decrements/increments under '
               'minimum-neighbour counts 5, 10, 20. Eligible participants differ by threshold; '
               'axis labels report n. Source rows with insufficient support remain unestimated '
               'and are explicitly labelled Not estimated (n < 30); no zero effect is imputed. This changes the '
               'support population, not only a numerical tuning value.',
               ci='Saved pointwise 95% participant-bootstrap intervals.',
               n='threshold- and item-specific; labelled in the plot')
    handles, labels = ax.get_legend_handles_labels()
    f.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, 1), ncol=2)
    _finish(b, f, groups)


def render_robustness(b):
    f = b.figure(130)
    d = b.table('a2_sensitivity_profiles')
    variants = [('positive_primary', 'Primary (scenario colour)', None, '-'),
                ('zeros_as_scores_diagnostic', 'Zeros as scores (diagnostic)', S.GREY, ':'),
                ('positive_duration_qc', 'Duration subset', S.SLATE, '--'),
                ('positive_complete_events', 'Complete events', S.INK, '-.'),
                ('positive_equal_country_weight', 'Equal country weighting', S.GREY, (0, (4, 1, 1, 1)))]
    markers = {'positive_primary': 'o', 'zeros_as_scores_diagnostic': 's',
               'positive_duration_qc': '^', 'positive_complete_events': 'x',
               'positive_equal_country_weight': 'D'}
    groups = []
    for i, (block, scenario) in enumerate(S.SCENARIO_KEYS.items()):
        ax = b.ax(f, 15+90*(i % 2), 83-62*(i // 2), 69, 40)
        # Draw the primary last so close sensitivity curves cannot conceal it.
        for variant, label, color, ls in variants[1:] + variants[:1]:
            q = d[(d.scenario == block) & (d.variant == variant)].sort_values('position')
            assert len(q) == (6 if block == 'B1' else 5)
            ax.plot(q.position, q['mean'], marker=markers[variant], ms=2.5,
                    markerfacecolor=color or S.SCENARIO[scenario], markeredgewidth=.5,
                    lw=1 if variant == 'positive_primary' else .8,
                    color=color or S.SCENARIO[scenario], ls=ls, label=label)
        ax.set(xlabel='Clip (6-s segments)', ylabel='Mean risk (points)', ylim=(1, 5.5),
               yticks=[1, 2, 3, 4, 5], xticks=range(1, 7 if block == 'B1' else 6))
        _tag(ax, scenario, S.SCENARIO[scenario])
        groups.append(('abcd'[i], [ax]))
        _panel(b, f, 'abcd'[i], scenario + ' sensitivity curves',
               ['tables/a2_sensitivity_profiles.csv'],
               'Five saved variants: positive-score primary, zeros-as-scores diagnostic, '
               'duration-QC subset, complete-event subset, equal-country weighting. '
               'No new CI or exclusion rule.', n='varies by saved variant and clip position')
    handles = [Line2D([], [], color=color or S.INK, ls=ls, lw=1 if color is None else .8,
                      marker=markers[variant], ms=2.5, label=label)
               for variant, label, color, ls in variants]
    f.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .002),
             ncol=3, handlelength=2.2, columnspacing=1.2)
    _finish(b, f, groups)


def _draw_factor_panel(ax, boxes, tests, scenario, factor, ylabel=False):
    """Recreate every saved box, flier and Holm bracket; never estimate a box."""
    b = boxes[boxes.display_scenario.eq(scenario) & boxes.factor.eq(factor)].copy()
    t = tests[tests.display_scenario.eq(scenario) & tests.factor.eq(factor)].copy()
    levels = b[['level_order', 'level', 'level_label']].drop_duplicates().sort_values('level_order')
    count = len(levels)
    clips = sorted(b['clip'].unique())
    assert clips == list(range(1, 7 if scenario == 'LC' else 6))
    assert len(b) == count*len(clips) and len(t) == count*(count-1)//2*len(clips)
    assert levels.level_order.tolist() == list(range(1, count+1))
    offsets = (np.arange(count)-(count-1)/2)*(.70/count)
    width = .58/count
    colors = ([S.LATERAL[label] for label in levels.level_label]
              if factor == 'lateral_behaviour' else S.scenario_ramp(scenario, count))
    for r in b.itertuples():
        fliers = json.loads(r.fliers_json)
        assert len(fliers) == r.n_fliers
        stats = dict(med=r.median, q1=r.q1, q3=r.q3, whislo=r.whisker_low,
                     whishi=r.whisker_high, fliers=fliers)
        color = colors[r.level_order-1]
        ax.bxp([stats], positions=[r.clip+offsets[r.level_order-1]], widths=width,
               patch_artist=True, showfliers=True, manage_ticks=False,
               boxprops=dict(facecolor=color, edgecolor=color, linewidth=.65, alpha=.7),
               medianprops=dict(color=S.INK, linewidth=.8),
               whiskerprops=dict(color=color, linewidth=.65),
               capprops=dict(color=color, linewidth=.65),
               flierprops=dict(marker='o', markersize=.75, alpha=.16, markeredgewidth=0,
                              markerfacecolor=color, rasterized=False))
    comparisons = t[['reference_order', 'comparison_order']].drop_duplicates().sort_values(
        ['comparison_order', 'reference_order'])
    for ci, r in enumerate(comparisons.itertuples()):
        for row in t[t.reference_order.eq(r.reference_order) &
                     t.comparison_order.eq(r.comparison_order)].itertuples():
            x1 = row.clip + offsets[r.reference_order-1]
            x2 = row.clip + offsets[r.comparison_order-1]
            y = 10.45 + .83*ci
            ax.plot([x1, x1, x2, x2], [y-.10, y, y, y-.10], color=S.SLATE, lw=.4, clip_on=False)
            ax.text((x1+x2)/2, y+.03, row.significance, ha='center', va='bottom', fontsize=S.SMALL_SIZE)
    ax.set(xlim=(.45, max(clips)+.55), ylim=(.7, 15.8 if scenario == 'LC' else 13.2),
           xticks=clips, yticks=[1, 3, 5, 7, 9], xlabel='Clip (6-s segments)',
           ylabel='Participant mean risk (points)' if ylabel else '')
    units = {'design_speed': ' km/h', 'design_braking': ' m/s²', 'design_distance': ' m'}
    labels = [(str(r.level_label) + units.get(factor, '')).replace('-', '−')
              for r in levels.itertuples()]
    handles = [Patch(facecolor=c, alpha=.7, edgecolor=c, label=label)
               for c, label in zip(colors, labels)]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.015),
              ncol=2 if count == 4 else count, columnspacing=.7, handlelength=1.1,
              handletextpad=.35, borderaxespad=0, labelspacing=.35)
    assert ax.get_title() == ''
    return {'scenario': scenario, 'factor': factor, 'box_count': len(b),
            'n_participants_min': int(b.n_participants.min()),
            'n_participants_max': int(b.n_participants.max()),
            'fliers_displayed': int(b.n_fliers.sum()), 'paired_tests': len(t),
            'family_size': 195, 'significance_counts': t.significance.value_counts().to_dict()}


def _render_boxes(b, scenario):
    boxes = pd.read_csv(b.input('parameter_boxstats.csv'))
    tests = pd.read_csv(b.input('parameter_paired_tests.csv'))
    assert len(boxes) == 189 and len(tests) == 195 and tests.family_size.eq(195).all()
    assert not boxes.duplicated(['scenario', 'factor', 'level_order', 'clip']).any()
    assert not tests.row_key.duplicated().any()
    f = b.figure(90)
    groups = []
    for i, factor in enumerate(FACTORS[scenario]):
        ax = b.ax(f, 13+59*i, 17, 46, 62)
        detail = _draw_factor_panel(ax, boxes, tests, scenario, factor, ylabel=i == 0)
        groups.append(('abc'[i], [ax]))
        _panel(b, f, 'abc'[i], scenario + ' ' + factor,
               ['saved/parameter_boxstats.csv', 'saved/parameter_paired_tests.csv'],
               json.dumps(detail),
               ci='Descriptive IQR/observed 1.5-IQR whiskers; annotation Holm family=195; '
               'no confidence interval drawn.',
               transform=('Shared S.LATERAL hues identify the four nominal lateral-behaviour '
                          'categories, matching FigS7b and FigS8b, in saved display order; '
                          'colours imply no quantitative ordering.'
                          if factor == 'lateral_behaviour' else 'None'),
               n=f"{detail['n_participants_min']}–{detail['n_participants_max']}")
    _finish(b, f, groups)


def render_boxes_lc(b):
    _render_boxes(b, 'LC')


def render_boxes_svm(b):
    _render_boxes(b, 'SVM')


def render_boxes_hb(b):
    _render_boxes(b, 'HB')


def render_boxes_mb(b):
    _render_boxes(b, 'MB')

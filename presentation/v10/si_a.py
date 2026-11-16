"""Supplementary figures S2–S13, redrawn from the reviewed saved results.

Only presentation is performed here: no fitting, bootstrapping or new exclusions.
Panel letters and vector exports use the shared version-10 rendering contract.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter

from .. import style_v10 as S


SHORT = {
    'United Kingdom of Great Britain and Northern Ireland': 'United Kingdom',
    'United States of America': 'United States',
}
DISTANCE = {
    'LC': 'Neighbour merging distance (m)',
    'SVM': 'Ego merging distance (m)',
    'HB': 'Initial braking distance (m)',
    'MB': 'Merging distance (m)',
}
FIELDS = [
    'age', 'driving_exp_years', 'risk_person_block_balanced_mean',
    'trust_pre_overall', 'trust_pre_acc', 'trust_pre_lks',
    'accept_pre_delegate', 'accept_pre_monitor_raw', 'accept_pre_distract',
]
ATTITUDES = ['Overall trust', 'ACC trust', 'LKS trust', 'Delegation',
             'Supervision need', 'Non-driving activities']
# Nominal lateral colours come from S.LATERAL, shared with the box plots.
LATERAL_MARKERS = ['o', 's', '^', 'D']
LATERAL_STYLES = ['-', '--', '-.', ':']


def _factors(scenario):
    rest = [('lateral_behaviour', 'Lateral behaviour'), ('acc_style', 'ACC style')]
    if scenario != 'LC':
        rest = [('design_speed', 'Cruising speed (km/h)'),
                ('design_braking', 'Braking (m/s²)')]
    return [('design_distance', DISTANCE[scenario]), *rest]


def _record(builder, fig, letter, title, sources, detail, **kwargs):
    builder.heading(fig, letter, title)
    builder.panel(builder.current['id'], letter, title, sources, detail, **kwargs)


def _finish(builder, fig, groups):
    return builder.finish(fig, groups, label_position='below', label=bool(groups))


def _tag(ax, text, *, color=S.INK, loc='top'):
    ax.text(.04, .96 if loc == 'top' else .04, text, transform=ax.transAxes,
            ha='left', va='top' if loc == 'top' else 'bottom',
            fontsize=S.FONT_SIZE, color=color, linespacing=1.15)


def _level_label(label):
    return str(label).replace('-', '−')


def _profile(ax, q, scenario, factor):
    levels = q[['level_order', 'level_label']].drop_duplicates().sort_values('level_order')
    nominal = factor == 'lateral_behaviour'
    colors = ([S.LATERAL[label] for label in levels.level_label] if nominal
              else S.scenario_ramp(scenario, len(levels)))
    for k, ((order, label), color) in enumerate(zip(levels.itertuples(index=False, name=None), colors)):
        z = q[q.level_order == order].sort_values('clip')
        ax.fill_between(z['clip'], z.ci_low, z.ci_high, color=color, alpha=.17, lw=0)
        ax.plot(z['clip'], z['mean'], color=color,
                marker=LATERAL_MARKERS[k] if nominal else 'o', ms=2.6, lw=.85,
                ls=LATERAL_STYLES[k] if nominal else '-', label=_level_label(label))
    ax.set(xlim=(.8, 6.2 if scenario == 'LC' else 5.2), ylim=(1, 8),
           yticks=[1, 3, 5, 7], xticks=range(1, 7 if scenario == 'LC' else 6))


def render_demographics(builder):
    fig = builder.figure(61)
    demographic_color = S.FAMILY['Demographics']
    p = pd.read_parquet(builder.data / 'participants.parquet')
    dem = builder.table('d2_demographics').set_index('variable')
    groups = []
    for j, (field, label) in enumerate([
            ('age', 'Age (years)'), ('driving_exp_years', 'Driving experience (years)')]):
        ax = builder.ax(fig, 14 + 59 * j, 14, 44, 42)
        bins = np.arange(17.5, 75, 3) if field == 'age' else np.arange(-.5, 58, 3)
        counts, _, _ = ax.hist(p[field].dropna(), bins=bins,
                               facecolor=to_rgba(demographic_color, .35),
                               edgecolor=demographic_color, lw=.45)
        assert int(counts.sum()) == int(dem.loc[field, 'n'])
        ax.axvline(dem.loc[field, 'median'], color=S.INK, lw=.8, ls='--')
        ax.set(xlabel=label, ylabel='Participants (n)', xlim=(bins[0], bins[-1]))
        upper = np.ceil(counts.max() / 200) * 200
        ax.set(ylim=(0, upper), yticks=np.arange(0, upper + 1, 200))
        ax.set_xticks([20, 40, 60] if field == 'age' else [0, 20, 40])
        ax.text(.97, .96, f"n = {int(dem.loc[field, 'n']):,}\nMedian = {dem.loc[field, 'median']:.0f}",
                transform=ax.transAxes, ha='right', va='top', fontsize=S.FONT_SIZE)
        letter = 'ab'[j]
        _record(builder, fig, letter, label + ' distribution',
                ['data/participants.parquet', 'tables/d2_demographics.csv'],
                'Original completed/licensed participant sample; no age/experience exclusions. Saved median shown.',
                transform='Original histogram edges reused; one participant per observation. '
                'Uniform Demographics-family hue with a light fill and full-colour edges; '
                'the ink dashed line marks the saved median.',
                n=int(dem.loc[field, 'n']))
        groups.append((letter, [ax]))
    ax = builder.ax(fig, 148, 14, 28, 42)
    g = builder.table('d2_gender_risk_descriptive')
    assert len(g) == 3
    ax.errorbar(g.risk_mean, range(3),
                xerr=[g.risk_mean - g.ci_low, g.ci_high - g.risk_mean],
                fmt='o', ms=3, color=demographic_color, capsize=1.4, lw=.7)
    ax.set_yticks(range(3), [f'{r.gender}\n(n = {r.n:,})' for r in g.itertuples()])
    ax.set(ylim=(2.5, -.5), xlim=(2.4, 3.7), xticks=[2.5, 3, 3.5],
           xlabel='Mean risk (points)')
    ax.tick_params(axis='y', length=0, labelsize=S.FONT_SIZE)
    S.despine(ax, left=False)
    _record(builder, fig, 'c', 'Risk by reported gender', ['tables/d2_gender_risk_descriptive.csv'],
            'Participant scenario-balanced risk; unadjusted; not-reported group retained.',
            transform='All gender estimates and intervals use the Demographics-family colour; '
            'colour does not distinguish gender categories.',
            ci='Pointwise 95% participant bootstrap, 1000 draws.')
    groups.append(('c', [ax]))
    _finish(builder, fig, groups)


def render_spearman(builder):
    from matplotlib.transforms import ScaledTranslation

    fig = builder.figure(94, 115)
    cor = builder.table('d2_spearman_associations')
    assert len(cor) == 36
    mat = np.eye(9)
    pairs = set()
    for r in cor.itertuples():
        i, j = FIELDS.index(r.variable_a), FIELDS.index(r.variable_b)
        assert i != j
        pairs.add(tuple(sorted((i, j))))
        mat[i, j] = mat[j, i] = r.rho
    assert len(pairs) == 36
    z = np.ma.array(mat[1:, :8], mask=np.triu(np.ones((8, 8), bool), 1))
    # Slightly wider cells preserve horizontal label clearance at full type size.
    ax = builder.ax(fig, 15.5, 9, 96, 82)
    mesh = ax.pcolormesh(np.arange(9) - .5, np.arange(9) - .5, z,
                         cmap=S.DIVERGING, vmin=-1, vmax=1, rasterized=False)
    for i in range(8):
        for j in range(i + 1):
            ax.text(j, i, _level_label(f'{mat[i + 1, j]:.2f}'.replace('-0.00', '0.00')),
                    ha='center', va='center', fontsize=S.SMALL_SIZE,
                    color='white' if abs(mat[i + 1, j]) > .6 else S.INK)
    ylabels = ['Driving\nexperience', 'Mean risk', 'Overall trust', 'ACC trust',
               'LKS trust', 'Delegation', 'Supervision\nneed', 'Non-driving\nactivities']
    xlabels = ['Age', 'Driving\nexperience', 'Mean\nrisk', 'Overall\ntrust',
               'ACC\ntrust', 'LKS\ntrust', 'Delegation', 'Supervision\nneed']
    ax.set(ylim=(7.5, -.5), xticks=range(8), xticklabels=xlabels,
           yticks=range(8), yticklabels=ylabels)
    ax.tick_params(length=0, pad=2, labelsize=S.FONT_SIZE, axis='both')
    S.despine(ax, left=False, bottom=False)
    # Optical spacing for the adjacent long labels; cell centres stay fixed.
    for label, dx_mm in zip(ax.get_xticklabels()[-2:], [-.6, .6]):
        label.set_transform(label.get_transform() +
                            ScaledTranslation(dx_mm / 25.4, 0, fig.dpi_scale_trans))
    cax = builder.ax(fig, 78, 74, 28, 2.2)
    cb = S.colorbar(fig, mesh, cax, 'Spearman ρ', orientation='horizontal', ticks=[-1, 0, 1])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: _level_label(f'{value:g}')))
    _record(builder, fig, '', 'Participant-level associations', ['tables/d2_spearman_associations.csv'],
            'Saved Spearman correlations for 36 unique off-diagonal pairs; self-correlations omitted. '
            'Risk is participant scenario-balanced mean. Exact n/p/BH q remain in source.',
            transform='Strict off-diagonal triangle compacted to eight rows by eight columns; all 36 original '
            'saved pairwise rho values retained. No significance marks. Rounded negative-zero labels are '
            'displayed as 0.00; saved rho and colour values are unchanged.')
    _finish(builder, fig, [])


def render_coverage(builder):
    fig = builder.figure(63)
    d = builder.table('a2_position_means')
    assert len(d) == 21
    ax = builder.ax(fig, 16, 18, 160, 41)
    ticks, labels = [], []
    cursor = 0
    for internal, scenario in S.SCENARIO_KEYS.items():
        q = d[d.scenario == internal].sort_values('position')
        assert len(q) == (6 if scenario == 'LC' else 5)
        positions = np.arange(len(q)) + cursor
        ax.bar(positions, q.n_participants, color=S.SCENARIO[scenario], width=.74)
        for x, n in zip(positions, q.n_participants):
            ax.text(x, n + 45, str(n), ha='center', va='bottom', fontsize=S.SMALL_SIZE)
        ax.text(positions.mean(), -.13, scenario, transform=ax.get_xaxis_transform(),
                ha='center', va='top', color=S.SCENARIO[scenario], fontsize=S.FONT_SIZE)
        ticks.extend(positions)
        labels.extend(q.position.astype(int))
        cursor += len(q) + .85
    ax.set(xticks=ticks, xticklabels=labels, ylim=(0, 2480), yticks=[0, 1000, 2000],
           ylabel='Participants with a valid rating (n)', xlabel='Clip (6-s segments)',
           xlim=(-.7, ticks[-1] + .7))
    ax.xaxis.labelpad = 14
    _record(builder, fig, '', 'Valid participants by clip position', ['tables/a2_position_means.csv'],
            'Twenty-one saved n counts: participants with at least one valid assigned-event rating at each '
            'scenario/clip position. Risk zero only means the slider was not moved; pre/post zero is valid.',
            transform='Bar colour identifies scenario; clip position is encoded only by horizontal position.',
            n=f'source n ranges from {int(d.n_participants.min())} to {int(d.n_participants.max())} across 21 positions')
    _finish(builder, fig, [])


def render_nonoperation(builder):
    fig = builder.figure(129, 120)
    c = builder.table('d2_country_coverage')
    assert len(c) == 29
    rate = 100 * c.n_zero_no_operation / (c.n_valid_risk_ratings + c.n_zero_no_operation)
    ax = builder.ax(fig, 36, 12, 78, 112)
    ax.hlines(range(29), 0, rate, color=S.SLATE, lw=.8, alpha=.7)
    n = c.n_completed_licensed.to_numpy()
    fills = np.where(n >= 30, S.SAMPLE['large'],
                     np.where(n > 1, S.SAMPLE['small'], S.SAMPLE['single']))
    edges = np.where(n == 1, S.SAMPLE['single_edge'], fills)
    ax.scatter(rate, range(29), facecolors=fills, edgecolors=edges,
               linewidths=.6, s=9, zorder=3)
    ax.set_yticks(range(29), [f'{SHORT.get(r.country, r.country)}  {r.n_completed_licensed}'
                             for r in c.itertuples()])
    ax.set(ylim=(28.6, -.7), xlim=(-.15, 10.5), xticks=[0, 2, 4, 6, 8, 10],
           xlabel='Slider not moved (% of rating opportunities)')
    ax.tick_params(axis='y', length=0)
    S.despine(ax, left=False)
    for i, val in enumerate(rate):
        ax.text(val + .13, i, f'{val:.2f}%', va='center', fontsize=S.FONT_SIZE)
    handles = [
        Line2D([], [], ls='', marker='o', ms=3, mfc=S.SAMPLE['large'],
               mec=S.SAMPLE['large'], mew=.6, label='n ≥ 30'),
        Line2D([], [], ls='', marker='o', ms=3, mfc=S.SAMPLE['small'],
               mec=S.SAMPLE['small'], mew=.6, label='2 ≤ n < 30'),
        Line2D([], [], ls='', marker='o', ms=3, mfc=S.SAMPLE['single'],
               mec=S.SAMPLE['single_edge'], mew=.6, label='n = 1'),
    ]
    ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(.98, .98),
              handletextpad=.45, labelspacing=.45, borderaxespad=0)
    _record(builder, fig, '', 'Slider-not-moved fractions by country', ['tables/d2_country_coverage.csv'],
            'Numerator: n_zero_no_operation; denominator: n_valid_risk_ratings + n_zero_no_operation, '
            'within each of all 29 countries. Labels include participant n. Repeated risk responses, '
            'not independent people; pre/post zeros excluded from this calculation.',
            transform='100 × saved zero count / saved (valid + zero) counts; equal-size dots, line from zero to each fraction. '
            'Marker fills identify country participant counts: plum for n ≥ 30, light plum for 2 ≤ n < 30, '
            'and hollow with a plum outline for n = 1. These sample-size groups are descriptive only.')
    _finish(builder, fig, [])


def render_event_completeness(builder):
    fig = builder.figure(111)
    d = builder.table('d2_event_window_completeness')
    groups = []
    for i, (internal, scenario) in enumerate(S.SCENARIO_KEYS.items()):
        letter = 'abcd'[i]
        ax = builder.ax(fig, 17 + (i % 2) * 89, 70 - (i // 2) * 54, 69, 37)
        q = d[d.scenario == internal].sort_values('n_valid_windows')
        assert q.n_events.sum() == 8656
        ax.bar(q.n_valid_windows, q.n_events, color=S.SCENARIO[scenario], width=.66)
        ax.set_yscale('log')
        ax.set(xlabel='Valid clips in an assigned event', ylabel='Event sequences (n; log scale)',
               ylim=(1, 18000), xticks=range(0, 7 if scenario == 'LC' else 6),
               yticks=[1, 10, 100, 1000, 10000])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))
        ax.minorticks_off()
        for r in q.itertuples():
            ax.text(r.n_valid_windows, r.n_events * 1.2, str(r.n_events),
                    ha='center', va='bottom', fontsize=S.FONT_SIZE)
        _tag(ax, scenario, color=S.SCENARIO[scenario])
        _record(builder, fig, letter, scenario + ' event completeness', ['tables/d2_event_window_completeness.csv'],
                'Counts of assigned participant–event sequences by number of valid clips; each scenario has '
                '8656 assigned sequences. LC has six administered clips; the other scenarios have five. '
                'Zero here means no valid clip in that assigned event.',
                transform='Logarithmic count axis is labelled; no zeros are plotted as risk scores. '
                'All bars in a panel use its scenario colour; valid-clip count is encoded by horizontal position.')
        groups.append((letter, [ax]))
    _finish(builder, fig, groups)


def render_parameter_profiles(builder):
    fig = builder.figure(186)
    d = pd.read_csv(builder.input('controlled_parameter_clip_profiles.csv'))
    d = d[d.analysis_variant == 'assigned_design_primary']
    assert len(d) == 189
    assert d.ci_low.min() > 1 and d.ci_high.max() < 8
    groups, inventories = [], []
    shown = 0
    for row, (internal, scenario) in enumerate(S.SCENARIO_KEYS.items()):
        for column, (factor, title) in enumerate(_factors(scenario)):
            letter = 'abcdefghijkl'[row * 3 + column]
            ax = builder.ax(fig, 14 + 59 * column, 148 - 45 * row, 46, 31)
            q = d[(d.scenario == internal) & (d.factor == factor)].sort_values(['level_order', 'clip'])
            assert not q.empty and q.display_scenario.eq(scenario).all()
            shown += len(q)
            _profile(ax, q, scenario, factor)
            ax.set_xlabel('Clip (6-s segments)')
            if column == 0:
                ax.set_ylabel('Mean risk (points)')
            tag = title.replace(' merging ', ' merging\n').replace(' braking distance', ' braking\ndistance')
            tag = tag.replace('Merging distance', 'Merging\ndistance')
            _tag(ax, tag)
            ax.text(.97, .96, scenario, ha='right', va='top', transform=ax.transAxes,
                    color=S.SCENARIO[scenario], fontsize=S.FONT_SIZE)
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.0),
                      ncol=2 if factor == 'lateral_behaviour' else 3,
                      fontsize=S.FONT_SIZE, handlelength=1.4, columnspacing=.7,
                      handletextpad=.35, borderaxespad=0, borderpad=0, labelspacing=.35)
            _record(builder, fig, letter, f'{scenario}: {title}', ['saved/controlled_parameter_clip_profiles.csv'],
                    f'Assigned-design primary subset only; display scenario {scenario}; factor {factor}. '
                    'Available event ratings are averaged within participant, factor level and clip before '
                    'equal weighting of contributing people. Groups can share participants and other design '
                    'factors are marginalised; all reviewed levels are displayed.',
                    ci='Saved pointwise 95% participant-bootstrap mean intervals, 2000 draws. '
                    'Shaded intervals are not sample SD and not simultaneous intervals.',
                    transform=('Nominal lateral behaviours use dark slate, sky blue, pink and violet '
                               'in saved level order, with distinct markers and line styles; no ordering '
                               'is implied by colour.' if factor == 'lateral_behaviour' else 'None'),
                    n=f'varies from {int(q.n_participants.min())} to {int(q.n_participants.max())}')
            inventories.append((letter, scenario, factor, len(q)))
            groups.append((letter, [ax]))
    assert shown == 189 and len(inventories) == 12
    _finish(builder, fig, groups)


def _render_adjusted(builder, scenario):
    fig = builder.figure(74)
    d = pd.read_csv(builder.input('controlled_parameter_adjusted_sensitivity.csv'))
    d = d[(d.analysis_variant == 'assigned_design_primary') & (d.display_scenario == scenario)]
    assert d.status.eq('estimated').all()
    seen, groups = 0, []
    for j, (factor, title) in enumerate(_factors(scenario)):
        q = d[d.factor == factor]
        ax = builder.ax(fig, 15 + 59 * j, 16, 45, 42)
        seen += len(q)
        S.zero_line(ax, axis='y')
        comparisons = q[['comparison_level', 'comparison_label', 'reference_label']].drop_duplicates()
        assert comparisons.reference_label.nunique() == 1
        assert not comparisons.comparison_label.eq(comparisons.reference_label).any()
        # Nominal contrasts share the S7 label-keyed palette. Ordered factors
        # include the omitted reference when constructing their scenario ramp.
        nominal = factor == 'lateral_behaviour'
        colors = ([S.LATERAL[label] for label in comparisons.comparison_label] if nominal
                  else S.scenario_ramp(scenario, len(comparisons) + 1)[1:])
        handles = []
        for k, (level, comparison, reference) in enumerate(comparisons.itertuples(index=False, name=None)):
            z = q[q.comparison_level == level].sort_values('clip')
            label = _level_label(f'{comparison} vs {reference}')
            style, marker = LATERAL_STYLES[k], LATERAL_MARKERS[k]
            color = colors[k]
            ax.errorbar(z['clip'], z.estimate,
                        yerr=[z.estimate - z.ci_low, z.ci_high - z.estimate], fmt='none',
                        ecolor=color, elinewidth=.7, capsize=1.2, capthick=.7, zorder=2)
            ax.plot(z['clip'], z.estimate, color=color, ls=style, lw=.8, zorder=3)
            ax.scatter(z['clip'], z.estimate, color=color,
                       marker=marker, s=10, edgecolors='white', linewidths=.3, zorder=4)
            handles.append(Line2D([], [], color=color, ls=style, marker=marker, ms=2.8,
                                  markeredgecolor='white', markeredgewidth=.3, lw=.8, label=label))
        ax.set(xlabel='Clip (6-s segments)', xlim=(.8, 6.2 if scenario == 'LC' else 5.2),
               xticks=range(1, 7 if scenario == 'LC' else 6), ylim=(-4.1, 1.8), yticks=[-4, -2, 0])
        if j == 0:
            ax.set_ylabel('Adjusted risk difference (points)')
        _tag(ax, title.replace(' merging ', ' merging\n').replace(' braking distance', ' braking\ndistance'))
        ax.text(.97, .96, scenario, ha='right', va='top', transform=ax.transAxes,
                color=S.SCENARIO[scenario], fontsize=S.FONT_SIZE)
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.04), ncol=1,
                  fontsize=S.FONT_SIZE, handlelength=1.8, handletextpad=.4,
                  borderaxespad=0, labelspacing=.3)
        letter = 'abc'[j]
        _record(builder, fig, letter, scenario + ' adjusted ' + title,
                ['saved/controlled_parameter_adjusted_sensitivity.csv'],
                'Assigned-design primary subset; all non-reference categorical factor coefficients from the '
                'saved additive weighted participant fixed-effects model at each clip. Curves are comparison '
                'minus reference; both levels are printed in the legend. Other included design factors are '
                'adjusted; this is a sensitivity analysis, not a causal estimate.',
                ci='Saved pointwise 95% participant-bootstrap coefficient intervals, 2000 valid draws; '
                'no new fitting or resampling.',
                transform=('Saved pointwise intervals shown as capped vertical bars. Lines, marker faces and '
                           'intervals use the comparison behaviour colour from the nominal palette in FigS7b; '
                           'distinct line styles and marker shapes identify comparisons. The reference '
                           'coefficient is not plotted; colour does not imply an ordering.' if nominal else
                           'Saved pointwise intervals shown as capped vertical bars. Lines, marker faces and '
                           'intervals use the comparison level colour from the full factor-level scenario ramp in FigS7; '
                           'distinct line styles and marker shapes identify comparisons. The reference level is included '
                           'when constructing the ramp but its coefficient is not plotted.'),
                n='clip-specific, given in source')
        groups.append((letter, [ax]))
    assert seen == len(d) and len(d) == (36 if scenario == 'LC' else 30)
    _finish(builder, fig, groups)


def render_adjusted_lc(builder):
    _render_adjusted(builder, 'LC')


def render_adjusted_svm(builder):
    _render_adjusted(builder, 'SVM')


def render_adjusted_hb(builder):
    _render_adjusted(builder, 'HB')


def render_adjusted_mb(builder):
    _render_adjusted(builder, 'MB')


def render_lc_distance(builder):
    fig = builder.figure(68)
    d = pd.read_csv(builder.input('controlled_parameter_clip_profiles.csv'))
    d = d[(d.display_scenario == 'LC') & (d.factor == 'design_distance')]
    assert len(d) == 24
    groups = []
    for j, (variant, title) in enumerate([
            ('assigned_design_primary', 'Assigned design'),
            ('lc_exclude_distance_conflicts', 'Events 19–24 excluded')]):
        q = d[d.analysis_variant == variant]
        assert len(q) == 12
        ax = builder.ax(fig, 14 + 89 * j, 14, 73, 44)
        _profile(ax, q, 'LC', 'design_distance')
        ax.set(xlabel='Clip (6-s segments)', ylabel='Mean risk (points)')
        _tag(ax, 'LC, ' + title.lower())
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.03), ncol=2,
                  fontsize=S.FONT_SIZE, handlelength=1.5, borderaxespad=0)
        letter = 'ab'[j]
        _record(builder, fig, letter, 'LC neighbour merging distance: ' + title,
                ['saved/controlled_parameter_clip_profiles.csv'],
                'Saved ' + variant + ' distance profiles; levels 5 m and 15 m. The diagnostic excludes '
                'physically inconsistent distance events and changes the observed event/support population. '
                'Neither relabels the excluded events nor reassigns their risk scores.',
                ci='Saved pointwise 95% participant-bootstrap mean intervals, 2000 draws.',
                n=f'varies from {int(q.n_participants.min())} to {int(q.n_participants.max())}')
        groups.append((letter, [ax]))
    _finish(builder, fig, groups)


def render_country_rmse(builder):
    fig = builder.figure(137)
    d = builder.table('m2_country_holdout_performance')
    coverage = builder.table('d2_country_coverage')
    models = ['Training event/block mean', 'Training mean', 'Ridge', 'LightGBM',
              'Ridge identity only', 'LightGBM identity only']
    wide = d.pivot(index='country', columns='model', values='rmse').reindex(
        index=coverage.country.tolist(), columns=models)
    assert wide.shape == (29, 6) and not wide.isna().any().any()
    ax = builder.ax(fig, 36, 10, 125, 122)
    mesh = ax.pcolormesh(np.arange(7) - .5, np.arange(30) - .5, wide.to_numpy(),
                         cmap=S.SEQUENTIAL, vmin=0, rasterized=False)
    for i in range(29):
        for j in range(6):
            ax.text(j, i, f'{wide.iloc[i, j]:.2f}', ha='center', va='center',
                    fontsize=S.FONT_SIZE,
                    color='white' if wide.iloc[i, j] > .6 * wide.to_numpy().max() else S.INK)
    ax.set_ylim(28.5, -.5)
    ax.set_yticks(range(29), [f'{SHORT.get(r.country, r.country)}  {r.n_completed_licensed}'
                             for r in coverage.itertuples()])
    ax.set_xticks(range(6), ['Event/scenario\nmean', 'Grand\nmean', 'Ridge', 'LightGBM',
                            'Ridge\nidentity only', 'LightGBM\nidentity only'])
    ax.tick_params(length=0, pad=3)
    S.despine(ax, left=False, bottom=False)
    cax = builder.ax(fig, 165, 10, 2.2, 122)
    cb = S.colorbar(fig, mesh, cax, ticks=[0, 1, 2, 3])
    cb.set_label('RMSE (risk points)', fontsize=S.LABEL_SIZE, labelpad=3)
    _record(builder, fig, '', 'Country-held-out RMSE by model',
            ['tables/m2_country_holdout_performance.csv', 'tables/d2_country_coverage.csv'],
            'All six saved models and all 29 countries; numeric cells show RMSE in risk-score points rounded '
            'to two decimals. Country labels include participant n. No country-specific confidence '
            'intervals; small-country point estimates can be unstable.',
            transform='Fixed saved RMSE table; no weighting change, fitting or uncertainty calculation.')
    _finish(builder, fig, [])

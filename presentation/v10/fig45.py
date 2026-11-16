"""Prediction, attribution and supported input changes for main Figures 4–5.

All estimates are read from the reviewed saved results.  The only display
calculations are deterministic beeswarm spacing, hexagon counts and colour
normalisation.  No model fitting, resampling or new eligibility rule occurs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FuncFormatter
from matplotlib.transforms import Bbox

from .. import style_v10 as S
from ..figures import NUMERIC, LABELS as ORIGINAL_LABELS, PROTOCOLS


LABELS = {**ORIGINAL_LABELS, 'km_12m': 'Past-year driving distance'}
FAMILIES = {
    'Questionnaire identity': 'Stimulus identity',
    'Reported country': 'Reported country',
    'Initial trust': 'Initial trust',
    'Initial acceptance items': 'Initial acceptance',
    'Automation experience': 'Automation use',
    'Demographics and experience': 'Demographics',
    'Driving history and habits': 'Driving habits',
}
TARGETS = ['New participants', 'Held-out country', 'New events',
           'New participants\n+ new events']
MODELS = [('Training event/block mean', 'Reference', 'reference'),
          ('Ridge', 'Ridge', 'ridge'), ('LightGBM', 'LightGBM', 'lightgbm')]
ATTITUDES = ['trust_pre_overall', 'trust_pre_acc', 'trust_pre_lks',
             'accept_pre_delegate', 'accept_pre_monitor_raw', 'accept_pre_distract']


def _panel(builder, figure_id, letter, title, sources, detail, **kw):
    builder.heading(builder._fig45_current, letter, title)
    builder.panel(figure_id, letter, title, sources, detail, **kw)


def _clean_ticks(ax):
    """Use fixed in-range ticks; the shared save audit checks every text artist."""
    for axis, lim in [(ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())]:
        lo, hi = sorted(lim)
        axis.set_ticks([v for v in axis.get_majorticklocs() if lo <= v <= hi])


def _legend(ax, handles, **kw):
    return ax.legend(handles=handles, frameon=False, borderpad=0,
                     handletextpad=.4, columnspacing=.8, **kw)


class _PanelBounds:
    """Non-drawing layout bounds; letters still come from style_v10."""

    def __init__(self, fig, bounds_mm):
        self.fig = fig
        self.bounds_mm = bounds_mm

    def get_tightbbox(self, renderer):
        return Bbox.from_extents(*(self.bounds_mm * self.fig.dpi / 25.4))


def _finish_grid(builder, fig, groups, columns, rows):
    """Align allocated panel edges without moving or redrawing any letters.

    Real artists remain in each export group. Small blank margins extend the
    tight bounds to the common column edge and row top, so the shared finish
    routine labels and crops the same explicit panel grid.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = {letter: S._bbox_mm(fig, artists, renderer) for letter, artists in groups}
    aligned = {letter: box.copy() for letter, box in bounds.items()}
    for column in columns:
        left = min(bounds[letter][0] for letter in column)
        for letter in column:
            aligned[letter][0] = left
    for row in rows:
        top = max(bounds[letter][3] for letter in row)
        for letter in row:
            aligned[letter][3] = top
    # Padding must never let a standalone crop include another panel.
    for i, (letter, box) in enumerate(aligned.items()):
        for other, other_box in list(aligned.items())[i+1:]:
            overlap_x = min(box[2], other_box[2]) - max(box[0], other_box[0])
            overlap_y = min(box[3], other_box[3]) - max(box[1], other_box[1])
            assert overlap_x <= 0 or overlap_y <= 0, (letter, other)
    for letter, artists in groups:
        artists.append(_PanelBounds(fig, aligned[letter]))
    builder.finish(fig, groups)
    letters = {text.get_text(): text.get_position() for text in fig._panel_letters}
    for column in columns:
        assert np.ptp([letters[letter][0] for letter in column]) < 1e-10
    for row in rows:
        assert np.ptp([letters[letter][1] for letter in row]) < 1e-10


def render_fig4(builder):
    """Generalisation and held-out attribution; 180 × 153 mm, eight panels."""
    f = builder.figure(153)
    builder._fig45_current = f
    groups = []

    # a–b: identical row centres make the generalisation targets common to both.
    perf = builder.table('m2_performance')
    ax = builder.ax(f, 22, 115, 47, 30)
    for j, (model, label, token) in enumerate(MODELS):
        q = perf[perf.model.eq(model)].set_index('protocol').reindex(PROTOCOLS)
        assert len(q) == 4 and q['n'].eq(34566).all()
        yy = np.arange(4) + (j - 1) * .23
        ax.barh(yy, q.r2, height=.20, color=S.MODEL[token],
                edgecolor=S.SLATE, linewidth=.25, zorder=2)
        ax.errorbar(q.r2, yy, xerr=[q.r2-q.r2_ci_low, q.r2_ci_high-q.r2],
                    fmt='none', color=S.INK, elinewidth=.65, capsize=.8, zorder=3)
    S.zero_line(ax)
    ax.set(yticks=np.arange(4), yticklabels=TARGETS, ylim=(3.6, -.6),
           xlim=(0, .27), xticks=[0, .1, .2], xlabel='Out-of-fold R²')
    ax.tick_params(axis='y', length=0, pad=3)
    S.despine(ax, left=False)
    legend = _legend(ax, [Patch(facecolor=S.MODEL[t], edgecolor=S.SLATE, linewidth=.25,
                               label=l) for _, l, t in MODELS],
                     loc='lower left', bbox_to_anchor=(0, .99), ncol=3)
    groups.append(('a', [ax, legend]))
    _panel(builder, 4, 'a', 'Generalisation targets', ['tables/m2_performance.csv'],
           'Three saved full-model/reference R² results in four protocols; 34566 valid '
           'event means per model and protocol. Horizontal bars encode fixed R², not '
           'participant counts. Targets are shared row-for-row with panel b. Reference '
           'is the saved training event/scenario mean. Model colours are light '
           'grey (reference), golden (Ridge) and violet (LightGBM).',
           ci='Pointwise 95% participant-cluster bootstrap, 1000 fixed-OOF draws.')

    increments = builder.table('m2_person_increment')
    ax = builder.ax(f, 76, 115, 32, 30)
    for j, (model, token) in enumerate([('Ridge', 'ridge'), ('LightGBM', 'lightgbm')]):
        q = increments[increments.model.eq(model)].set_index('protocol').reindex(PROTOCOLS)
        assert len(q) == 4 and q.increment_r2.notna().all()
        yy = np.arange(4) + (j-.5)*.28
        ax.barh(yy, q.increment_r2, height=.24, color=S.MODEL[token],
                edgecolor=S.SLATE, linewidth=.25, zorder=2)
        ax.errorbar(q.increment_r2, yy,
                    xerr=[q.increment_r2-q.person_increment_r2_ci_low,
                          q.person_increment_r2_ci_high-q.increment_r2],
                    fmt='none', color=S.INK, elinewidth=.65, capsize=.8, zorder=3)
    S.zero_line(ax)
    ax.set(ylim=(3.6, -.6), yticks=[], xlim=(-.02, .15), xticks=[0, .05, .10, .15],
           xlabel='Added R²')
    S.despine(ax, left=False)
    groups.append(('b', [ax]))
    _panel(builder, 4, 'b', 'Matched personal-attribute increments',
           ['tables/m2_person_increment.csv'],
           'Full-attribute versus identity-only, same algorithm and splits; eight '
           'saved comparisons. Bars originate at zero. Generalisation targets and '
           'model colours are shared with panel a.',
           ci='Pointwise 95% paired participant-cluster bootstrap, 1000 fixed-OOF draws.')

    # c is also the categorical family-colour key for the attributes in d.
    mag = builder.table('m2_shap_family_importance').sort_values('mean_abs_grouped_shap')
    assert len(mag) == 7
    ax = builder.ax(f, 134.5, 115, 42.5, 30)
    cols = [S.FAMILY[FAMILIES[family]] for family in mag.family]
    ax.barh(np.arange(len(mag)), mag.mean_abs_grouped_shap, height=.66, color=cols)
    ax.set(yticks=np.arange(len(mag)), yticklabels=[FAMILIES[x] for x in mag.family],
           xlim=(0, .65), xticks=[0, .3, .6], xlabel='Mean |family SHAP|\n(risk points)')
    ax.tick_params(axis='y', length=0, pad=2)
    S.despine(ax, left=False)
    groups.append(('c', [ax]))
    _panel(builder, 4, 'c', 'Global family magnitude', ['tables/m2_shap_family_importance.csv'],
           'Mean absolute signed family sum across all held-out event rows. Seven '
           'families sorted by the saved magnitude. Distinct hues identify '
           'families and provide the colour key for panel d; colour does not encode rank.')

    imp = builder.table('m2_shap_global_importance')
    personal = imp[~imp.feature.isin(['scenario', 'event_key', 'country'])].head(14).iloc[::-1]
    assert len(personal) == 14
    ax = builder.ax(f, 31.5, 57, 75.5, 44)
    # The saved family column agrees with analysis/model_shap.feature_family;
    # use it directly without importing the model-fitting analysis module.
    cols = [S.FAMILY[FAMILIES[family]] for family in personal.family]
    ax.barh(np.arange(len(personal)), personal.mean_abs_shap, height=.58, color=cols)
    ax.set(yticks=np.arange(len(personal)), yticklabels=[LABELS[x] for x in personal.feature],
           xlim=(0, .10), xticks=[0, .04, .08], xlabel='Mean |SHAP| (risk points)')
    ax.tick_params(axis='y', length=0, pad=2)
    S.despine(ax, left=False)
    groups.append(('d', [ax]))
    _panel(builder, 4, 'd', 'Personal-attribute attribution',
           ['tables/m2_shap_global_importance.csv'],
           'Top 14 saved personal-feature mean absolute SHAP values; stimulus and '
           'country excluded from panel. 34566 OOF events. Saved ranking retained. '
           'Attribute colours identify their saved input family, as in panel c; '
           'the saved family mapping agrees with analysis/model_shap.feature_family.')

    sv = pd.read_parquet(builder.source/'prediction/m2_oof_shap.parquet')
    sample = sv.sample(min(6000, len(sv)), random_state=20261001)
    assert len(sample) == 6000
    n_people = int(sample.participant_id.nunique())
    order = sorted(NUMERIC, key=lambda x: sample[f'shap__{x}'].abs().mean())
    ax = builder.ax(f, 138, 57, 39, 40)
    rng = np.random.default_rng(20261002)
    for yi, feature in enumerate(order):
        x = sample[f'shap__{feature}'].to_numpy()
        values = sample[f'value__{feature}'].to_numpy(float)
        bins = np.round((x-x.min())/max(np.ptp(x), 1e-12)*100).astype(int)
        offsets = np.zeros(len(x))
        for bin_id in np.unique(bins):
            ids = np.flatnonzero(bins == bin_id)
            rng.shuffle(ids)
            seq = np.arange(len(ids))
            offsets[ids] = np.where(seq % 2 == 0, seq/2, -(seq+1)/2)
        offsets *= .32/max(abs(offsets).max(), 1)
        lo, hi = np.nanpercentile(values, [5, 95])
        values_scaled = np.clip((values-lo)/max(hi-lo, 1e-12), 0, 1)
        ax.scatter(x, yi+offsets, c=values_scaled, cmap=S.DIVERGING, vmin=0, vmax=1,
                   s=.8, alpha=.7, lw=0, rasterized=False)
    S.zero_line(ax)
    ax.set(yticks=np.arange(8), yticklabels=[LABELS[x] for x in order],
           ylim=(-.6, 7.6), xlabel='SHAP contribution (risk points)')
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.tick_params(axis='y', length=0, pad=2)
    S.despine(ax, left=False)
    _clean_ticks(ax)
    cax = builder.ax(f, 150, 99, 25, 1.4)
    cb = S.colorbar(f, ScalarMappable(norm=Normalize(0, 1), cmap=S.DIVERGING),
                    cax, orientation='horizontal', ticks=[0, 1])
    cb.ax.set_xticklabels(['Low', 'High'])
    cb.ax.xaxis.set_ticks_position('top')
    cb.ax.tick_params(length=0, pad=1)
    value_label = ax.text(-.54, 1.055, 'Feature value', transform=ax.transAxes,
                         va='bottom', ha='left', fontsize=S.FONT_SIZE)
    groups.append(('e', [ax, cax, value_label]))
    _panel(builder, 4, 'e', 'Held-out SHAP distribution', ['prediction/m2_oof_shap.parquet'],
           'Fixed original 6000-row OOF display sample; eight numeric attributes. '
           'Navy indicates low and vermilion high feature values.',
           transform='Deterministic vertical collision spacing only; feature colours '
           'clipped to display 5th/95th percentiles.', n=n_people)

    # f–g retain every hexagon and source extent, with a common logarithmic scale.
    hexes = []
    for letter, feature, xpos, plot_width, xlabel in [
            ('f', 'age', 13, 43, 'Age (years)'),
            ('g', 'driving_exp_years', 81.8, 30, 'Driving experience (years)')]:
        ax = builder.ax(f, xpos, 12, plot_width, 29)
        xx = sample[f'value__{feature}'].to_numpy(float)
        yy = sample[f'shap__{feature}'].to_numpy(float)
        assert np.isfinite(xx).all() and np.isfinite(yy).all()
        xmin, xmax, ymin, ymax = xx.min(), xx.max(), yy.min(), yy.max()
        hx = ax.hexbin(xx, yy, gridsize=22, mincnt=1,
                      extent=(xmin, xmax, ymin, ymax), cmap=S.SEQUENTIAL,
                      norm=LogNorm(), linewidths=0, rasterized=False)
        assert int(hx.get_array().sum()) == 6000
        counts_name = 'shap_'+('age' if feature == 'age' else 'experience')+'_hexbin_counts.csv'
        saved_counts = pd.read_csv(builder.input(counts_name))
        assert np.array_equal(hx.get_array().astype(int), saved_counts.event_rows.to_numpy())
        assert np.allclose(hx.get_offsets(), saved_counts.iloc[:, :2].to_numpy(), rtol=0, atol=1e-12)
        ax.set(xlim=(xmin-.05*(xmax-xmin), xmax+.05*(xmax-xmin)),
               ylim=(ymin-.05*(ymax-ymin), ymax+.05*(ymax-ymin)), xlabel=xlabel)
        if letter == 'f':
            ax.set_ylabel('SHAP (risk points)')
        S.zero_line(ax, axis='y')
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        _clean_ticks(ax)
        hexes.append(hx)
        groups.append((letter, [ax]))
        _panel(builder, 4, letter, LABELS[feature]+' dependence',
               ['prediction/m2_oof_shap.parquet', 'saved/'+counts_name],
               f'Same original fixed 6000-event OOF display sample, {n_people} people; '
               'saved feature values and SHAP contributions; not intervention effects.',
               transform='Two-dimensional hexbin count, gridsize 22, no smoothing; '
               'count total 6000. Counts and centres verified against the saved display '
               'tables. Shared logarithmic colour scale from 1 to the maximum count '
               'in either panel, without clipping. Original scatter data extent plus '
               '5% margins retained.', n=n_people)
    norm = LogNorm(vmin=1, vmax=max(float(hx.get_array().max()) for hx in hexes))
    for hx in hexes:
        hx.set_norm(norm)
    cax = builder.ax(f, 59, 12, 1.8, 29)
    cb = S.colorbar(f, hexes[0], cax, ticks=[1, 10, 100])
    cb.ax.set_ylabel('Event rows per hexagon', fontsize=S.FONT_SIZE, labelpad=3)
    cb.ax.minorticks_off()
    dict(groups)['f'].append(cax)

    ax = builder.ax(f, 120.5, 12, 56.5, 29)
    ax.scatter(sample.value__trust_pre_lks, sample.shap__trust_pre_lks,
               s=2.3, alpha=.13, color=S.ITEM['lks'], lw=0, rasterized=False)
    S.zero_line(ax, axis='y')
    ax.set(xlabel='Initial LKS trust (points)', xticks=[0, 5, 10])
    ax.yaxis.set_major_locator(MaxNLocator(3))
    _clean_ticks(ax)
    groups.append(('h', [ax]))
    _panel(builder, 4, 'h', 'LKS trust dependence', ['prediction/m2_oof_shap.parquet'],
           f'Same original fixed 6000-event OOF display sample, {n_people} people; '
           'saved feature values and SHAP contributions; not intervention effects.',
           transform='Original individual event rows, without jitter.', n=n_people)
    _finish_grid(builder, f, groups, columns=['adf', 'bg', 'ceh'],
                 rows=['abc', 'de', 'fgh'])


def render_fig5(builder):
    """Aligned conditional profiles and supported input changes; 180 × 126 mm."""
    f = builder.figure(126)
    builder._fig45_current = f
    groups = []
    s = builder.table('m2_profile_attributions')
    assert len(s) == 8 and s.profile.tolist() == [f'C{i}' for i in range(1, 9)]
    assert s.mean_prediction.is_monotonic_increasing and s.n_participants.sum() == 2164
    pos = np.arange(len(s))
    left, width = 27, 78
    profile_xlim = (-.6, 7.6)

    ax = builder.ax(f, left, 89, width, 29)
    for quantity, marker, shift, col, label in [
            ('prediction', 'o', -.09, S.PREDICTED, 'Predicted'),
            ('observed', 's', .09, S.OBSERVED, 'Observed')]:
        ax.vlines(pos+shift, s[f'{quantity}_ci_low'], s[f'{quantity}_ci_high'],
                  color=col, lw=.7)
        ax.scatter(pos+shift, s[f'mean_{quantity}'], marker=marker, s=12,
                   edgecolors=col, facecolors='white' if quantity == 'observed' else col,
                   lw=.8, label=label, zorder=3)
    ax.set(xticks=pos, xticklabels=s.profile, xlim=profile_xlim,
           ylim=(2.6, 3.8), yticks=[2.6, 3.0, 3.4, 3.8])
    ax.set_ylabel('Mean risk (points)')
    legend = ax.legend(loc='upper left', handletextpad=.3, ncol=1)
    groups.append(('a', [ax, legend]))
    _panel(builder, 5, 'a', 'Profile means', ['tables/m2_profile_attributions.csv'],
           'Eight saved condition combinations; sorted by saved prediction mean. '
           'Profiles share identical horizontal positions in panels a–c. Predicted '
           'means are filled violet circles; observed means are open ink squares.',
           ci='95% intervals from 1000 participant-cluster draws of fixed OOF predictions/observations.')

    families = [x.replace('signed__', '') for x in s if x.startswith('signed__')]
    signed = s[[f'signed__{x}' for x in families]].to_numpy().T
    assert signed.shape == (7, 8)
    lim = max(abs(signed).max(), 1e-5)
    ax = builder.ax(f, left, 49, width, 30)
    mesh = ax.pcolormesh(np.arange(9)-.5, np.arange(8)-.5, signed,
                         cmap=S.DIVERGING, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
                         rasterized=False)
    ax.set(ylim=(6.5, -.5), xlim=profile_xlim, yticks=np.arange(7),
           yticklabels=[FAMILIES[x] for x in families], xticks=pos, xticklabels=s.profile)
    ax.tick_params(length=0)
    S.despine(ax, left=False, bottom=False)
    cax = builder.ax(f, left, 41, width, 1.8)
    cb = S.colorbar(f, mesh, cax, orientation='horizontal', ticks=[-.15, 0, .15])
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('-', '−')))
    cb.ax.tick_params(labelsize=S.FONT_SIZE, length=1.5, pad=1)
    cb.set_label('Mean signed family SHAP (risk points)', fontsize=S.FONT_SIZE, labelpad=1)
    groups.append(('b', [ax, cax]))
    _panel(builder, 5, 'b', 'Signed family contributions', ['tables/m2_profile_attributions.csv'],
           'Saved mean signed family SHAP sums; direction preserved. All seven '
           'families in source order, with symmetric colour limits around zero.')

    ax = builder.ax(f, left, 15, width, 14)
    conditions = ['ACC trust ≤ 5', 'LKS trust ≤ 5', 'Driving experience ≤ 10 years']
    condition_colours = [S.ITEM['acc'], S.ITEM['lks'], S.INK]
    for y, (key, colour) in enumerate(zip(conditions, condition_colours)):
        active = s[key].astype(str).str.lower().eq('true').to_numpy()
        ax.scatter(pos, np.full(len(pos), y), s=16,
                   c=np.where(active, colour, S.GREY_LIGHT), zorder=3)
    for j, (_, row) in enumerate(s.iterrows()):
        active = [i for i, key in enumerate(conditions) if str(row[key]).lower() == 'true']
        if len(active) > 1:
            ax.plot([j, j], [min(active), max(active)], color=S.SLATE, lw=.8)
    ax.set(yticks=np.arange(3), yticklabels=['ACC trust ≤ 5', 'LKS trust ≤ 5',
                                          'Driving experience\n≤ 10 years'],
           xticks=pos, xticklabels=[f'{r.profile}\n{r.n_participants}' for r in s.itertuples()],
           xlim=profile_xlim, ylim=(2.7, -.7), xlabel='Profile / participants (n)')
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    groups.append(('c', [ax]))
    _panel(builder, 5, 'c', 'Conditions and counts', ['tables/m2_profile_attributions.csv'],
           'Active conditions use ACC trust magenta, LKS trust blue, and driving '
           'experience ink; light grey indicates the complement, not missing data. '
           'Slate lines connect active conditions. '
           'ACC and LKS initial trust <=5; driving experience <=10 years; '
           'descriptive thresholds. Counts are participants in each saved profile.')

    d = pd.read_csv(builder.input('whatif_primary.csv'))
    d = d[(d.scope == 'pooled') & (d.min_count == 10)]
    assert len(d) == 12 and d.status.eq('estimated').all()
    ax = builder.ax(f, 135, 70, 42, 48)
    labels, support = [], []
    for i, feature in enumerate(ATTITUDES):
        q = d[d.context == feature].set_index('contrast')
        assert set(q.index) == {-1, 1} and q.n_eligible.nunique() == 1
        count = int(q.n_eligible.iloc[0])
        support.append(count)
        labels.append(f'{LABELS[feature]}\n(n = {count})')
        for step, token, offset in [(-1, 'decrease', -.16), (1, 'increase', .16)]:
            row = q.loc[step]
            yy = i+offset
            col = S.DIRECTION[token]
            ax.hlines(yy, row.simultaneous_ci_low, row.simultaneous_ci_high, color=col, lw=.65)
            ax.hlines(yy, row.ci_low, row.ci_high, color=col, lw=1.8)
            ax.scatter(row.estimate, yy, s=10, color=col, zorder=3)
    S.zero_line(ax)
    ax.set(yticks=np.arange(6), yticklabels=labels, ylim=(5.6, -.6),
           xlim=(-.04, .085), xticks=[-.03, 0, .03, .06],
           xlabel='Predicted-risk change\n(points)')
    ax.tick_params(axis='y', length=0, pad=2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.2f}'.replace('-', '−')))
    S.despine(ax, left=False)
    handles = [Line2D([], [], marker='o', linestyle='none', color=S.DIRECTION[token],
                      markersize=3, label=label)
               for token, label in [('decrease', '−1 point'), ('increase', '+1 point')]]
    legend = _legend(ax, handles, loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2)
    groups.append(('d', [ax, legend]))
    _panel(builder, 5, 'd', 'One-point what-if input changes', ['saved/whatif_primary.csv'],
           'Six original pre-task items; fixed held-out models evaluated after a '
           'one-point input decrement or increment within each item\'s common '
           'eligible support set. Labels give eligible participant n. Model responses, '
           'not causal effects.',
           ci='Thick: saved pointwise 95% participant-bootstrap intervals. Thin: saved '
           'simultaneous intervals for the complete 12-comparison primary family. Models are fixed.',
           n='item-specific common support: '+', '.join(map(str, support)))

    d = pd.read_csv(builder.input('whatif_paired_feature.csv'))
    d = d[(d.step == 1) & (d.feature_contrast == 'LKS_minus_ACC')]
    d = d.set_index('scope').reindex(['pooled', 'B1', 'B2', 'B3', 'B4'])
    assert len(d) == 5 and d.n_eligible.eq(571).all()
    ax = builder.ax(f, 135, 15, 42, 31)
    for i, row in enumerate(d.itertuples()):
        colour = S.INK if i == 0 else S.SCENARIO[S.SCENARIO_KEYS[row.Index]]
        ax.errorbar(row.estimate, i,
                    xerr=[[row.estimate-row.ci_low], [row.ci_high-row.estimate]],
                    fmt='D' if i == 0 else 'o', ms=3.3 if i == 0 else 3,
                    color=colour, elinewidth=.75, capsize=1.2)
    S.zero_line(ax)
    ax.set(yticks=np.arange(5), yticklabels=['Pooled', 'LC', 'SVM', 'HB', 'MB'],
           ylim=(4.6, -.6), xlim=(-.03, .002), xticks=[-.03, -.02, -.01, 0],
           xlabel='LKS − ACC risk change\n(points)')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.2f}'.replace('-', '−')))
    ax.tick_params(axis='y', length=0, pad=2)
    S.despine(ax, left=False)
    support_label = ax.text(0, 1.04, f'Common support: n = {int(d.n_eligible.iloc[0])}',
                            transform=ax.transAxes, ha='left', va='bottom', fontsize=S.FONT_SIZE)
    groups.append(('e', [ax, support_label]))
    _panel(builder, 5, 'e', 'Matched one-point what-if contrast', ['saved/whatif_paired_feature.csv'],
           'Post-primary exploratory paired difference between LKS +1 and ACC +1 '
           'fixed-model risk responses in the same 571 eligible people, pooled and '
           'by scenario; an ink diamond denotes the pooled estimate. Scenario '
           'markers and intervals use LC/SVM/HB/MB colours; labels remain ink. Both changes refer to '
           'the same participant and fixed model.',
           ci='Saved pointwise 95% paired participant-bootstrap intervals; no simultaneous claim.', n=571)
    _finish_grid(builder, f, groups, columns=['abc', 'de'], rows=['ad'])

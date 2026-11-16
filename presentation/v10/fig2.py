"""Figure 2: risk dynamics, country comparisons and the country hierarchy.

All estimates and intervals are reused from the reviewed numeric outputs.
Only the radial Ward display is reconstructed, with the original clade check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
from scipy.cluster.hierarchy import linkage, to_tree, leaves_list

from .. import style_v10 as S
from ..base import digest


SHORT = {
    'United Kingdom of Great Britain and Northern Ireland': 'United Kingdom',
    'United States of America': 'United States',
}
BLOCKS = tuple(S.SCENARIO_KEYS)


def _sample_style(n):
    if n == 1:
        return S.SAMPLE['single_edge'], S.SAMPLE['single']
    color = S.SAMPLE['large' if n >= 30 else 'small']
    return color, color


def _country_points(ax, data, counts, column, reference=None):
    """Grey reference distributions underneath unchanged observed intervals."""
    for y, (country, row) in enumerate(data.iterrows()):
        color, face = _sample_style(int(counts.loc[country]))
        marker = 'o'
        if reference is not None:
            ref = reference.loc[country]
            ax.plot([ref.reference_q025, ref.reference_q975], [y, y],
                    color=S.GREY_LIGHT, lw=3.0, solid_capstyle='butt', zorder=1)
            ax.plot(ref.reference_median, y, '|', color=S.GREY, ms=4.4,
                    markeredgewidth=.65, zorder=2)
            marker = 'D' if ref.below_reference_q025 else 'o'
        if pd.notna(row.ci_low) and pd.notna(row.ci_high):
            ax.plot([row.ci_low, row.ci_high], [y, y], color=color,
                    lw=.7, solid_capstyle='butt', zorder=3)
        ax.plot(row[column], y, marker, ms=2.9 if marker == 'o' else 2.7,
                markerfacecolor=face, markeredgecolor=color,
                markeredgewidth=.65, zorder=4)


def _radial(builder, ax):
    """Original Ward topology and branch recovery, in a larger neutral drawing."""
    data = builder.table('d2_country_position_profiles')
    countries = sorted(data.country.unique())
    wide = data.pivot(index='country', columns='position',
                      values='country_centered_mean').reindex(countries)
    z = linkage(wide.to_numpy(), method='ward', optimal_ordering=True)
    tree = to_tree(z)
    order = leaves_list(z).tolist()
    stability = builder.table('d2_country_tree_stability')
    saved = {frozenset(row.member_countries.split(' | ')): row
             for row in stability.itertuples()}
    clades = {}

    def memberships(node):
        if node.is_leaf():
            return frozenset([countries[node.id]])
        members = memberships(node.left) | memberships(node.right)
        clades[node.id] = members
        return members

    memberships(tree)
    assert set(clades.values()) == set(saved), \
        'Reconstructed country clades differ from saved analysis'
    # A rigid rotation improves label clearance without changing leaf order.
    angles = {i: np.pi / 2 + np.radians(48) - (j + .5) * 2 * np.pi / len(countries)
              for j, i in enumerate(order)}
    counts = data.groupby('country').n_participants_country.first()

    def draw(node):
        if node.is_leaf():
            return angles[node.id], 1.
        ta, ra = draw(node.left)
        tb, rb = draw(node.right)
        theta = (ta + tb) / 2
        radius = .10 + .90 * (1 - node.dist / tree.dist)
        for t, r in [(ta, ra), (tb, rb)]:
            ax.plot([radius * np.cos(t), r * np.cos(t)],
                    [radius * np.sin(t), r * np.sin(t)], color=S.GREY, lw=.65)
        ts = np.linspace(ta, tb, 60)
        ax.plot(radius * np.cos(ts), radius * np.sin(ts), color=S.GREY, lw=.65)
        row = saved[clades[node.id]]
        if (node.id != tree.id and pd.notna(row.bootstrap_clade_recovery)
                and row.bootstrap_clade_recovery >= .5):
            assert row.minimum_country_n > 1
            text_radius = radius - (.10 if len(clades[node.id]) == 2 else .19)
            ax.text(text_radius * np.cos(theta), text_radius * np.sin(theta),
                    f'{row.bootstrap_clade_recovery:.0%}', ha='center', va='center',
                    fontsize=S.SMALL_SIZE,
                    bbox={'fc': 'white', 'ec': 'none', 'pad': .3}, zorder=5)
        return theta, radius

    draw(tree)
    for i, country in enumerate(countries):
        t = angles[i]
        x, y = np.cos(t), np.sin(t)
        n = int(counts[country])
        color, face = _sample_style(n)
        ax.plot(x, y, 'o', ms=2.8, markerfacecolor=face,
                markeredgecolor=color, markeredgewidth=.65, zorder=3)
        right = x >= 0
        deg = np.degrees(t)
        ax.text(1.06 * x, 1.06 * y, f'{SHORT.get(country, country)}  {n}',
                rotation=deg if right else deg + 180, rotation_mode='anchor',
                ha='left' if right else 'right', va='center',
                fontsize=S.SMALL_SIZE, color=S.INK if n >= 30 else S.SLATE)
    ax.set(xlim=(-1.58, 1.58), ylim=(-1.58, 1.58))
    ax.set_aspect('equal')
    ax.axis('off')


class _LetterAnchor:
    """A content-based anchor for the shared panel-letter placement."""

    def __init__(self, box):
        self.box = box

    def get_tightbbox(self, renderer):
        return self.box


def _finish(builder, fig, groups):
    """Isolate each panel before cropping the L-shaped g and its neighbours.

    Composite labels and crop geometry still come from the shared finisher.
    Hiding unrelated axes prevents the adjacent tree entering g's PDF crop.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes = dict(groups)
    tree_ax = axes['h'][0]
    tree_box = S._bbox_mm(fig, axes['h'], renderer)
    leaf_labels = [text for text in tree_ax.texts if not text.get_text().endswith('%')]
    visible = Bbox.union([text.get_window_extent(renderer) for text in leaf_labels])
    # Cancel the shared labeller's 1.2-mm left offset so h's left edge is
    # exactly aligned with the leftmost visible leaf label.
    anchor_left = visible.x0 + 1.2 * fig.dpi / 25.4
    anchor = _LetterAnchor(Bbox.from_extents(anchor_left, visible.y0,
                                             visible.x1, visible.y1))
    # The shared finisher creates h just above the highest leaf label;
    # full tree bounds remain the crop.
    label_groups = [(letter, [anchor] if letter == 'h' else artists)
                    for letter, artists in groups]
    boxes = builder.finish(fig, label_groups, export_panels=False)
    boxes['h'] = tree_box
    builder.layouts[-1]['panel_boxes_mm']['h'] = [round(v, 2) for v in tree_box]
    # Vector backends can leave cached text extents at a different DPI.
    # Measure the clearance on a fresh draw of the final 300-dpi canvas.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    letters = {text.get_text(): text for text in fig._panel_letters}
    zoom_label_box = axes['g'][1].xaxis.label.get_window_extent(renderer)
    h_box = letters['h'].get_window_extent(renderer)
    leftmost_leaf = min(leaf_labels, key=lambda text: text.get_window_extent(renderer).x0)
    leaf_left = leftmost_leaf.get_window_extent(renderer).x0
    assert np.isclose(h_box.x0, leaf_left, rtol=0, atol=1e-7)
    highest_leaf = max(text.get_window_extent(renderer).y1 for text in leaf_labels)
    baseline_gap_mm = (letters['h'].get_position()[1] * fig.bbox.height - highest_leaf) * 25.4 / fig.dpi
    assert np.isclose(baseline_gap_mm, .4, rtol=0, atol=1e-7)
    gap_mm = (zoom_label_box.y0 - h_box.y1) * 25.4 / fig.dpi
    assert gap_mm >= 4, 'Panel h needs at least 4 mm below the zoomed g axis label'
    builder.layouts[-1]['h_letter_alignment'] = {
        'leftmost_leaf': leftmost_leaf.get_text(),
        'left_edge_mm': round(leaf_left * 25.4 / fig.dpi, 3),
        'baseline_above_leaf_labels_mm': round(baseline_gap_mm, 3),
        'zoom_xlabel_gap_mm': round(gap_mm, 3),
        'anchor': 'visible tree top-left',
    }
    outdir = builder.panel_dir / builder.current['id']
    outdir.mkdir(parents=True, exist_ok=True)
    panel_files = {}
    for text in fig._panel_letters:
        text.set_visible(False)
    for letter, artists in groups:
        for ax in fig.axes:
            ax.set_visible(ax in artists)
        x0, y0, x1, y1 = boxes[letter]
        x0, y0 = max(x0 - .8, 0), max(y0 - .8, 0)
        x1, y1 = min(x1 + .8, fig._width_mm), min(y1 + .8, fig._height_mm)
        out = outdir / f'{builder.current["id"]}{letter}.pdf'
        crop = Bbox.from_extents(x0 / 25.4, y0 / 25.4, x1 / 25.4, y1 / 25.4)
        fig.savefig(out, bbox_inches=crop, pad_inches=0)
        panel_files[letter] = {
            'file': str(out.relative_to(builder.root)),
            'width_mm': round(x1 - x0, 2), 'height_mm': round(y1 - y0, 2),
            'sha256': digest(out),
        }
    builder.outputs[-1]['panels'] = panel_files
    print(f'Exported {builder.current["id"]}: {len(panel_files)} isolated vector panels', flush=True)
    for ax in fig.axes:
        ax.set_visible(True)
    for text in fig._panel_letters:
        text.set_visible(True)


def render(builder):
    fig = builder.figure(155, w=180)
    groups = []
    means = builder.table('a2_position_means')
    dispersion = pd.read_csv(builder.input('participant_position_dispersion.csv'))
    check = means.merge(dispersion, on=['scenario', 'position'],
                        suffixes=('_original', '_display'), validate='one_to_one')
    assert len(check) == 21
    for col in ['mean', 'ci_low', 'ci_high']:
        assert np.allclose(check[col + '_original'], check[col + '_display'],
                           rtol=0, atol=1e-12)
    assert check.n_participants.eq(check.n).all()
    means = means.merge(dispersion[['scenario', 'position', 'sd']],
                        on=['scenario', 'position'], validate='one_to_one')

    for j, (letter, block) in enumerate(zip('abcd', BLOCKS)):
        name = S.SCENARIO_KEYS[block]
        color = S.SCENARIO[name]
        ax = builder.ax(fig, 12 + 43 * j, 122, 35, 28)
        data = means.loc[means.scenario.eq(block)].sort_values('position')
        ax.fill_between(data.position, data['mean'] - data.sd,
                        data['mean'] + data.sd, color=color, alpha=.16, lw=0)
        ax.errorbar(data.position, data['mean'],
                    yerr=[data['mean'] - data.ci_low, data.ci_high - data['mean']],
                    fmt='o-', ms=3, capsize=1.3, color=color, lw=.9,
                    elinewidth=.7, capthick=.65)
        ax.set(ylim=(0, 8), yticks=[0, 2, 4, 6, 8], xticks=data.position,
               xlabel='Clip (6-s segments)')
        ax.set_xlim(data.position.min() - .2, data.position.max() + .2)
        if j == 0:
            ax.set_ylabel('Mean risk (points)')
            ci_key = ax.errorbar([], [], yerr=[], fmt='o', color=color,
                                 ms=2.6, lw=.7, capsize=1.2)
            ax.legend([Patch(facecolor=color, alpha=.16, edgecolor='none'), ci_key],
                      ['±1 SD across participants', '95% CI'], loc='upper left',
                      fontsize=S.FONT_SIZE, handlelength=1.0,
                      borderaxespad=.15, labelspacing=.15)
        ax.text(.97, .04, name, transform=ax.transAxes,
                color=color, ha='right', va='bottom', fontsize=S.LABEL_SIZE)
        groups.append((letter, [ax]))
        builder.heading(fig, letter, f'{name}: risk by clip position')
        builder.panel(2, letter, f'{name}: risk by clip position',
                      ['tables/a2_position_means.csv', 'saved/participant_position_dispersion.csv'],
                      'Participant means across assigned valid event ratings at each clip position, '
                      'then participant average. Pale band = mean ± one sample SD of participant '
                      'x_ibk values (ddof=1), not SE. Each clip is a consecutive 6-s segment.',
                      ci='Deep-colour error bars reuse pointwise 95% participant bootstrap CIs for '
                      'the mean, 2000 draws. SD band represents between-person dispersion, not '
                      'uncertainty of the mean.', n='varies by clip; saved source gives n')

    countries = builder.table('d2_country_coverage').country.tolist()
    profiles = builder.table('a2_country_profiles').set_index('country').reindex(countries)
    counts = profiles.n_participants
    assert len(countries) == 29 and counts.is_monotonic_decreasing
    columns = [col for col in profiles if col.startswith('B')]
    assert len(columns) == 21
    matrix = profiles[columns].to_numpy(copy=True)
    for block in BLOCKS:
        idx = [i for i, col in enumerate(columns) if col.startswith(block)]
        matrix[:, idx] -= matrix[:, idx].mean(axis=1, keepdims=True)
    vmax = np.ceil(max(abs(matrix).max(), 1) * 2) / 2
    row_y, row_h = 22, 89
    ax_e = builder.ax(fig, 26, row_y, 33, row_h)
    mesh = ax_e.pcolormesh(np.arange(22) - .5, np.arange(30) - .5, matrix,
                           cmap=S.DIVERGING, vmin=-vmax, vmax=vmax, rasterized=False)
    ax_e.set(xlim=(-.5, 20.5), ylim=(28.5, -.5), xticks=[])
    ax_e.set_yticks(range(29), [f'{SHORT.get(c, c)}  {int(counts[c])}' for c in countries])
    ax_e.tick_params(length=0, pad=2, labelsize=S.SMALL_SIZE)
    for label, n in zip(ax_e.get_yticklabels(), counts):
        label.set_color(S.INK if n >= 30 else S.SLATE)
    for cut in [5.5, 10.5, 15.5]:
        ax_e.axvline(cut, color='white', lw=.8)
    for x, block in zip([2.5, 8, 13, 18], BLOCKS):
        name = S.SCENARIO_KEYS[block]
        ax_e.text(x, -.018, name, transform=ax_e.get_xaxis_transform(),
                  ha='center', va='top', color=S.SCENARIO[name])
    S.despine(ax_e, left=False, bottom=False)
    cax = builder.ax(fig, 29, 13, 29, 1.7)
    S.colorbar(fig, mesh, cax, 'Centred risk (points)', orientation='horizontal', ticks=[-3, 0, 3])
    cax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'.replace('-', '−')))
    groups.append(('e', [ax_e, cax]))
    builder.heading(fig, 'e', 'Country-scenario-centred profiles')
    builder.panel(2, 'e', 'Country-scenario-centred profiles',
                  ['tables/a2_country_profiles.csv', 'tables/d2_country_coverage.csv'],
                  '29 countries; identical descending-sample-size country order in panels e–g. '
                  'Each scenario mean removed, without scaling.',
                  transform='Saved country-position means centred separately within each questionnaire scenario.')

    level = builder.table('a2_country_stimulus_standardized').set_index('country').reindex(countries)
    shape = builder.table('a2_country_shape_similarity').set_index('country').reindex(countries)
    reference = pd.read_csv(builder.input('country_shape_random_group_reference.csv'))
    assert reference.country.is_unique and set(reference.country) == set(countries)
    reference = reference.set_index('country').reindex(countries)
    assert np.allclose(reference.shape_r, shape.shape_r, rtol=0, atol=1e-12)
    assert reference.n_participants.eq(counts).all()
    assert reference.below_reference_q025.eq(reference.shape_r.lt(reference.reference_q025)).all()
    assert (reference.reference_q025 <= reference.reference_median).all()
    assert (reference.reference_median <= reference.reference_q975).all()
    assert reference.reference_draws_attempted.eq(2000).all() and reference.seed.eq(20261115).all()

    ax_f = builder.ax(fig, 65, row_y, 13, row_h)
    _country_points(ax_f, level, counts, 'stimulus_adjusted_difference')
    S.zero_line(ax_f)
    ax_f.set(ylim=(28.5, -.5), xlim=(-2.6, 2.6), yticks=[], xticks=[-2, 0, 2],
             xlabel='Risk difference\n(points)')
    S.despine(ax_f, left=False)
    sample_keys = [Line2D([], [], marker='o', lw=0, markersize=2.9,
                          markeredgecolor=_sample_style(n)[0],
                          markerfacecolor=_sample_style(n)[1], markeredgewidth=.65)
                   for n in [30, 2, 1]]
    sample_legend = ax_f.legend(sample_keys, ['n ≥ 30', '2 ≤ n < 30', 'n = 1'],
                                loc='upper left', bbox_to_anchor=(0, -.122),
                                fontsize=S.FONT_SIZE, handlelength=1.0,
                                labelspacing=.3, borderaxespad=0)
    groups.append(('f', [ax_f, sample_legend]))
    builder.heading(fig, 'f', 'Stimulus-standardised country level')
    builder.panel(2, 'f', 'Stimulus-standardised country level',
                  ['tables/a2_country_stimulus_standardized.csv', 'tables/d2_country_coverage.csv'],
                  'All 29 countries; identical order to panel e. Difference from other countries’ '
                  'responses to the same event and clip. Singleton points retained without inferential intervals. '
                  'Sample-size colours: n ≥ 30 plum filled; 2 ≤ n < 30 light plum filled; '
                  'n = 1 hollow with a plum outline. Intervals match their country markers.',
                  ci='2000 participant bootstrap draws; matched-stimulus external reference fixed; '
                  'singleton intervals not estimable.')

    ax_g = builder.ax(fig, 82, row_y, 16, row_h)
    ax_g.axhspan(-.5, 8.5, facecolor=S.WASH, edgecolor='none', zorder=0)
    _country_points(ax_g, shape, counts, 'shape_r', reference)
    # The small >1 display margin keeps the complete near-1 marker glyphs visible.
    ax_g.set(ylim=(28.5, -.5), xlim=(.20, 1.04), yticks=[],
             xticks=[.2, .6, 1.0], xlabel='Shape r')
    S.despine(ax_g, left=False)
    large = counts[counts >= 30].index
    assert len(large) == 9 and list(large) == countries[:9]
    zoom_h = row_h * len(large) / len(countries)
    # Reserve room for explicit country labels: identification must not depend
    # on tracking a row across three other panels.
    ax_zoom = builder.ax(fig, 117.5, row_y + row_h - zoom_h, 57.5, zoom_h)
    ax_zoom.set_facecolor(S.WASH)
    _country_points(ax_zoom, shape.loc[large], counts, 'shape_r', reference)
    ax_zoom.set(ylim=(8.5, -.5), xlim=(.95, 1.001), yticks=np.arange(len(large)),
                xticks=[.95, .97, .99, 1.00], xlabel='Shape r (n ≥ 30)')
    ax_zoom.set_yticklabels([SHORT.get(country, country) for country in large])
    ax_zoom.tick_params(axis='y', length=0, pad=2, labelsize=S.FONT_SIZE)
    ax_zoom.set_xticklabels(['0.95', '0.97', '0.99', '1.00'])
    S.despine(ax_zoom, left=False)
    # Verify actual display coordinates, including the nine magnified rows.
    # This protects alignment if either the row height or panel placement changes.
    row_coordinates = np.column_stack([np.zeros(len(countries)), np.arange(len(countries))])
    display_y = ax_e.transData.transform(row_coordinates)[:, 1]
    for ax in [ax_f, ax_g]:
        assert np.allclose(ax.transData.transform(row_coordinates)[:, 1], display_y,
                           rtol=0, atol=1e-7)
    assert np.allclose(ax_zoom.transData.transform(row_coordinates[:len(large)])[:, 1],
                       display_y[:len(large)], rtol=0, atol=1e-7)
    # Reference and below-reference keys are part of panel g's export.
    ref_key = Line2D([], [], color=S.GREY_LIGHT, lw=3, marker='|',
                     markeredgecolor=S.GREY, markeredgewidth=.65, markersize=4.4)
    below_key = Line2D([], [], color=S.SAMPLE['large'], marker='D', lw=0, markersize=2.7)
    legend = ax_g.legend([ref_key, below_key], ['Random-group range', 'Below reference range'],
                         loc='upper left', bbox_to_anchor=(0, -.1112),
                         fontsize=S.FONT_SIZE, handlelength=1.4,
                         labelspacing=.4, borderaxespad=0)
    groups.append(('g', [ax_g, ax_zoom, legend]))
    builder.heading(fig, 'g', 'Country shape similarity and random-group reference')
    builder.panel(2, 'g', 'Country shape similarity and random-group reference',
                  ['tables/a2_country_shape_similarity.csv', 'tables/d2_country_coverage.csv',
                   'saved/country_shape_random_group_reference.csv'],
                  'All 29 countries; identical order to panel e. Singleton points retained without '
                  'inferential intervals. Grey bars show the 2.5th–97.5th percentiles and ticks the median '
                  'of 2,000 random groups of the same size drawn from all participants, seed 20261115, '
                  'using the same statistic against the remaining participants. Singleton references '
                  'have 1,998 valid draws. Diamonds denote observed r below reference q025; other '
                  'observations are circles. The adjacent linear magnification explicitly labels '
                  'all nine countries with n ≥ 30 and aligns their rows with panels e–g; '
                  'alignment is checked in display coordinates. Both linear ranges retain all saved intervals. '
                  'Sample-size colours: n ≥ 30 plum filled; 2 ≤ n < 30 light plum filled; '
                  'n = 1 hollow with a plum outline. Reference ranges remain neutral grey.',
                  ci='1000 within-country participant draws; external template fixed; undefined draws '
                  'omitted (Denmark 994/1000 valid). Random-group reference bars are empirical '
                  'percentile intervals, not confidence intervals for observed country estimates.')

    ax_h = builder.ax(fig, 103.5, 3.4, 77, 68)
    _radial(builder, ax_h)
    groups.append(('h', [ax_h]))
    builder.heading(fig, 'h', 'Exploratory Ward hierarchy')
    builder.panel(2, 'h', 'Country-centred profile tree',
                  ['tables/d2_country_position_profiles.csv', 'tables/d2_country_tree_stability.csv'],
                  'All 21 clip positions centred together per country; 29 countries retained. Saved '
                  'bootstrap clade recovery labels shown only where every leaf has n > 1 and recovery '
                  '≥ 50%. Sample-size colours: n ≥ 30 plum filled, 2 ≤ n < 30 light plum filled, '
                  'n = 1 hollow with a plum outline. Leaf labels include n and remain ink or slate.',
                  ci='Saved 500 accepted within-country participant bootstrap draws; 3 incomplete-profile draws rejected.',
                  transform='Deterministic Ward linkage of saved centred profiles; every reconstructed '
                  'clade verified equal to saved clade table; circumferential leaf labels are a display layout only.')
    _finish(builder, fig, groups)

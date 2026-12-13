#!/usr/bin/env python3
"""Render the manuscript figures from saved numeric outputs.

Usage: python render_v10.py --workspace /path/to/workspace [Fig1 Fig2 ... FigS1]
"""
import argparse, importlib, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from presentation.base_v10 import RenderV10
from presentation.figures import FigureBuilder

ENTRIES = {
    'Fig1': ('figure_1_design', 'presentation.v10.fig1', 'render'),
    'Fig2': ('figure_2_dynamics', 'presentation.v10.fig2', 'render'),
    'Fig3': ('figure_3_trust', 'presentation.v10.fig3', 'render'),
    'Fig4': ('figure_4_prediction', 'presentation.v10.fig45', 'render_fig4'),
    'Fig5': ('figure_5_profiles', 'presentation.v10.fig45', 'render_fig5'),
    # Regional figures (main Figs 2 and 4 of the manuscript)
    'FigRegions': ('figure_2_regions', 'presentation.v11.regions', 'render_regions'),
    'FigRegionalTrust': ('figure_4_regional_trust', 'presentation.v11.regions', 'render_regional_trust'),
    'FigS1': ('figure_s_scenarios', 'presentation.v10.schematic', 'render_figS1'),
    'FigS2': ('figure_s_rating_procedure', 'presentation.v10.schematic', 'render_figS2'),
    # Supplementary figures (job E1: si_a.py; job E2: si_b.py)
    'FigS3': ('figure_s_demographics', 'presentation.v10.si_a', 'render_demographics'),
    'FigS4': ('figure_s_spearman', 'presentation.v10.si_a', 'render_spearman'),
    'FigS5': ('figure_s_coverage', 'presentation.v10.si_a', 'render_coverage'),
    'FigS6': ('figure_s_nonoperation', 'presentation.v10.si_a', 'render_nonoperation'),
    'FigS7': ('figure_s_event_completeness', 'presentation.v10.si_a', 'render_event_completeness'),
    'FigS8': ('figure_s_parameter_profiles', 'presentation.v10.si_a', 'render_parameter_profiles'),
    'FigS9': ('figure_s_parameters_adjusted_lc', 'presentation.v10.si_a', 'render_adjusted_lc'),
    'FigS10': ('figure_s_parameters_adjusted_svm', 'presentation.v10.si_a', 'render_adjusted_svm'),
    'FigS11': ('figure_s_parameters_adjusted_hb', 'presentation.v10.si_a', 'render_adjusted_hb'),
    'FigS12': ('figure_s_parameters_adjusted_mb', 'presentation.v10.si_a', 'render_adjusted_mb'),
    'FigS13': ('figure_s_lc_distance_sensitivity', 'presentation.v10.si_a', 'render_lc_distance'),
    'FigS14': ('figure_s_country_holdout_rmse', 'presentation.v10.si_a', 'render_country_rmse'),
    'FigS15': ('figure_s_full_importance', 'presentation.v10.si_b', 'render_full_importance'),
    'FigS16': ('figure_s_dependence', 'presentation.v10.si_b', 'render_dependence'),
    'FigS17': ('figure_s_full_pair_matrix', 'presentation.v10.si_b', 'render_full_pair_matrix'),
    'FigS18': ('figure_s_pair_maps', 'presentation.v10.si_b', 'render_pair_maps'),
    'FigS19': ('figure_s_country_attributions', 'presentation.v10.si_b', 'render_country_attributions'),
    'FigS20': ('figure_s_attribute_substitution', 'presentation.v10.si_b', 'render_substitution'),
    'FigS21': ('figure_s_whatif_support', 'presentation.v10.si_b', 'render_whatif_support'),
    'FigS22': ('figure_s_whatif_dose', 'presentation.v10.si_b', 'render_whatif_dose'),
    'FigS23': ('figure_s_whatif_sensitivity', 'presentation.v10.si_b', 'render_whatif_sensitivity'),
    'FigS24': ('figure_s_robustness', 'presentation.v10.si_b', 'render_robustness'),
    'FigS25': ('figure_s_parameter_boxes_lc', 'presentation.v10.si_b', 'render_boxes_lc'),
    'FigS26': ('figure_s_parameter_boxes_svm', 'presentation.v10.si_b', 'render_boxes_svm'),
    'FigS27': ('figure_s_parameter_boxes_hb', 'presentation.v10.si_b', 'render_boxes_hb'),
    'FigS28': ('figure_s_parameter_boxes_mb', 'presentation.v10.si_b', 'render_boxes_mb'),
}


class BuilderV10(RenderV10, FigureBuilder):
    """Version-10 style with access to the existing data-loading helpers."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path)
    ap.add_argument('--font', default='Arial')
    ap.add_argument('ids', nargs='*', default=list(ENTRIES))
    a = ap.parse_args()
    b = BuilderV10(a.workspace, data_dir=a.data_dir, font=a.font)
    for fid in a.ids:
        stem, module, func = ENTRIES[fid]
        b.current = {'id': fid, 'output': f'outputs/presentation/figures/{stem}.pdf'}
        getattr(importlib.import_module(module), func)(b)
    tag = 'all' if a.ids == list(ENTRIES) else '_'.join(a.ids)
    rep = b.reportdir / ('v10_render_manifest_' + tag + '.json')
    rep.write_text(json.dumps({'outputs': b.outputs, 'layouts': b.layouts, 'panels': b.panels}, indent=2, default=str) + '\n')


if __name__ == '__main__':
    main()

# Figures and tables of the manuscript

*Shared perceived risk and trust patterns in automated driving across Europe*

`python reproduce.py` writes every figure (PDF, PNG and SVG) to `work/reproduce/outputs/presentation/figures/` and every
Supplementary table (LaTeX) to `work/reproduce/outputs/presentation/tables/`. The tables below give the number of each
display item in the manuscript, the file that holds it and the code that draws it. A single figure can be redrawn with
`python render_v10.py --workspace work/reproduce <Render ID>`. Render IDs and file names are stable identifiers of the
code and do not follow the numbering of the manuscript.

## Figures

| Manuscript | Title | Output file | Render ID | Producer |
|---|---|---|---|---|
| Fig. 1 | Study design, sample and stimulus sensitivity | `figure_1_design` | `Fig1` | `presentation.v10.fig1.render` |
| Fig. 2 | Perceived risk across European regions | `figure_2_regions` | `FigRegions` | `presentation.v11.regions.render_regions` |
| Fig. 3 | Function-specific trust ratings and their relation to perceived risk | `figure_3_trust` | `Fig3` | `presentation.v10.fig3.render` |
| Fig. 4 | Trust changes and the risk–trust association across regions | `figure_4_regional_trust` | `FigRegionalTrust` | `presentation.v11.regions.render_regional_trust` |
| Fig. 5 | Event identity, not personal attributes, drives the prediction of perceived risk | `figure_4_prediction` | `Fig4` | `presentation.v10.fig45.render_fig4` |
| Supplementary Fig. S1 | Scenarios and design factors | `figure_s_scenarios` | `FigS1` | `presentation.v10.schematic.render_figS1` |
| Supplementary Fig. S2 | Rating interface and procedure | `figure_s_rating_procedure` | `FigS2` | `presentation.v10.schematic.render_figS2` |
| Supplementary Fig. S3 | Sample characteristics | `figure_s_demographics` | `FigS3` | `presentation.v10.si_a.render_demographics` |
| Supplementary Fig. S4 | Participant-level associations | `figure_s_spearman` | `FigS4` | `presentation.v10.si_a.render_spearman` |
| Supplementary Fig. S5 | Participants with a valid rating at each clip position | `figure_s_coverage` | `FigS5` | `presentation.v10.si_a.render_coverage` |
| Supplementary Fig. S6 | Slider zeros by reported country | `figure_s_nonoperation` | `FigS6` | `presentation.v10.si_a.render_nonoperation` |
| Supplementary Fig. S7 | Valid clips per participant–event sequence | `figure_s_event_completeness` | `FigS7` | `presentation.v10.si_a.render_event_completeness` |
| Supplementary Fig. S8 | Parameter–rating associations across the encounter | `figure_s_parameter_profiles` | `FigS8` | `presentation.v10.si_a.render_parameter_profiles` |
| Supplementary Fig. S9 | LC parameter associations after within-person adjustment | `figure_s_parameters_adjusted_lc` | `FigS9` | `presentation.v10.si_a.render_adjusted_lc` |
| Supplementary Fig. S10 | SVM parameter associations after within-person adjustment | `figure_s_parameters_adjusted_svm` | `FigS10` | `presentation.v10.si_a.render_adjusted_svm` |
| Supplementary Fig. S11 | HB parameter associations after within-person adjustment | `figure_s_parameters_adjusted_hb` | `FigS11` | `presentation.v10.si_a.render_adjusted_hb` |
| Supplementary Fig. S12 | MB parameter associations after within-person adjustment | `figure_s_parameters_adjusted_mb` | `FigS12` | `presentation.v10.si_a.render_adjusted_mb` |
| Supplementary Fig. S13 | LC distance profiles with and without the discrepant events | `figure_s_lc_distance_sensitivity` | `FigS13` | `presentation.v10.si_a.render_lc_distance` |
| Supplementary Fig. S14 | Risk profiles across scenarios and country samples | `figure_2_dynamics` | `Fig2` | `presentation.v10.fig2.render` |
| Supplementary Fig. S15 | Prediction error in every held-out country | `figure_s_country_holdout_rmse` | `FigS14` | `presentation.v10.si_a.render_country_rmse` |
| Supplementary Fig. S16 | Complete feature attribution | `figure_s_full_importance` | `FigS15` | `presentation.v10.si_b.render_full_importance` |
| Supplementary Fig. S17 | Dependence of the attributions on five initial attitudes | `figure_s_dependence` | `FigS16` | `presentation.v10.si_b.render_dependence` |
| Supplementary Fig. S18 | Complete matrix of pair contributions | `figure_s_full_pair_matrix` | `FigS17` | `presentation.v10.si_b.render_full_pair_matrix` |
| Supplementary Fig. S19 | Person-level pair contributions | `figure_s_pair_maps` | `FigS18` | `presentation.v10.si_b.render_pair_maps` |
| Supplementary Fig. S20 | Feature-family magnitudes for all reported countries | `figure_s_country_attributions` | `FigS19` | `presentation.v10.si_b.render_country_attributions` |
| Supplementary Fig. S21 | Attribution redistribution and predictive performance after removing correlated inputs | `figure_s_attribute_substitution` | `FigS20` | `presentation.v10.si_b.render_substitution` |
| Supplementary Fig. S22 | Coverage of the one-point input changes | `figure_s_whatif_support` | `FigS21` | `presentation.v10.si_b.render_whatif_support` |
| Supplementary Fig. S23 | Model response across larger changes in initial trust | `figure_s_whatif_dose` | `FigS22` | `presentation.v10.si_b.render_whatif_dose` |
| Supplementary Fig. S24 | Sensitivity to the minimum local-support count | `figure_s_whatif_sensitivity` | `FigS23` | `presentation.v10.si_b.render_whatif_sensitivity` |
| Supplementary Fig. S25 | Conditional attribution profiles and supported input changes | `figure_5_profiles` | `Fig5` | `presentation.v10.fig45.render_fig5` |
| Supplementary Fig. S26 | Risk-profile sensitivity in all four scenarios | `figure_s_robustness` | `FigS24` | `presentation.v10.si_b.render_robustness` |
| Supplementary Fig. S27 | LC risk distributions at every controlled setting | `figure_s_parameter_boxes_lc` | `FigS25` | `presentation.v10.si_b.render_boxes_lc` |
| Supplementary Fig. S28 | SVM risk distributions at every controlled setting | `figure_s_parameter_boxes_svm` | `FigS26` | `presentation.v10.si_b.render_boxes_svm` |
| Supplementary Fig. S29 | HB risk distributions at every controlled setting | `figure_s_parameter_boxes_hb` | `FigS27` | `presentation.v10.si_b.render_boxes_hb` |
| Supplementary Fig. S30 | MB risk distributions at every controlled setting | `figure_s_parameter_boxes_mb` | `FigS28` | `presentation.v10.si_b.render_boxes_mb` |

The saved inputs of every panel are listed in [manuscript_map_v10.md](manuscript_map_v10.md) under the same render IDs.
The two regional figures read the outputs of the `regional` stage (`outputs/regional/tables`), the country reference
(`outputs/country_reference/tables/country_shape_random_group_reference.csv`), the country level table
(`outputs/core/tables/a2_country_stimulus_standardized.csv`) and, for the map, `data/geo/ne_50m_admin_0_countries.geojson`.

## Supplementary tables

| Manuscript | Title | Output file |
|---|---|---|
| Supplementary Table S1 | Country coverage in the completed, licensed sample | `table_s1_country.tex` |
| Supplementary Table S2 | Paired clip-position contrasts within scenario types | `table_s2_contrasts.tex` |
| Supplementary Table S3 | Regional samples | `table_regions.tex` |
| Supplementary Table S4 | Differences between regions and between countries | `table_region_tests.tex` |
| Supplementary Table S5 | Random-group reference for the country shape correlations | `table_s23_country_shape_reference.tex` |
| Supplementary Table S6 | Event-mean risk prediction under four held-out protocols | `table_s3_prediction.tex` |
| Supplementary Table S7 | Six original pre/post items in 2,164 paired participants | `table_s4_prepost.tex` |
| Supplementary Table S8 | Incremental prediction of post-task trust ($N=2{, | `table_s5_trust_prediction.tex` |
| Supplementary Table S9 | Adjusted associations of risk-derived predictors with post-task trust, corresponding to main Fig | `table_s6_risk_trust_associations.tex` |
| Supplementary Table S10 | Complete country-level shape similarity and stimulus-matched risk differences | `table_s7_country_profiles.tex` |
| Supplementary Table S11 | Complete held-out event-risk prediction results: all 24 protocol–model combinations | `table_s8_all_risk_prediction.tex` |
| Supplementary Table S12 | Complete participant-held-out TreeSHAP attribution magnitudes for all 26 input attributes | `table_s9_all_shap_importance.tex` |
| Supplementary Table S13 | Complete cross-outcome contrasts of the adjusted risk–trust coefficients | `table_s10_all_trust_coefficient_contrasts.tex` |
| Supplementary Table S14 | Complete pairwise Spearman correlations among age, licence-based driving experience, participant mean risk and the six initial attitude items | `table_s11_all_spearman_pairs.tex` |
| Supplementary Table S15 | Complete post-task trust prediction results for all 30 combinations of five feature sets, three trust outcomes and two evaluation protocols | `table_s12_all_trust_prediction.tex` |
| Supplementary Table S16 | Support-restricted held-out model responses to changes in initial attitude inputs | `table_s13_whatif_summary.tex` |
| Supplementary Table S17 | Within-participant marginal risk differences by scenario, design factor and clip | `table_s14_parameter_contrasts.tex` |
| Supplementary Table S18 | Associations of perceived risk with the within-person difference in trust-rating changes (post hoc) | `table_s15_within_person_trust_contrast.tex` |
| Supplementary Table S19 | LC event configurations | `table_s16_configuration_lc.tex` |
| Supplementary Table S20 | SVM event configurations | `table_s17_configuration_svm.tex` |
| Supplementary Table S21 | HB event configurations | `table_s18_configuration_hb.tex` |
| Supplementary Table S22 | MB event configurations | `table_s19_configuration_mb.tex` |
| Supplementary Table S23 | Overall associations of the experimental factors with perceived risk | `table_s20_parameter_omnibus.tex` |
| Supplementary Table S24 | Joint direction of within-person ACC and LKS trust-rating changes | `table_s21_change_direction.tex` |
| Supplementary Table S25 | Scenario-family decomposition of the risk–trust associations | `table_s22_scenario_family_trust.tex` |

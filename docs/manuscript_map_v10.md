# Panel inputs by render ID

Render IDs are stable identifiers of the code; the number of each figure in the manuscript is given in [figures_and_tables.md](figures_and_tables.md). The regional figures (`FigRegions`, `FigRegionalTrust`) are described there.

Generated from `render_v10.py` (`ENTRIES`) and the panel provenance records written by a full render. Render a figure with `python render_v10.py --workspace /path/to/private-workspace <ID>`; outputs go to `outputs/presentation/figures/<stem>.{pdf,png,svg}` and standalone panels to `outputs/presentation/panels/<ID>/`. Main figures place panel letters at the top left; Supplementary figures centre them below each panel. Tables S1–S23 are produced by `python manuscript.py --workspace /path/to/private-workspace tables`.

| ID | Output stem | Producer | Panel | Content | Saved inputs |
|---|---|---|---|---|---|
| Fig1 | `figure_1_design` | `presentation.v10.fig1.render` | a | General study workflow | d2_sample_flow.csv |
|  |  |  | b | Reported countries | d2_country_coverage.csv |
|  |  |  | b-inset | Risk-score distribution | d2_risk_score_distribution.csv |
|  |  |  | c | Age and driving experience | participants.parquet |
|  |  |  | d | HB initial braking distance: participant distributions | figure_1h_hb_distance_boxstats.csv, figure_1h_hb_distance_paired_tests.csv |
| Fig2 | `figure_2_dynamics` | `presentation.v10.fig2.render` | a | LC: risk by clip position | a2_position_means.csv, participant_position_dispersion.csv |
|  |  |  | b | SVM: risk by clip position | a2_position_means.csv, participant_position_dispersion.csv |
|  |  |  | c | HB: risk by clip position | a2_position_means.csv, participant_position_dispersion.csv |
|  |  |  | d | MB: risk by clip position | a2_position_means.csv, participant_position_dispersion.csv |
|  |  |  | e | Country-scenario-centred profiles | a2_country_profiles.csv, d2_country_coverage.csv |
|  |  |  | f | Stimulus-standardised country level | a2_country_stimulus_standardized.csv, d2_country_coverage.csv |
|  |  |  | g | Country shape similarity and random-group reference | a2_country_shape_similarity.csv, country_shape_random_group_reference.csv, d2_country_coverage.csv |
|  |  |  | h | Country-centred profile tree | d2_country_position_profiles.csv, d2_country_tree_stability.csv |
| Fig3 | `figure_3_trust` | `presentation.v10.fig3.render` | a | Trust and acceptance | prepost_dispersion.csv |
|  |  |  | b | ACC score transitions | d2_item_transitions_fixed_bands.csv |
|  |  |  | c | LKS score transitions | d2_item_transitions_fixed_bands.csv |
|  |  |  | d | Trust-rating changes | a2_trust_changes.csv, participants.parquet, trust_delta_frequencies.csv |
|  |  |  | e | Adjusted post-trust associations | a2_trust_risk_associations.csv |
|  |  |  | f | Risk associations with within-person LKS-minus-ACC trust change | within_person_trust_contrast_risk3.csv |
|  |  |  | g | Added risk summaries | a2_trust_cv_increment.csv |
|  |  |  | h | Shape above mean | a2_shape_increment_multiplicity_sensitivity.csv, a2_trust_cv_increment.csv |
| Fig4 | `figure_4_prediction` | `presentation.v10.fig45.render_fig4` | a | Generalisation targets | m2_performance.csv |
|  |  |  | b | Matched personal-attribute increments | m2_person_increment.csv |
|  |  |  | c | Global family magnitude | m2_shap_family_importance.csv |
|  |  |  | d | Personal-attribute attribution | m2_shap_global_importance.csv |
|  |  |  | e | Held-out SHAP distribution | m2_oof_shap.parquet |
|  |  |  | f | Age dependence | m2_oof_shap.parquet, shap_age_hexbin_counts.csv |
|  |  |  | g | Driving experience dependence | m2_oof_shap.parquet, shap_experience_hexbin_counts.csv |
|  |  |  | h | LKS trust dependence | m2_oof_shap.parquet |
| Fig5 | `figure_5_profiles` | `presentation.v10.fig45.render_fig5` | a | Profile means | m2_profile_attributions.csv |
|  |  |  | b | Signed family contributions | m2_profile_attributions.csv |
|  |  |  | c | Conditions and counts | m2_profile_attributions.csv |
|  |  |  | d | One-point what-if input changes | whatif_primary.csv |
|  |  |  | e | Matched one-point what-if contrast | whatif_paired_feature.csv |
| FigS1 | `figure_s_scenarios` | `presentation.v10.schematic.render_figS1` | a | Scripted motorway event library | d2_sample_flow.csv |
| FigS2 | `figure_s_rating_procedure` | `presentation.v10.schematic.render_figS2` | a | Risk-rating interface | d2_sample_flow.csv, driver_view_screenshot.png |
|  |  |  | b | Recruitment and paired questionnaires | d2_sample_flow.csv |
| FigS3 | `figure_s_demographics` | `presentation.v10.si_a.render_demographics` | a | Age (years) distribution | d2_demographics.csv, participants.parquet |
|  |  |  | b | Driving experience (years) distribution | d2_demographics.csv, participants.parquet |
|  |  |  | c | Risk by reported gender | d2_gender_risk_descriptive.csv |
| FigS4 | `figure_s_spearman` | `presentation.v10.si_a.render_spearman` | — | Participant-level associations | d2_spearman_associations.csv |
| FigS5 | `figure_s_coverage` | `presentation.v10.si_a.render_coverage` | — | Valid participants by clip position | a2_position_means.csv |
| FigS6 | `figure_s_nonoperation` | `presentation.v10.si_a.render_nonoperation` | — | Slider-not-moved fractions by country | d2_country_coverage.csv |
| FigS7 | `figure_s_event_completeness` | `presentation.v10.si_a.render_event_completeness` | a | LC event completeness | d2_event_window_completeness.csv |
|  |  |  | b | SVM event completeness | d2_event_window_completeness.csv |
|  |  |  | c | HB event completeness | d2_event_window_completeness.csv |
|  |  |  | d | MB event completeness | d2_event_window_completeness.csv |
| FigS8 | `figure_s_parameter_profiles` | `presentation.v10.si_a.render_parameter_profiles` | a | LC: Neighbour merging distance (m) | controlled_parameter_clip_profiles.csv |
|  |  |  | b | LC: Lateral behaviour | controlled_parameter_clip_profiles.csv |
|  |  |  | c | LC: ACC style | controlled_parameter_clip_profiles.csv |
|  |  |  | d | SVM: Ego merging distance (m) | controlled_parameter_clip_profiles.csv |
|  |  |  | e | SVM: Cruising speed (km/h) | controlled_parameter_clip_profiles.csv |
|  |  |  | f | SVM: Braking (m/s²) | controlled_parameter_clip_profiles.csv |
|  |  |  | g | HB: Initial braking distance (m) | controlled_parameter_clip_profiles.csv |
|  |  |  | h | HB: Cruising speed (km/h) | controlled_parameter_clip_profiles.csv |
|  |  |  | i | HB: Braking (m/s²) | controlled_parameter_clip_profiles.csv |
|  |  |  | j | MB: Merging distance (m) | controlled_parameter_clip_profiles.csv |
|  |  |  | k | MB: Cruising speed (km/h) | controlled_parameter_clip_profiles.csv |
|  |  |  | l | MB: Braking (m/s²) | controlled_parameter_clip_profiles.csv |
| FigS9 | `figure_s_parameters_adjusted_lc` | `presentation.v10.si_a.render_adjusted_lc` | a | LC adjusted Neighbour merging distance (m) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | b | LC adjusted Lateral behaviour | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | c | LC adjusted ACC style | controlled_parameter_adjusted_sensitivity.csv |
| FigS10 | `figure_s_parameters_adjusted_svm` | `presentation.v10.si_a.render_adjusted_svm` | a | SVM adjusted Ego merging distance (m) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | b | SVM adjusted Cruising speed (km/h) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | c | SVM adjusted Braking (m/s²) | controlled_parameter_adjusted_sensitivity.csv |
| FigS11 | `figure_s_parameters_adjusted_hb` | `presentation.v10.si_a.render_adjusted_hb` | a | HB adjusted Initial braking distance (m) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | b | HB adjusted Cruising speed (km/h) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | c | HB adjusted Braking (m/s²) | controlled_parameter_adjusted_sensitivity.csv |
| FigS12 | `figure_s_parameters_adjusted_mb` | `presentation.v10.si_a.render_adjusted_mb` | a | MB adjusted Merging distance (m) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | b | MB adjusted Cruising speed (km/h) | controlled_parameter_adjusted_sensitivity.csv |
|  |  |  | c | MB adjusted Braking (m/s²) | controlled_parameter_adjusted_sensitivity.csv |
| FigS13 | `figure_s_lc_distance_sensitivity` | `presentation.v10.si_a.render_lc_distance` | a | LC neighbour merging distance: Assigned design | controlled_parameter_clip_profiles.csv |
|  |  |  | b | LC neighbour merging distance: Events 19–24 excluded | controlled_parameter_clip_profiles.csv |
| FigS14 | `figure_s_country_holdout_rmse` | `presentation.v10.si_a.render_country_rmse` | — | Country-held-out RMSE by model | d2_country_coverage.csv, m2_country_holdout_performance.csv |
| FigS15 | `figure_s_full_importance` | `presentation.v10.si_b.render_full_importance` | — | All model-feature attributions | m2_shap_global_importance.csv |
| FigS16 | `figure_s_dependence` | `presentation.v10.si_b.render_dependence` | a | Overall trust SHAP dependence | m2_oof_shap.parquet |
|  |  |  | b | ACC trust SHAP dependence | m2_oof_shap.parquet |
|  |  |  | c | Delegation SHAP dependence | m2_oof_shap.parquet |
|  |  |  | d | Supervision need SHAP dependence | m2_oof_shap.parquet |
|  |  |  | e | Non-driving activities SHAP dependence | m2_oof_shap.parquet |
| FigS17 | `figure_s_full_pair_matrix` | `presentation.v10.si_b.render_full_pair_matrix` | — | All true pair contributions | m2_global_pair_interactions.csv, m2_shap_global_importance.csv |
| FigS18 | `figure_s_pair_maps` | `presentation.v10.si_b.render_pair_maps` | a | Age by Driving experience pair contribution | m2_sampled_true_interactions.parquet |
|  |  |  | b | Age by LKS trust pair contribution | m2_sampled_true_interactions.parquet |
|  |  |  | c | Age by ACC trust pair contribution | m2_sampled_true_interactions.parquet |
| FigS19 | `figure_s_country_attributions` | `presentation.v10.si_b.render_country_attributions` | — | Family attribution by reported country | d2_country_coverage.csv, m2_country_attributions.csv, m2_shap_family_importance.csv |
| FigS20 | `figure_s_attribute_substitution` | `presentation.v10.si_b.render_substitution` | a | Correlated-attribute attribution substitution | m2_age_experience_sensitivity_attribution.csv, m2_shap_global_importance.csv |
|  |  |  | b | Held-out performance after feature removal | m2_age_experience_sensitivity_metrics.csv, m2_performance.csv |
| FigS21 | `figure_s_whatif_support` | `presentation.v10.si_b.render_whatif_support` | — | Support coverage for primary one-point what-if comparisons | whatif_support_coverage.csv |
| FigS22 | `figure_s_whatif_dose` | `presentation.v10.si_b.render_whatif_dose` | a | ACC model-response dose profile | whatif_dose.csv |
|  |  |  | b | LKS model-response dose profile | whatif_dose.csv |
| FigS23 | `figure_s_whatif_sensitivity` | `presentation.v10.si_b.render_whatif_sensitivity` | a | Overall trust support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
|  |  |  | b | ACC trust support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
|  |  |  | c | LKS trust support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
|  |  |  | d | Delegation support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
|  |  |  | e | Supervision need support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
|  |  |  | f | Non-driving activities support-threshold sensitivity | whatif_primary.csv, whatif_support_sensitivity.csv |
| FigS24 | `figure_s_robustness` | `presentation.v10.si_b.render_robustness` | a | LC sensitivity curves | a2_sensitivity_profiles.csv |
|  |  |  | b | SVM sensitivity curves | a2_sensitivity_profiles.csv |
|  |  |  | c | HB sensitivity curves | a2_sensitivity_profiles.csv |
|  |  |  | d | MB sensitivity curves | a2_sensitivity_profiles.csv |
| FigS25 | `figure_s_parameter_boxes_lc` | `presentation.v10.si_b.render_boxes_lc` | a | LC design_distance | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | b | LC lateral_behaviour | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | c | LC acc_style | parameter_boxstats.csv, parameter_paired_tests.csv |
| FigS26 | `figure_s_parameter_boxes_svm` | `presentation.v10.si_b.render_boxes_svm` | a | SVM design_distance | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | b | SVM design_speed | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | c | SVM design_braking | parameter_boxstats.csv, parameter_paired_tests.csv |
| FigS27 | `figure_s_parameter_boxes_hb` | `presentation.v10.si_b.render_boxes_hb` | a | HB design_distance | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | b | HB design_speed | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | c | HB design_braking | parameter_boxstats.csv, parameter_paired_tests.csv |
| FigS28 | `figure_s_parameter_boxes_mb` | `presentation.v10.si_b.render_boxes_mb` | a | MB design_distance | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | b | MB design_speed | parameter_boxstats.csv, parameter_paired_tests.csv |
|  |  |  | c | MB design_braking | parameter_boxstats.csv, parameter_paired_tests.csv |

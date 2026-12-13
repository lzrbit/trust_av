# Reproduction data

This folder holds everything `reproduce.py` needs. Nothing here identifies a participant directly: participants are numbered arbitrarily, and platform identifiers, timestamps, links to rows of the original export, and birth and licence years are not included (age and years of driving experience are). Countries with very few participants are kept, as in the manuscript.

## participant_data/ — pseudonymised participant-level tables (input to `reproduce.py --full`)

| File | Rows | Columns | Content |
|---|---|---|---|
| `event_assignment.parquet` | 227,220 | 6 | which of the 105 events each participant was assigned |
| `events.parquet` | 34,624 | 99 | one row per assigned participant–event sequence (34,624): scenario, event, clip-level risk ratings and validity flags, joined participant attributes |
| `participants.parquet` | 2,164 | 59 | one row per analysed participant (2,164): reported country, age, driving experience, gender, education, driving and automation-use background, the six attitudes before and after viewing, and per-person risk summaries |
| `source_participants.parquet` | 2,235 | 50 | all 2,235 respondent records before the completion and licence filters (same fields), used for the sample flow |
| `window_design.parquet` | 630 | 5 | clip positions applicable to each questionnaire event (design table, no participant data) |
| `windows.parquet` | 181,776 | 18 | one row per assigned clip rating opportunity (181,776): raw and valid risk rating, validity and missingness codes |

Field definitions follow [docs/data_schema.md](../../docs/data_schema.md) and [docs/derived_schema.json](../../docs/derived_schema.json). A risk rating of 0 means that the slider was not moved and is treated as missing; attitude ratings of 0 are valid.

## analysis_outputs/ — saved analysis results (input to `reproduce.py`)

The numeric outputs of the analysis stages from which the figures and Supplementary tables are drawn, in the folder layout the analysis code writes (`core/`, `parameters/`, `parameter_inference/`, `prepost/`, `whatif/`, `country_reference/`, `regional/`) plus five aggregate display tables in `presentation/tables/`. Two files contain one row per held-out prediction (`core/prediction/m2_oof_shap.parquet`, `core/prediction/m2_sampled_true_interactions.parquet`); all others are summaries.

| Folder | Files | Size |
|---|---|---|
| `core/prediction` | 2 | 7,027 kB |
| `core/tables` | 33 | 243 kB |
| `country_reference/tables` | 1 | 4 kB |
| `parameter_inference/tables` | 6 | 166 kB |
| `parameters/tables` | 11 | 169 kB |
| `prepost/tables` | 1 | 2 kB |
| `presentation/tables` | 5 | 24 kB |
| `regional/tables` | 10 | 48 kB |
| `whatif/tables` | 6 | 89 kB |

## reference/ — published outputs for verification

`reference/tables/` holds the 25 Supplementary tables as typeset in the manuscript; `reference/figure_pixels.json` holds a hash of the pixel content of each of the 35 published figures. `reproduce.py` compares its outputs with both.

## Source

All participant-level tables are derived from the public study dataset: He, X., Li, Z., Wang, X., Happee, R. & Wang, M. *Data and code underlying the online perceived risk study*, version 3 (4TU.ResearchData, 3 March 2026), https://doi.org/10.4121/242d9474-e522-4518-8917-8f284fc8a7a8, released under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. Changes: the questionnaire records were restructured into the tables above, participants were renumbered, and the fields listed in the first paragraph were removed. The analysis outputs were computed from these tables with the code in this repository.

## Not included

The original questionnaire export, the 10-Hz kinematic recordings of the simulations and the stimulus videos; the full study data, including the kinematic recordings, are available from the dataset above. The single stimulus frame shown in Supplementary Fig. S2a is in `presentation/assets/`.

## Licence

The files in this folder are released under CC BY 4.0; see [../LICENSE.md](../LICENSE.md).

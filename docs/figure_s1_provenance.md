# Supplementary Figures S1 and S2 provenance

From manuscript version 10 (revision of 16 November 2026), the study schematics are drawn by `presentation/v10/schematic.py`:

- Supplementary Fig. S1 (`figure_s_scenarios`, `python render_v10.py --workspace ... FigS1`) shows the four scenario types and their design factors. It is a vector drawing.
- Supplementary Fig. S2 (`figure_s_rating_procedure`, `... FigS2`) shows the driver-perspective rating interface with its 0–10 slider (panel a) and the procedure (panel b). All marks are vector drawings except one embedded raster image: an original driver-perspective screenshot of a study stimulus (IPG CarMaker rendering), read from `presentation/assets/driver_view_screenshot.png`. The screenshot is included so that Fig. S2 can be reproduced exactly; it shows third-party trademarks (IPG CarMaker) and is not covered by the repository's licences.

Main Fig. 1a, the study workflow, is drawn by `presentation/v10/workflow.py` and is entirely vector. No generative image model was used for any figure.

The figures contain no data-derived estimates. The counts used in the manuscript (2,341 starters, 2,164 retained participants, 181,776 rating opportunities, 179,966 valid ratings, 34,624 assigned and 34,566 analysed participant–event sequences) are documented in Supplementary Section S1.5 and in `outputs/core/tables/d2_sample_flow.csv`, produced by the `metadata` stage.

Version 9 used author-supplied artwork for the schematic, and version 8 a generated procedure-and-accounting figure (`presentation.figures.FigureBuilder.workflow`); that renderer is retained for the accounting identity checks it performs.

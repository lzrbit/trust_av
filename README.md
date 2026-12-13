# Shared perceived risk and trust patterns in automated driving across Europe

Code and data for the manuscript *Shared perceived risk and trust patterns in automated driving across Europe*.

2,164 licensed drivers, 2,154 of them from 23 European countries grouped into four regions (Southern, Eastern, Western and Northern Europe), rated the perceived risk of consecutive 6-s clips of scripted motorway encounters with an automated vehicle (179,966 valid ratings) and rated their trust in the overall system, adaptive cruise control (ACC) and lane-keeping support (LKS) before and after viewing. This repository reproduces every figure and table of the manuscript.

## Reproduce all figures and tables

**1. Set up the environment** (about 5 minutes). With conda:

```sh
conda env create -f environment.yml
conda activate trust_av
```

or with pip and Python 3.11:

```sh
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

LightGBM needs an OpenMP runtime (on macOS: `brew install libomp`). Figures use the Arial font; if Arial is not installed, they are drawn with a substitute font.

**2. Run one command** (about 1 minute):

```sh
python reproduce.py
```

This redraws all 35 figures (5 main, 30 supplementary) and regenerates all 25 Supplementary tables from the bundled analysis outputs, then compares them with the published versions: tables line by line and figures pixel by pixel. In our runs (macOS with Arial) all 25 tables and all 35 figures matched; with another version of the Arial font, figure pixels can differ slightly, which `reproduce.py` reports without failing. The summary is printed and saved to `work/reproduce/reproduction_report.json`; figures, standalone panels and tables are written to `work/reproduce/outputs/presentation/`.

**3. Optionally, re-run every analysis from the participant data:**

```sh
python reproduce.py --full
```

This re-runs all analysis stages (data handling, descriptive statistics, risk and trust models with held-out prediction, SHAP attribution, input-change analyses, regional comparisons, bootstrap and random-group references) from the bundled pseudonymised participant-level tables, compares every regenerated analysis output with the bundled one, and then rebuilds the figures and tables from the regenerated outputs. On an Apple M4 Pro laptop this takes about 12 minutes, most of it for the risk models. In our test, 63 of the 69 regenerated analysis outputs equalled the bundled ones (to within 1e-6; two up to the order of countries with the same sample size), and the other six, all cross-validated model-performance summaries, differed by at most 0.0025 because of differences between numerical library builds; the tables and figures drawn from them therefore differ at most in the last reported digit.

## Repository layout

| Path | Content |
|---|---|
| `reproduce.py` | one-command reproduction and verification |
| `run.py`, `analysis/` | analysis stages (`python run.py --list`) |
| `render_v10.py`, `presentation/v10/`, `presentation/v11/` | figure code; one module per figure group (`v11/regions.py` draws the regional figures), shared style in `presentation/style_v10.py` |
| `manuscript.py tables`, `presentation/tables*.py` | Supplementary tables |
| `docs/figures_and_tables.md` | number of every figure and table in the manuscript, with its output file and producer |
| `data/reproduction/` | bundled data, described in [DATA.md](data/reproduction/DATA.md) |
| `data/*.csv`, `data/aggregate/` | event design, stimulus configurations and aggregate summaries |
| `data/geo/` | country boundaries for the map of Europe (Natural Earth, public domain) |
| `config/`, `docs/` | stage registry, panel inputs ([docs/manuscript_map_v10.md](docs/manuscript_map_v10.md)), methods and data schema |
| `tests/` | smoke tests and release checks |

## Data

`data/reproduction/` contains (i) the analysis outputs from which every figure and table is drawn and (ii) pseudonymised participant-level tables (participants, events, clip-level ratings and event assignments) for a complete re-analysis. Participants are identified only by an arbitrary number; platform identifiers, timestamps, source-row links and birth and licence years are not included. The tables are derived from the public study dataset on 4TU.ResearchData ([doi:10.4121/242d9474-e522-4518-8917-8f284fc8a7a8](https://doi.org/10.4121/242d9474-e522-4518-8917-8f284fc8a7a8), CC BY 4.0), which also holds the full data, including the 10-Hz kinematic recordings; the original questionnaire export, the kinematic recordings and the stimulus videos are not part of this repository. See [DATA.md](data/reproduction/DATA.md) for files and fields.

## Analyses and manuscript sections

| Stage (`python run.py <stage>`) | Main-text content (with the related Supplementary figures and tables) |
|---|---|
| `metadata`, `describe`, `risk-distribution` | sample and rating distribution (Fig. 1b–c) |
| `parameters`, `parameter-inference` | effects of the scripted design factors (Fig. 1d) |
| `regional` | risk profiles, levels and variance shares across European regions (Fig. 2); trust changes and risk–trust associations across regions (Fig. 4) |
| `dynamics`, `country`, `country-reference` | risk profiles across clips and countries (Fig. 2f,g; Supplementary Fig. S14) |
| `prepost`, `trust-models`, `trust-contrasts`, `multiplicity`, `differential-trust`, `scenario-family` | trust changes and risk–trust associations (Fig. 3) |
| `risk-models` | prediction and attribution of perceived risk (Fig. 5) |
| `whatif` | supported changes of initial attitudes (Supplementary Fig. S25) |

[docs/figures_and_tables.md](docs/figures_and_tables.md) gives the manuscript number, output file and producer of every figure and table; the saved inputs of every panel are listed in [docs/manuscript_map_v10.md](docs/manuscript_map_v10.md).

## Tests

```sh
python tests/smoke.py          # synthetic checks of aggregation, bootstrap and attribution code
python tests/check_release.py  # guards against identifying fields or credentials in the tracked files
```

## License

- Code: MIT License ([LICENSE](LICENSE)).
- Data in `data/`, including the bundled reproduction data: CC BY 4.0 ([data/LICENSE.md](data/LICENSE.md)). The participant-level tables are adapted from the public study dataset on 4TU.ResearchData (CC BY 4.0).
- `data/geo/ne_50m_admin_0_countries.geojson` is made with Natural Earth (public domain).
- `presentation/assets/driver_view_screenshot.png` is a frame of a study stimulus rendered with IPG CarMaker and shows third-party trademarks; it is included only to reproduce Supplementary Fig. S2a and is not covered by either licence.

Fonts and Python packages are not bundled and keep their own licences.

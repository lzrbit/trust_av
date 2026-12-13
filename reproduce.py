#!/usr/bin/env python3
"""One-command reproduction of every figure and table in the manuscript.

    python reproduce.py            # all 35 figures and 25 SI tables from the bundled analysis outputs (minutes)
    python reproduce.py --full     # first re-run every analysis from the bundled participant data (hours)

The default mode redraws all figures and regenerates all Supplementary tables from the saved analysis
outputs in data/reproduction/analysis_outputs, then compares them with the published versions in
data/reproduction/reference: tables must match line for line, and figures are compared pixel by pixel.

--full first re-runs the analysis stages (data handling, models, bootstrap and permutation-type
references) from the pseudonymised participant-level tables in data/reproduction/participant_data,
compares every regenerated analysis output with the bundled one, and then draws the figures and tables
from the regenerated outputs.

Results are written to the workspace (default work/reproduce); a summary is printed and saved as
reproduction_report.json in the workspace.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = REPO / "data" / "reproduction"
STAGES = ["metadata", "describe", "risk-distribution", "dynamics", "country", "risk-models", "trust-models",
          "trust-contrasts", "multiplicity", "prepost", "parameters", "differential-trust", "scenario-family",
          "whatif", "parameter-inference", "country-reference", "regional"]
FIGURE_PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "pyarrow", "pypdf", "PIL"]
ANALYSIS_PACKAGES = ["statsmodels", "sklearn", "lightgbm", "shap", "openpyxl"]


def say(message: str) -> None:
    print(message, flush=True)


def check_environment(full: bool) -> dict:
    missing = []
    for name in FIGURE_PACKAGES + (ANALYSIS_PACKAGES if full else []):
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        raise SystemExit("Missing Python packages: " + ", ".join(missing) +
                         "\nInstall the pinned environment first (see README: conda env create -f environment.yml).")
    from matplotlib import font_manager
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        arial = True
    except ValueError:
        arial = False
    if not arial:
        say("Note: the Arial font is not installed. Figures will be drawn with a substitute font, so they "
            "will differ from the published versions pixel by pixel; tables are unaffected.")
    screenshot = (REPO / "presentation" / "assets" / "driver_view_screenshot.png").exists()
    return {"python": sys.version.split()[0], "arial": arial, "stimulus_screenshot": screenshot}


def run(command: list, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        done = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
    if done.returncode:
        raise SystemExit(f"Command failed: {' '.join(map(str, command))}\nSee {log}")


def prepare_workspace(ws: Path, full: bool) -> None:
    if ws.exists():
        shutil.rmtree(ws)
    derived = ws / "inputs" / "derived"
    derived.mkdir(parents=True)
    if full:
        for f in (DATA / "participant_data").glob("*.parquet"):
            shutil.copy2(f, derived / f.name)
        # Aggregate display tables prepared by the presentation layer (dispersions, frequencies, hexbin
        # counts); they are rebuilt from the participant data by the figure code itself where possible.
        shutil.copytree(DATA / "analysis_outputs" / "presentation", ws / "outputs" / "presentation")
    else:
        shutil.copytree(DATA / "analysis_outputs", ws / "outputs")
        shutil.copy2(DATA / "participant_data" / "participants.parquet", derived / "participants.parquet")


def compare_outputs(ws: Path) -> dict:
    """Compare regenerated analysis outputs with the bundled ones.

    Rows are aligned on the non-numeric key columns (for example country or model) when these identify
    rows uniquely. Each file is classified as identical, reordered (same values, different row order),
    equal within 1e-6, last digits (largest absolute difference at most 0.005) or different.
    """
    import numpy as np
    import pandas as pd
    result = {"identical": [], "reordered": [], "equal_within_1e-6": [], "last_digits": [], "different": [],
              "not_regenerated": [], "max_abs_difference": {}}
    for ref in sorted((DATA / "analysis_outputs").rglob("*")):
        if not ref.is_file() or ref.suffix not in (".csv", ".parquet") or "presentation" in ref.parts:
            continue
        rel = str(ref.relative_to(DATA / "analysis_outputs"))
        new = ws / "outputs" / rel
        if not new.exists():
            result["not_regenerated"].append(rel)
            continue
        read = pd.read_parquet if ref.suffix == ".parquet" else pd.read_csv
        a, b = read(ref), read(new)
        if a.equals(b):
            result["identical"].append(rel)
            continue
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            result["different"].append(rel)
            continue
        keys = [c for c in a.columns if not pd.api.types.is_numeric_dtype(a[c])]
        reordered = False
        if keys and not a.duplicated(keys).any() and not b.duplicated(keys).any():
            b2 = a[keys].merge(b, on=keys, how="left")
            reordered = not b2[keys].equals(b[keys])
            b = b2
        numeric = [c for c in a.columns if c not in keys and pd.api.types.is_numeric_dtype(a[c])]
        text_ok = all(a[c].astype(str).equals(b[c].astype(str)) for c in a.columns if c not in numeric)
        diff = 0.0
        for c in numeric:
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            both = np.isfinite(x) & np.isfinite(y)
            if (np.isfinite(x) != np.isfinite(y)).any():
                diff = np.inf
            elif both.any():
                diff = max(diff, float(np.max(np.abs(x[both] - y[both]))))
        result["max_abs_difference"][rel] = diff
        if not text_ok or diff > 0.005:
            result["different"].append(rel)
        elif diff == 0:
            result["reordered" if reordered else "identical"].append(rel)
        elif diff <= 1e-6:
            result["equal_within_1e-6"].append(rel)
        else:
            result["last_digits"].append(rel)
    return result


def verify(ws: Path, env: dict) -> dict:
    import numpy as np
    from PIL import Image
    body = lambda p: "\n".join(l for l in p.read_text().splitlines() if not l.lstrip().startswith("%"))
    tables = {"identical": [], "different": [], "missing": []}
    for ref in sorted((DATA / "reference" / "tables").glob("*.tex")):
        new = ws / "outputs" / "presentation" / "tables" / ref.name
        key = "missing" if not new.exists() else ("identical" if body(new) == body(ref) else "different")
        tables[key].append(ref.name)
    figures = {"identical": [], "different": [], "missing": []}
    reference = json.loads((DATA / "reference" / "figure_pixels.json").read_text())
    for stem, ref in reference.items():
        png = ws / "outputs" / "presentation" / "figures" / f"{stem}.png"
        if not png.exists():
            figures["missing"].append(stem)
            continue
        a = np.asarray(Image.open(png).convert("RGB"))
        same = list(a.shape) == ref["shape"] and hashlib.sha256(a.tobytes()).hexdigest() == ref["rgb_sha256"]
        figures["identical" if same else "different"].append(stem)
    notes = []
    if not env["arial"]:
        notes.append("Arial not installed: figure pixels are expected to differ.")
    if not env["stimulus_screenshot"]:
        notes.append("presentation/assets/driver_view_screenshot.png is missing: Supplementary Fig. S2a shows a "
                     "placeholder, so figure_s_rating_procedure is expected to differ.")
    return {"tables": tables, "figures": figures, "notes": notes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="re-run all analyses from the participant data first")
    ap.add_argument("--workspace", type=Path, default=REPO / "work" / "reproduce", help="output folder")
    args = ap.parse_args()
    ws = args.workspace.expanduser().resolve()
    started = time.time()
    env = check_environment(args.full)
    say(f"Workspace: {ws}")
    prepare_workspace(ws, args.full)
    report = {"mode": "full" if args.full else "figures_and_tables", "environment": env}
    if args.full:
        for i, stage in enumerate(STAGES, 1):
            t0 = time.time()
            say(f"[{i}/{len(STAGES)}] analysis stage {stage} ...")
            run([sys.executable, "run.py", "--workspace", str(ws), "--data-dir", str(ws / "inputs" / "derived"), stage],
                ws / "logs" / f"run_{stage}.log")
            say(f"      done in {time.time() - t0:.0f} s")
        say("Comparing regenerated analysis outputs with the bundled outputs ...")
        report["analysis_outputs"] = compare_outputs(ws)
        # Inputs the analyses did not regenerate (if any) are taken from the bundle so that every figure renders.
        for rel in report["analysis_outputs"]["not_regenerated"]:
            target = ws / "outputs" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DATA / "analysis_outputs" / rel, target)
    say("Drawing all 35 figures ...")
    run([sys.executable, "render_v10.py", "--workspace", str(ws)], ws / "logs" / "figures.log")
    say("Building all 25 Supplementary tables ...")
    run([sys.executable, "manuscript.py", "--workspace", str(ws), "tables"], ws / "logs" / "tables.log")
    report.update(verify(ws, env))
    report["minutes"] = round((time.time() - started) / 60, 1)
    (ws / "reproduction_report.json").write_text(json.dumps(report, indent=2) + "\n")

    t, f = report["tables"], report["figures"]
    say("")
    say(f"Supplementary tables : {len(t['identical'])}/25 identical to the published versions"
        + (f"; different: {', '.join(t['different'])}" if t["different"] else "")
        + (f"; missing: {', '.join(t['missing'])}" if t["missing"] else ""))
    say(f"Figures              : {len(f['identical'])}/35 pixel-identical to the published versions"
        + (f"; different: {', '.join(f['different'])}" if f["different"] else "")
        + (f"; missing: {', '.join(f['missing'])}" if f["missing"] else ""))
    if args.full:
        a = report["analysis_outputs"]
        say(f"Analysis outputs     : {len(a['identical'])} identical, {len(a['reordered'])} identical up to row order, "
            f"{len(a['equal_within_1e-6'])} equal within 1e-6, {len(a['last_digits'])} differ only in the last digits "
            f"(largest difference {max([v for v in a['max_abs_difference'].values() if v <= 0.005] or [0]):.4f}), "
            f"{len(a['different'])} different, {len(a['not_regenerated'])} taken from the bundle")
        say("In --full mode, tables and figures that depend on re-fitted models can differ in the last digits from "
            "the published versions (different library builds); see the README.")
    for note in report["notes"]:
        say("Note: " + note)
    say(f"Outputs: {ws / 'outputs' / 'presentation'}   ({report['minutes']} min)")
    failed = t["missing"] or f["missing"] or (not args.full and t["different"])
    if args.full:
        failed = failed or report["analysis_outputs"]["different"]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

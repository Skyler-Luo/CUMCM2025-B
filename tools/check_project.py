"""Offline, read-only release checks. Run from any working directory with Python 3.11."""
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "v2_research" / "results"
C = ROOT / "comparison" / "results"
sys.path.insert(0, str(R.parent / "src"))
from optics import ANGLES, MAT, blocked_splits, load_raw, working_band


def check_links():
    docs = [ROOT / d / "README.md" for d in ("", "v1_competition", "v2_research", "comparison", "data")]
    checked = 0
    for doc in docs:
        content = doc.read_text(encoding="utf-8")
        for target in re.findall(r'\]\(([^)]+)\)', content):
            uri = urlsplit(target)
            if uri.scheme in ("http", "https", "mailto"):
                continue
            path = (doc.parent / unquote(uri.path)).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), (doc, target)
            # Windows is case insensitive. GitHub paths are not.
            current = ROOT
            for part in path.relative_to(ROOT).parts:
                assert part in {entry.name for entry in current.iterdir()}, (doc, target)
                current = current / part
            if uri.fragment and path.suffix == ".md":
                heading = unquote(uri.fragment)
                assert re.search(r"^#+ +" + re.escape(heading) + r"\s*$",
                                 path.read_text(encoding="utf-8"), flags=re.M), target
            checked += 1
    print(f"Checked {checked} local document links.")


def check_archive():
    records = (ROOT / "data/SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(records) == 6
    for record in records:
        digest, path = record.split("  ")
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    v, Y = load_raw()
    assert Y.shape == (4, 7469) and (Y[1] > 100).sum() == 262
    for i, y in enumerate(Y, 1):
        csv = pd.read_csv(ROOT / f"data/csv/附件{i}.csv")
        np.testing.assert_allclose(csv.to_numpy().T, [v, y], atol=1e-10, rtol=0)
    for name in ("overview", "validation", "comparison", "sensitivity"):
        assert (ROOT / f"assets/{name}.png").read_bytes().startswith(b"\x89PNG")
    print("Original PDFs, four workbooks, CSV data and preview images verified.")
    return v, Y


def check_parameters():
    param = pd.read_csv(C / "v1_parameters.csv")
    passive = pd.read_csv(C / "passive_parameters.csv")
    assert param.converged.all() and passive.converged.all()
    assert len(param) == 62 and len(passive) == 52
    assert len(json.loads((C / "controls.json").read_text(encoding="utf-8"))) == 104
    q2 = param.query("protocol == 'extrema'")
    mean = np.average(q2.d, weights=1 / q2.sigma_d**2)
    np.testing.assert_allclose(mean, 7.6886, atol=.0001)
    summary = pd.read_csv(C / "thickness.csv", dtype={"angle": str})
    joint = summary.query("angle == 'joint'")
    assert len(summary) == 9 and len(joint) == 3
    np.testing.assert_allclose(joint.query("question == 2").v1_native_um.item(), mean)
    np.testing.assert_allclose(joint.v2_joint_um, [7.380050586, 7.380249728, 3.406666070],
                               atol=1e-5, rtol=0)
    for r in summary.query("question == 3 and angle != 'joint'").itertuples():
        match = param[(param.material == r.material) & (param.angle == int(r.angle))]
        for key, value in [("native", r.v1_native_um), ("matched", r.v1_matched_um),
                           ("paper_bounds", r.v1_paper_bounds_um)]:
            np.testing.assert_allclose(match[match.protocol == key].d.item(), value, atol=1e-8)
    boot = pd.read_csv(C / "v1_bootstrap.csv")
    assert len(boot) == 20 and boot.accepted.between(10,50).all()
    for row in boot.itertuples():
        native = param[(param.protocol=="native") & (param.angle==row.angle) & (param.material==row.material)]
        np.testing.assert_allclose(row.point, native[row.parameter].item(), rtol=1e-10)
    p = pd.read_csv(C / "passivity.csv").query("model == 'passive'")
    assert len(p) == 3 and p.max_difference.max() < 1e-12 and p.max_R.max() <= 1
    print("Parameter files, bootstrap and transfer-matrix checks passed.")


def check_predictions(v, Y):
    scores = pd.read_csv(C / "scores.csv", dtype={"angle": str})
    folds = pd.read_csv(C / "folds.csv", dtype={"angle": str})
    html = (R.parent / "interactive/explore.html").read_text(encoding="utf-8")
    data = json.loads(html.split('id="spectra">', 1)[1].split("</script>", 1)[0])
    np.testing.assert_allclose(data["nu"], v, rtol=0, atol=1e-7)
    summaries = scores.set_index(["material","width","model","angle"])
    assert summaries.index.is_unique
    count = 0
    for j, mat in enumerate(MAT):
        keep = working_band(v, mat)
        x, y = v[keep], Y[2*j:2*j+2, keep]
        ref = pd.read_csv(C / f"{mat}_predictions.csv")
        np.testing.assert_allclose(ref.wavenumber_cm, x, atol=1e-8, rtol=0)
        for width in (0,100,180):
            if width:
                tab = pd.read_csv(R / f"{mat}_cv{width}.csv")
                coverage = np.zeros(x.size, dtype=int)
                for k, train, test in blocked_splits(x, width):
                    np.testing.assert_array_equal(test, tab.fold == k)
                    coverage += test
                    # Independently check the minimum separation in physical units.
                    nearest = np.searchsorted(x[test], x[train])
                    for step in (0,-1):
                        idx = np.clip(nearest+step, 0, test.sum()-1)
                        assert np.min(np.abs(x[test][idx]-x[train])) >= 10
                    group = folds[(folds.material==mat) & (folds.width==width) & (folds.fold==k)]
                    assert len(group)==30 and (group.train_grid_n==train.sum()).all()
                    assert (group[group.angle=="joint"].n==2*test.sum()).all()
                np.testing.assert_array_equal(coverage, np.ones_like(coverage))
            else:
                tab = pd.read_csv(R / f"{mat}_spectra.csv").query("used == 1")
            modes = {"multi":"v2_multi", "two":"v2_two", "v1":"v1", "v2_single":"v2_single",
                     "passive":"passive"}
            if not width:
                modes["v1_native"]="v1_native"
                if mat == "Si":
                    modes["paper"]="paper"
            for key, model in modes.items():
                predictions = []
                for i, angle in enumerate(ANGLES):
                    lines = data[mat][str(angle)]["lines"]
                    if key in ("multi", "two"):
                        p = tab[f"{key}{angle}" if width else f"{key}_fit_{angle}"].to_numpy()
                    else:
                        p = ref[f"{key}_{width}_{angle}"].to_numpy()
                    predictions.append(p)
                    packed = np.asarray(lines[f"{key}_{width}"], dtype=float)
                    np.testing.assert_array_equal(np.isfinite(packed), keep)
                    np.testing.assert_allclose(packed[keep], p, atol=1e-8, rtol=0)
                    np.testing.assert_allclose(lines["obs"], Y[2*j+i], atol=1e-7, rtol=0)
                for angle, sl in [("10",slice(0,1)),("15",slice(1,2)),("joint",slice(None))]:
                    target = summaries.loc[(mat,width,model,angle)]
                    errors = y[sl] - np.array(predictions)[sl]
                    assert target.n == errors.size
                    np.testing.assert_allclose([target.mae,target.rmse,target.max_abs],
                        [np.mean(abs(errors)),np.mean(errors**2)**.5,np.max(abs(errors))],
                        atol=1e-6,rtol=0)
                    count += 1
    print(f"All paired folds, guard bands, standalone spectra and {count} score rows verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run checks without Python's -O flag.")
    check_links()
    v, Y = check_archive()
    check_parameters()
    check_predictions(v, Y)

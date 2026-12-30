"""Score saved parameters against raw XLSX values. No optimizer is run here."""
import json

from fit_v1 import (ANGLES, MAT, OUT, HERE, BASE, FullSpectrumAnalyzer,
                    PassiveMatrixAnalyzer, blocked_splits, load_raw, working_band)
from fit_controls import cases

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from optics import reflect, score
from run import save

V2 = BASE / "v2_research" / "results"
VARIABLES = ["d", "N_epi", "gamma_epi", "N_sub", "gamma_sub"]


def read_v2(name):
    return pd.read_csv(V2 / f"{name}.csv", float_precision="round_trip")


def split(v, width):
    if width:
        yield from blocked_splits(v, width)
    else:
        yield -1, np.ones(len(v), bool), np.ones(len(v), bool)


def thickness_table(paper, original, passive):
    """Align estimates by measurement. Keep joint results on their own rows."""
    joint = read_v2("joint").query("angle == 'joint'")
    single = read_v2("single")
    extrema = original.query("protocol == 'extrema'")
    rows = []
    for entry in paper.itertuples():
        mat, angle, question = entry.material, entry.angle, entry.question
        feedback = int(question == 3)
        row = dict(question=question, material=mat, angle=angle, attachment=None, v1_paper_um=entry.d_um,
                   v1_paper_sigma_um=entry.sigma_um)
        if angle == "joint":
            row["v1_native_um"] = np.average(extrema.d, weights=1 / extrema.sigma_d**2)
        else:
            a = int(angle)
            row["attachment"] = 2 * MAT.index(mat) + ANGLES.index(a) + 1

            def get_d(frame, method):
                sel = (frame.material == mat) & (frame.angle == a) & (frame.protocol == method)
                return frame.loc[sel, "d"].item()
            row["v1_native_um"] = get_d(original, "extrema" if question == 2 else "native")
            if question == 3:
                row["v1_paper_bounds_um"] = get_d(original, "paper_bounds")
                row["v1_matched_um"] = get_d(original, "matched")
                row["passive_um"] = get_d(passive, "matched")
            sel = (single.material == mat) & (single.feedback == feedback) & (single.angle == a)
            row["v2_single_um"] = single.loc[sel, "d_um"].item()
        rows.append(row)
    for entry in joint.itertuples():
        if entry.material == "Si" and not entry.feedback:
            continue  # The Si two-beam fit is an ablation only.
        if entry.feedback:
            rows.append(dict(question=3, material=entry.material, angle="joint", v2_joint_um=entry.d_um))
        else:
            q2 = next(r for r in rows if r["angle"] == "joint" and r["question"] == 2)
            q2["v2_joint_um"] = entry.d_um
    return sorted(rows, key=lambda r: (r["question"], MAT.index(r["material"]), r["angle"]))


def replay_v1(mat, v, width, table, klass):
    engine = klass(mat.lower())
    pred = np.full((2, v.size), np.nan)
    ids = table[(table.material == mat) & (table.width == width)]
    for fold, train, test in split(v, width):
        for i, angle in enumerate(ANGLES):
            rows = ids[(ids.angle == angle) & (ids.fold == fold)]
            assert len(rows) == 1 and rows.converged.all()
            row = rows.iloc[0]
            if row.protocol not in ("native", "paper_bounds"):
                assert row.n_fit == len(v[train][::6 if width else 1])
                assert not row.wavelet
            pred[i, test] = 100 * engine.forward_model(v[test], row[VARIABLES].to_dict(), angle)
    return pred


def replay_controls(mat, v, width, params):
    predictions = {}
    for fold, train, test in split(v, width):
        for name, cfg, angles in cases(mat):
            r = params[mat, width, fold, name, angles]
            assert r["n_train"] == train.sum()
            h = reflect(v[test], r["params"], cfg, angles)
            out = predictions.setdefault(name, np.full((2, len(v)), np.nan))
            for row, angle in enumerate(angles):
                out[ANGLES.index(angle), test] = h[row]
    return predictions


def load_v2(mat, v, y, width):
    if width:
        tab = read_v2(f"{mat}_cv{width}")
        for k, _, test in split(v, width):
            np.testing.assert_array_equal(tab.fold == k, test)
        tag = ""
        methods = ["two", "multi", "multi_slack", "multi_constant_gain", "multi_sharp"]
    else:
        tab = read_v2(f"{mat}_spectra").query("used == 1")
        tag = "_fit_"
        methods = ["two", "multi"]
    np.testing.assert_allclose(tab.wavenumber_cm, v, rtol=0, atol=1e-8)
    obs = "obs" if width else "obs_"
    np.testing.assert_allclose(tab[[f"{obs}{i}" for i in ANGLES]].to_numpy().T, y,
                               rtol=0, atol=1e-7)
    return {f"v2_{key}": tab[[f"{key}{tag}{i}" for i in ANGLES]].to_numpy().T for key in methods}


def paper_predictions(mat, v, paper):
    """Only Si has all five printed parameters in section 5.3.6."""
    engine = FullSpectrumAnalyzer(mat.lower())
    predictions = []
    for angle in ANGLES:
        r = paper[(paper.material == mat) & (paper.question == 3) & (paper.angle == str(angle))]
        values = r.rename(columns={"d_um": "d"})[VARIABLES].iloc[0]
        if values.isna().any():
            return None
        predictions.append(100 * engine.forward_model(v, values.to_dict(), angle))
    return np.array(predictions)


def valley_rows(v, curves):
    """Detect troughs before restricting their centers to the diagnostic window."""
    for model, pred in curves.items():
        for angle, row in zip(ANGLES, pred):
            troughs = v[find_peaks(-row, prominence=.3, distance=180)[0]]
            centers = troughs[(troughs >= 1600) & (troughs <= 3110)]
            spacing = np.diff(centers)
            yield dict(model=model, angle=angle, n_valleys=len(centers),
                       mean_spacing_cm=spacing.mean() if len(spacing) else None,
                       centers_cm=" ".join(f"{c:.4f}" for c in centers))


def metrics(mat, width, y, curves, mask):
    for name, h in curves.items():
        if h.shape != y.shape or not np.isfinite(h).all():
            raise RuntimeError(f"Incomplete predictions for {mat} {width} {name}")
        for i, angle in enumerate((*ANGLES, "joint")):
            idx = slice(None) if angle == "joint" else slice(i, i+1)
            truth, pred = y[idx][:, mask], h[idx][:, mask]
            yield dict(material=mat, width=width, model=name, angle=angle, n=truth.size,
                       **score(truth, pred))


def check_passivity():
    """Check a counterexample on an artificial passive film using independent Fresnel algebra."""
    v = np.arange(450., 4001.)
    a = np.deg2rad(10)
    sim = FullSpectrumAnalyzer("si")
    for k in (0., .1, .2):
        film = np.full(v.shape, 2 + 1j*k)
        sub = np.full(v.shape, 3 + .5j*k)
        q0 = np.cos(a)
        q1 = np.sqrt(film**2 - np.sin(a)**2)
        q2 = np.sqrt(sub**2 - np.sin(a)**2)
        r01, r12 = (q0-q1)/(q0+q1), (q1-q2)/(q1+q2)
        B = r12 * np.exp(4j * np.pi * 5e-4 * v * q1)
        reference = abs((r01+B)/(1+r01*B))**2
        for label, n, m in [("v1", film, sub), ("passive", film.conj(), sub.conj())]:
            R = sim.transfer_matrix_single_layer(v, 5, n, m, 10)
            if label == "passive" or not k:
                np.testing.assert_allclose(R, reference, atol=1e-12, rtol=0)
                assert np.max(R) <= 1
            elif not (R > 1).any():
                raise AssertionError("Recheck the sign convention of the V1 implementation.")
            yield dict(model=label, kappa=k, n_grid=len(v), count_R_above_one=(R > 1).sum(),
                       max_R=R.max(), max_difference=np.max(abs(R-reference)))


def main():
    paper = pd.read_csv(HERE / "paper_values.csv", dtype={"angle": str})
    original, passive = [pd.read_csv(OUT / f"{name}_parameters.csv", float_precision="round_trip")
                         for name in ("v1", "passive")]
    save(OUT, "thickness", thickness_table(paper, original, passive))
    controls = json.loads((OUT / "controls.json").read_text(encoding="utf-8"))
    params = {(r["material"], r["width"], r["fold"], r["model"], tuple(r["angles"])): r
              for r in controls}
    v, Y = load_raw()
    scores, folds, troughs = [], [], []
    for j, mat in enumerate(MAT):
        use = working_band(v, mat)
        a, y = v[use], Y[2*j:2*j+2, use]
        output = {"wavenumber_cm": a}
        for width in (0, 100, 180):
            protocol = "cv" if width else "matched"
            curves = {
                "v1": replay_v1(mat, a, width, original[original.protocol == protocol],
                                FullSpectrumAnalyzer),
                "passive": replay_v1(mat, a, width, passive, PassiveMatrixAnalyzer),
                **load_v2(mat, a, y, width), **replay_controls(mat, a, width, params)
            }
            if not width:
                curves["v1_native"] = replay_v1(mat, a, 0, original.query("protocol == 'native'"),
                                                FullSpectrumAnalyzer)
                curves["v1_paper_bounds"] = replay_v1(mat, a, 0, original.query("protocol == 'paper_bounds'"),
                                                      FullSpectrumAnalyzer)
                h = paper_predictions(mat, a, paper)
                if h is not None:
                    curves["paper"] = h
                if mat == "Si":
                    names = ["paper", "v1_native", "v1", "passive", "v2_multi"]
                    troughs.extend(valley_rows(a, {"obs": y, **{k: curves[k] for k in names}}))
            else:
                for fold, train, test in split(a, width):
                    for row in metrics(mat, width, y, curves, test):
                        folds.append(dict(fold=fold, train_grid_n=int(train.sum()), **row))
            scores.extend(metrics(mat, width, y, curves, np.ones(a.size, bool)))
            for key in ("v1", "paper", "v1_native", "passive", "v2_single"):
                if key in curves:
                    for angle, pred in zip(ANGLES, curves[key]):
                        output[f"{key}_{width}_{angle}"] = pred
        save(OUT, f"{mat}_predictions", output)
    save(OUT, "scores", scores)
    save(OUT, "folds", folds)
    save(OUT, "periods", troughs)
    save(OUT, "passivity", list(check_passivity()))
    summary = pd.DataFrame(scores).query("angle == 'joint'")
    print(summary.pivot(index="model", columns=["material", "width"], values="mae").round(4))


if __name__ == "__main__":
    main()

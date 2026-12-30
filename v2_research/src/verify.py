"""Extra diagnostics on the results produced by run.py. No new experimental inputs."""
import json
import hashlib

from run import save
import numpy as np
import pandas as pd
from optics import ANGLES, DATA, MAT, ROOT, Config, fit, load_raw, reflect, scan, score, working_band

OUT = ROOT / "results"


def valley_shape():
    """940 cm^-1 附近硅深谷的局部形状。只插值两个半深交点，不平滑。"""
    data = pd.read_csv(OUT / "Si_spectra.csv")
    nu = data.wavenumber_cm.to_numpy()
    rows = []
    for angle in ANGLES:
        for kind in ["obs", "two_fit", "multi_fit"]:
            R = data[f"{kind}_{angle}"].to_numpy()

            def extreme(lo, hi, sign=1):
                ii = np.flatnonzero((nu >= lo) & (nu <= hi))
                return ii[np.argmax(sign * R[ii])]

            left = extreme(675, 805)
            right = extreme(1040, 1200)
            center = extreme(840, 1040, -1)
            envelope = np.interp(nu, nu[[left, right]], R[[left, right]])
            y = R - (R[center] + envelope) / 2
            i = np.flatnonzero((nu < nu[center]) & (y >= 0))[-1]
            j = np.flatnonzero((nu > nu[center]) & (y >= 0))[0]
            x1 = np.interp(0, y[[i + 1, i]], nu[[i + 1, i]])
            x2 = np.interp(0, y[[j - 1, j]], nu[[j - 1, j]])
            width = (x2 - x1) / (nu[right] - nu[left])
            rows.append(dict(angle=angle, kind=kind, left=nu[left], right=nu[right],
                             center=nu[center], minimum=R[center], half_left=x1,
                             half_right=x2, ratio=width,
                             q_approx=np.tan(np.pi * (.25 - width / 2))))
    save(OUT, "valley", rows)


def audit_saved():
    manifest = pd.read_csv(OUT / "input_audit.csv")
    for f in manifest.itertuples():
        assert hashlib.sha256((DATA / f.file).read_bytes()).hexdigest() == f.sha256
    cv = pd.read_csv(OUT / "cv.csv")
    for mat in MAT:
        for width in (100, 180):
            t = pd.read_csv(OUT / f"{mat}_cv{width}.csv")
            for row in cv[(cv.material == mat) & (cv.width == width) & (cv.band == 'all')].itertuples():
                y = t[["obs10", "obs15"]].to_numpy().T
                h = t[[row.model + "10", row.model + "15"]].to_numpy().T
                z = score(y, h)
                np.testing.assert_allclose([row.mae, row.rmse], [z["mae"], z["rmse"]], atol=1e-7)


def remove_feedback(v, y, full):
    """用多束模型估计高阶贡献，扣除后用双束模型重估，作为内部一致性校验。"""
    cfg = Config("SiC")
    two = Config("SiC", 0)
    diff = reflect(v, full, cfg) - reflect(v, full, two)
    corrected = y - diff
    result = {"cm_inv": v}
    rows = []
    for i, a in enumerate(ANGLES):
        result[f"higher_{a}"] = diff[i]
        result[f"corrected_{a}"] = corrected[i]
        p, _ = fit(v, corrected[i:i+1], two, full["d"], (a,))
        rows.append(dict(angle=a, d_um=p["d"], correction_rms=np.mean(diff[i]**2)**.5))
    p, _ = fit(v, corrected, two, full["d"])
    rows.append(dict(angle="joint", d_um=p["d"], correction_rms=np.mean(diff**2)**.5))
    save(OUT, "SiC_correction", result)
    save(OUT, "SiC_corrected_fits", rows)


def transfer(v, Y):
    """Exploratory only. Learn a phase-path offset from the OTHER material.
    Both wafers exclude the test frequencies and their guard intervals.
    Positive and reversed signs are tested with the same degrees of freedom.
    """
    rows = []
    for mat in MAT:
        j = MAT.index(mat)
        sel, other = working_band(v, mat), working_band(v, MAT[1-j])
        y, z = Y[2*j:2*j+2], Y[2*(1-j):2*(1-j)+2]
        for width in (100, 180):
            result = {k: np.full(y.shape, np.nan) for k in (-1, 0, 1)}
            learned = []
            labels = np.floor((v - 450) / width).astype(int)
            for fold in range(6):
                test = (labels % 6 == fold)
                train = ~test
                for k in np.unique(labels[test & (v >= 450) & (v <= 4000)]):
                    lo = 450 + k*width
                    train &= (v < lo - 10) | (v >= lo + width + 10)
                src, dest = other & train, sel & train
                cfg = Config(MAT[1-j], angle_slack=True)
                d, p = scan(v[src], z[:, src], cfg, step=.04, stride=12)
                learned_params, _ = fit(v[src], z[:, src], cfg, d[p.mean(0).argmax()], stride=6)
                learned.append(learned_params["delta"])
                d, p = scan(v[dest], y[:, dest], Config(mat), step=.04, stride=12)
                d0 = d[p.mean(0).argmax()]
                for sign in result:
                    cfg = Config(mat, fixed_delta=learned[-1]*sign)
                    opt, _ = fit(v[dest], y[:, dest], cfg, d0, stride=6)
                    result[sign][:, test & sel] = reflect(v[test & sel], opt, cfg)
            for sign, h in result.items():
                rows.append(dict(source=MAT[1-j], target=mat, width=width, sign=sign,
                                 delta_min=min(learned), delta_max=max(learned),
                                 **score(y[:, sel], h[:, sel])))
    save(OUT, "angle_transfer", rows)


def main():
    audit_saved()
    valley_shape()
    v, Y = load_raw()
    prm = json.loads((OUT / "parameters.json").read_text(encoding="utf-8"))
    rows, wide = [], []
    for j, mat in enumerate(MAT):
        keep = working_band(v, mat)
        a, y = v[keep], Y[2*j:2*j+2, keep]
        if j == 0:
            remove_feedback(a, y, prm[mat]["multi"])
        d, s = scan(a, y, Config(mat), upper=250, stride=4)
        d0 = d[s.mean(axis=0).argmax()]
        wide.append(dict(material=mat, peak_um=d0, best=s.mean(0).max(),
                         max_above40=s.mean(0)[d >= 40.01].max()))
        for mode, name in enumerate(("two", "multi")):
            cfg = Config(mat, mode)
            h, opt, gain, loop = reflect(a, prm[mat][name], cfg, details=True)
            assert np.all(gain > 0) and np.all(loop < 1)
            if mode == 1:
                assert np.min(opt) >= 0 and np.max(opt) <= 100
            saved = pd.read_csv(OUT / f"{mat}_spectra.csv")
            np.testing.assert_array_equal(keep.astype(int), saved.used)
            for i, angle in enumerate(ANGLES):
                np.testing.assert_allclose(h[i], saved.loc[keep, f"{name}_fit_{angle}"], atol=1e-7)
            for F, S, g in [(.03, 14 if j else 1, .45), (.25, 7 if j else 3, .18),
                            (.1, 22 if j else .5, 1.), (.02, 11 if j else 1, .65)]:
                start = dict(F=F, S=S, g=g)
                p, loss = fit(a, y, cfg, d0, stride=5, start=start)
                rows.append(dict(material=mat, feedback=mode, **start, d_um=p["d"], cost=loss))
    save(OUT, "wide_scan", wide)
    save(OUT, "carrier_starts", rows)
    transfer(v, Y)
    print("Data, predictions and CV error checks passed. Extra diagnostics saved.")


if __name__ == "__main__":
    main()

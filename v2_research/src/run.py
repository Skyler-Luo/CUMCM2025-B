"""Recompute the paper-independent solution. Usage: python v2_research/src/run.py"""
import argparse
import hashlib
import json
import os
import platform
from dataclasses import asdict, replace
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import openpyxl
import pandas as pd
import scipy

from optics import (ANGLES, DATA, MAT, ROOT, Config, blocked_splits, candidates, fit, load_raw,
                    reflect, scan, score, working_band)


def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", encoding="utf-8-sig",
                              index=False, float_format="%.10g")


def audit(out, v, Y):
    rows = []
    for i, y in enumerate(Y):
        mat = MAT[i // 2]
        f = DATA / f"附件{i + 1}.xlsx"
        high = v[y > 100]
        rows.append(dict(file=f.name, material=mat, angle=ANGLES[i % 2], n=v.size,
                         used=int(working_band(v, mat).sum()), min_cm=v.min(), max_cm=v.max(),
                         step_cm=np.median(np.diff(v)), zero=int((y == 0).sum()),
                         max_percent=y.max(), over_100=len(high),
                         first_over_100=high.min() if len(high) else None,
                         last_over_100=high.max() if len(high) else None,
                         sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    save(out, "input_audit", rows)


def optimize_main(out, mat, v, y):
    """Profile all starting points on a subsample, then refine the best on every point."""
    cfg = Config(mat)
    grid, s = scan(v, y, cfg)
    seed = candidates(grid, s)
    save(out, f"{mat}_scan", dict(d_um=grid, angle10=s[0], angle15=s[1], joint=s.mean(0)))
    rows, fits = [], {}
    for mode in (0, 1):
        model = replace(cfg, feedback=mode)
        trials = []
        for d0 in seed:
            try:
                p, loss = fit(v, y, model, d0, stride=12)
            except RuntimeError as err:
                rows.append(dict(feedback=mode, start_um=d0, status=str(err)))
                continue
            trials.append((loss, p))
            rows.append(dict(feedback=mode, start_um=d0, final_um=p["d"],
                             subsample_cost=loss, status="converged"))
        if not trials:
            raise RuntimeError("所有起点均未收敛")
        winner = min(trials, key=lambda item: item[0])[1]
        p, loss = fit(v, y, model, winner["d"], start=winner)
        print(f"{mat} feedback={mode} shared d={p['d']:.6f} µm, cost={loss:.6g}", flush=True)
        fits[mode] = p
    save(out, f"{mat}_starts", rows)
    return fits, seed[0]


def measurements(out, mat, v, y, keep, fits):
    """原始、光学及经标定的预测分开保存。频带以外不参与任何拟合指标。"""
    a, b = v[keep], y[:, keep]
    summary, segments = [], []
    pred = dict(wavenumber_cm=v, used=keep.astype(int))
    for i, angle in enumerate(ANGLES):
        pred[f"obs_{angle}"] = y[i]
    for mode, p in fits.items():
        cfg = Config(mat, mode)
        h, true, gain, q = reflect(a, p, cfg, details=True)
        tag = "two" if not mode else "multi"
        for i, angle in enumerate(ANGLES):
            for name, values in [("fit", h), ("optical", true), ("gain", gain),
                                 ("loop", q), ("res", b - h)]:
                col = np.full_like(v, np.nan, dtype=float)
                col[keep] = values[i]
                pred[f"{tag}_{name}_{angle}"] = col
        for i, angle in enumerate((*ANGLES, "joint")):
            sl = slice(None) if angle == "joint" else slice(i, i + 1)
            summary.append(dict(material=mat, feedback=mode, angle=angle, d_um=p["d"],
                                n=b[sl].size, **score(b[sl], h[sl])))
        if mode:
            # 真正的单因素消融。固定所有参数，只关掉往返项。
            two = reflect(a, p, replace(cfg, feedback=0))
            bands = [(450, 750), (1050, 1600), (1600, 4000)] if mat == "SiC" else [
                (450, 1100), (1100, 1600), (1600, 4000)]
            for lo, hi in bands:
                use = (a >= lo) & (a <= hi)
                change = h[:, use] - two[:, use]
                segments.append(dict(material=mat, low=lo, high=hi, n=change.size,
                                     q_med=np.median(q[:, use]), q_max=q[:, use].max(),
                                     delta_rms=np.sqrt(np.mean(change**2)),
                                     delta_max=abs(change).max()))
    save(out, f"{mat}_spectra", pred)
    return summary, segments


def blocked_cv(out, mat, v, y, nfold=6, gap=10.0):
    """两个角度同时留出相同的波段，训练集独立初始化。每个测试样本只评价一次。"""
    rows, individual = [], []
    for width in (100, 180):
        folds = np.full(v.size, -1, dtype=int)
        configs = {
            "two": Config(mat, 0), "multi": Config(mat, 1),
            "two_slack": Config(mat, 0, angle_slack=True),
            "multi_slack": Config(mat, 1, angle_slack=True),
            "multi_constant_gain": Config(mat, 1, degree=0),
            "multi_sharp": Config(mat, 1, rough=False),
        }
        predictions = {name: np.full_like(y, np.nan) for name in configs}
        for fold, train, test in blocked_splits(v, width, nfold, gap):
            folds[test] = fold
            va, ya = v[train], y[:, train]
            grid, s = scan(va, ya, Config(mat), step=.04, stride=12)
            d0 = grid[s.mean(0).argmax()]
            for name, cfg in configs.items():
                # 确定性子采样缩短计算时间，每个留出波段仍按原始采样密度计分。
                p, _ = fit(va, ya, cfg, d0, stride=6)
                ht = reflect(v[test], p, cfg)
                predictions[name][:, test] = ht
                individual.append(dict(material=mat, width=width, fold=fold, model=name,
                                       train_grid_n=va.size, test_grid_n=int(test.sum()),
                                       start_um=d0, d_um=p["d"], **score(y[:, test], ht)))
        for name, h in predictions.items():
            if not np.isfinite(h).all():
                raise RuntimeError("留出预测缺失")
            for band, use in [("all", v > 0), ("low", v < 1600), ("high", v >= 1600)]:
                rows.append(dict(material=mat, width=width, model=name, band=band,
                                 **score(y[:, use], h[:, use])))
        save(out, f"{mat}_cv{width}", dict(
            wavenumber_cm=v, fold=folds, obs10=y[0], obs15=y[1],
            **{f"{k}{angle}": h[i] for k, h in predictions.items()
               for i, angle in enumerate(ANGLES)}))
        print(f"{mat} paired CV, {width} cm^-1 completed", flush=True)
    return rows, individual


def changes(cfg, v):
    """预先声明材料、仪器、频段、损失函数的替代设定。不是概率抽样。"""
    mat = cfg.material
    keep = working_band(v, mat)
    yield "reference", cfg, keep
    for key, opt in [
        ("constant_gain", dict(degree=0)), ("linear_gain", dict(degree=1)),
        ("no_film_Drude", dict(fit_carrier=False)), ("no_envelope", dict(rough=False)),
        ("gamma_f30", dict(gamma_f=30)), ("gamma_f500", dict(gamma_f=500)),
        ("robust_0.1", dict(f_scale=.1)), ("robust_0.5", dict(f_scale=.5)),
        ("angle_minus1", dict(tilt=-1.)), ("angle_plus1", dict(tilt=1.)),
        ("s_only", dict(eta_s=1.)), ("p_only", dict(eta_s=0.)),
        ("angle_slack", dict(angle_slack=True))]:
        yield key, replace(cfg, **opt), keep
    yield "upper_3500", cfg, keep & (v <= 3500)
    yield "lower_500", cfg, keep & (v >= 500)
    if mat == "SiC":
        for key, opts in [
            ("eps_6.36", dict(eps_inf=6.36)), ("eps_6.78", dict(eps_inf=6.78)),
            ("oscillator_B", dict(to=796, lo=971, damping=3)),
            ("6H_like", dict(eps_inf=6.3, to=797, lo=972, damping=4.7)),
            ("uniaxial", dict(uniaxial=True)), ("damping_6", dict(damping=6))]:
            yield key, replace(cfg, **opts), keep
        yield "with_resonance", cfg, (v >= 450) & (v <= 4000)
        yield "wide_gap", cfg, keep & ((v < 700) | (v > 1100))
        yield "high_only", cfg, keep & (v > 1100)
        yield "extend_low400", cfg, (keep | ((v >= 400) & (v < 450)))
    else:
        yield "index_x0.995", replace(cfg, scale_n=.995), keep
        yield "index_x1.005", replace(cfg, scale_n=1.005), keep
        yield "lower_650", cfg, keep & (v >= 650)
        if cfg.feedback:
            for width in (.15, .25, .35):
                yield f"transition_{width}", replace(cfg, rough=False, width=width), keep


def robustness(mat, v, y, fits, d0):
    a, b = v[working_band(v, mat)], y[:, working_band(v, mat)]
    angles, variations, deletion, feedback = [], [], [], []
    for mode in (0, 1):
        cfg = Config(mat, mode)
        for i, angle in enumerate(ANGLES):
            obs = b[i:i+1]
            grid, s = scan(a, obs, cfg, (angle,))
            peak = grid[s[0].argmax()]
            p, _ = fit(a, obs, cfg, peak, (angle,))
            angles.append(dict(material=mat, feedback=mode, angle=angle, scan_um=peak,
                               d_um=p["d"], **score(obs, reflect(a, p, cfg, (angle,)))))
        for key, alt, keep in changes(cfg, v):
            if key == "reference":
                p = fits[mode]
            else:
                p, _ = fit(v[keep], y[:, keep], alt, d0, stride=6)
            variations.append(dict(material=mat, feedback=mode, case=key,
                                   d_um=p["d"], delta=p.get("delta", 0),
                                   **score(y[:, keep], reflect(v[keep], p, alt))))
        # 分块删除敏感性，仅在当前解的吸引域内重新优化。保留所有未删波段。
        blocks = np.floor((a - 450) / 100).astype(int)
        for k in np.unique(blocks):
            left = blocks != k
            p, _ = fit(a[left], b[:, left], cfg, d0, start=fits[mode], stride=6)
            deletion.append(dict(material=mat, feedback=mode, low=450 + k*100,
                                 high=min(550 + k*100, 4000), d_um=p["d"]))
    for coeff in np.linspace(0, 1, 11):
        cfg = Config(mat, feedback=coeff)
        p, loss = fit(a, b, cfg, d0, stride=6)
        feedback.append(dict(material=mat, eta=coeff, cost=loss, d_um=p["d"],
                             **score(b, reflect(a, p, cfg))))
    return angles, variations, deletion, feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--basic", action="store_true", help="仅运行厚度反演和输入检查")
    args = parser.parse_args()
    out = args.out
    if args.basic and out == ROOT / "results":
        out = ROOT / "basic"
    out.mkdir(exist_ok=True, parents=True)
    v, Y = load_raw()
    audit(out, v, Y)
    tables = {k: [] for k in ("joint", "loop", "single", "sensitivity", "delete_block",
                              "feedback", "cv", "folds")}
    meta = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, openpyxl=openpyxl.__version__, basic=args.basic)
    for j, mat in enumerate(MAT):
        y = Y[2*j:2*j+2]
        keep = working_band(v, mat)
        fits, peak = optimize_main(out, mat, v[keep], y[:, keep])
        meta[mat] = {"multi_config": asdict(Config(mat)), "two": fits[0], "multi": fits[1]}
        stats, q = measurements(out, mat, v, y, keep, fits)
        tables["joint"].extend(stats)
        tables["loop"].extend(q)
        if not args.basic:
            cv, folds = blocked_cv(out, mat, v[keep], y[:, keep])
            tables["cv"].extend(cv)
            tables["folds"].extend(folds)
            for name, rows in zip(("single", "sensitivity", "delete_block", "feedback"),
                                  robustness(mat, v, y, fits, peak)):
                tables[name].extend(rows)
    for name, rows in tables.items():
        if rows:
            save(out, name, rows)
    (out / "parameters.json").write_text(json.dumps(meta, indent=2, allow_nan=False),
                                          encoding="utf-8")
    print("Done:", out)


if __name__ == "__main__":
    main()

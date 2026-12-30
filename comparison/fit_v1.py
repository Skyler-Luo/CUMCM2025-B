"""Recompute V1 point estimates. The separate compare.py evaluates saved parameters."""
import argparse
import contextlib
import io
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = HERE / "results"
sys.path[:0] = [str(BASE / d / "src") for d in ("v1_competition", "v2_research")]
from optics import ANGLES, MAT, blocked_splits, load_raw, working_band
with contextlib.redirect_stdout(io.StringIO()):
    from full_spectrum_thickness import FullSpectrumAnalyzer, load_spectrum_data
    from iterative_extremum_fitter import IterativeExtremumFitter


class PassiveMatrixAnalyzer(FullSpectrumAnalyzer):
    """Counterfactual only. Match n-iκ to the V1 matrix with +i sin(β)."""

    def calculate_refractive_index(self, wavenumber, carrier_density, scattering_rate):
        index = super().calculate_refractive_index(wavenumber, carrier_density, scattering_rate)
        return index.conjugate()


def jobs(passive=False):
    v, y = load_raw()
    for j, spectrum in enumerate(y):
        mat, angle = MAT[j // 2], ANGLES[j % 2]
        # Run the original workflow on its own CSV data. Use the same Excel values
        # for both methods in the controlled refits and in each held-out fold.
        vc, yc = load_spectrum_data(BASE / "data" / "csv" / f"附件{j+1}.csv")
        np.testing.assert_allclose([vc, yc], [v, spectrum], rtol=0, atol=1e-10)
        if not passive:
            if mat == "SiC":
                yield ("extrema", mat, angle, 0, -1, vc, yc)
            yield ("native", mat, angle, 0, -1, vc, yc)
            yield ("paper_bounds", mat, angle, 0, -1, vc, yc)
        use = working_band(v, mat)
        a, b = v[use], spectrum[use]
        yield ("matched", mat, angle, 0, -1, a, b)
    for width in (100, 180):
        for j, mat in enumerate(MAT):
            keep = working_band(v, mat)
            a = v[keep]
            for fold, train, test in blocked_splits(a, width):
                for i, angle in enumerate(ANGLES):
                    yield ("cv", mat, angle, width, fold, a[train][::6],
                           y[2*j+i, keep][train][::6])


def estimate(job, passive=False):
    method, mat, angle, width, fold, v, y = job
    row = dict(protocol=method, material=mat, angle=angle, width=width, fold=fold,
               n_fit=v.size, wavelet=method in ("extrema", "native", "paper_bounds"))
    logging.disable(logging.INFO)
    with contextlib.redirect_stdout(io.StringIO()):
        if method == "extrema":
            fit = IterativeExtremumFitter("sic").fit_spectrum(v, y, angle, use_denoise=True)
            row.update(peaks=len(fit["extrema"]["peaks"]), valleys=len(fit["extrema"]["valleys"]),
                       sigma_d=fit["param_uncertainties"]["d"], order_rmse=fit["rmse_m"])
        else:
            analyzer = PassiveMatrixAnalyzer if passive else FullSpectrumAnalyzer
            bounds = None
            if method == "paper_bounds":
                # Original PDF page 71. Change d alone. This is not a verbatim paper rerun.
                bounds = dict(d=(6., 15.), N_epi=(1e14, 1e18), gamma_epi=(1e11, 1e15),
                              N_sub=(1e17, 1e21), gamma_sub=(1e12, 1e16))
            fit = analyzer(mat.lower()).fit_spectrum(
                v, y, angle, method="global", bounds=bounds, use_wavelet_denoise=row["wavelet"])
            if fit["denoising"]["applied"] != row["wavelet"]:
                raise RuntimeError("Install PyWavelets before running the native protocol.")
    row.update(converged=bool(fit["success"]), **fit["params"])
    if not np.isfinite(list(fit["params"].values())).all():
        raise ValueError("Nonfinite V1 estimate")
    print(f"{method:8} {mat} {angle}° width={width} fold={fold}  "
          f"d={row['d']:.6f}  success={row['converged']}", flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=2, help="Number of parallel CPU processes")
    p.add_argument("--passive", action="store_true", help="Run separate propagation-sign control")
    args = p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        from functools import partial
        rows = list(pool.map(partial(estimate, passive=args.passive), jobs(args.passive)))
    # Keep full precision for deterministic reconstruction of the spectra.
    name = "passive_parameters.csv" if args.passive else "v1_parameters.csv"
    pd.DataFrame(rows).to_csv(OUT / name, index=False, encoding="utf-8-sig")
    print(f"Finished {len(rows)} fits, {sum(not r['converged'] for r in rows)} convergence warnings.")


if __name__ == "__main__":
    main()

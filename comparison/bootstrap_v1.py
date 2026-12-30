"""Replay the original CLI's 50 Gaussian-noise fits at each native point estimate."""
from concurrent.futures import ProcessPoolExecutor
import contextlib
import io
from fit_v1 import ANGLES, BASE, OUT, FullSpectrumAnalyzer, load_spectrum_data
import pandas as pd


class CountedAnalyzer(FullSpectrumAnalyzer):
    accepted = 0

    def fit_spectrum(self, *args, **kwargs):
        fit = super().fit_spectrum(*args, **kwargs)
        self.accepted += int(fit["success"])
        return fit


def replay(row):
    angle, mat = row["angle"], row["material"]
    file = ANGLES.index(angle) + (1 if mat == "SiC" else 3)
    v, y = load_spectrum_data(BASE / "data" / "csv" / f"附件{file}.csv")
    params = {key: row[key] for key in ("d", "N_epi", "gamma_epi", "N_sub", "gamma_sub")}
    engine = CountedAnalyzer(mat.lower())
    with contextlib.redirect_stdout(io.StringIO()):
        denoised = 100 * engine.wavelet_denoise(y / 100)
        stats = engine.bootstrap_uncertainty(v, denoised, angle, params, n_bootstrap=50)
    print(f"{mat} {angle} degrees: {engine.accepted} / 50", flush=True)
    return [dict(material=mat, angle=angle, parameter=name, point=params[name],
                 accepted=engine.accepted, mean=r["mean"], std=r["std"],
                 p025=r["ci95"][0], p975=r["ci95"][1]) for name, r in stats.items()]


if __name__ == "__main__":
    native = pd.read_csv(OUT / "v1_parameters.csv", float_precision="round_trip").query("protocol == 'native'")
    assert len(native) == 4
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [rec for batch in pool.map(replay, native.to_dict("records")) for rec in batch]
    pd.DataFrame(rows).to_csv(OUT / "v1_bootstrap.csv", encoding="utf-8-sig", index=False)

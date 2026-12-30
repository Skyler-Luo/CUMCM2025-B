"""Fit V2 controls with identical holdouts, keeping changes to one choice at a time."""
from dataclasses import replace
from functools import lru_cache
import json

from fit_v1 import ANGLES, MAT, OUT, FullSpectrumAnalyzer, blocked_splits, load_raw, working_band
from optics import Config, fit, scan


@lru_cache(maxsize=2)
def analyzer(mat):
    return FullSpectrumAnalyzer(mat.lower())


class Sellmeier(Config):
    """Use V1's bound-electron term, keeping V2's Drude response and layer propagation."""

    def background(self, v):
        return analyzer(self.material).calculate_complex_permittivity(v, 0, 0).real


def cases(mat):
    cfg = Config(mat)
    return [("v2_sellmeier", Sellmeier(mat), ANGLES),
            ("v2_unit_gain", replace(cfg, degree=-1), ANGLES),
            ("v2_single", cfg, (10,)), ("v2_single", cfg, (15,))]


def estimate(mat, width, fold, v, y):
    for method, cfg, angles in cases(mat):
        obs = y[[ANGLES.index(a) for a in angles]]
        grid, power = scan(v, obs, cfg, angles, step=.04 if width else .02,
                           stride=12 if width else 8)
        seed = grid[power.mean(axis=0).argmax()]
        params, cost = fit(v, obs, cfg, seed, angles, stride=6 if width else 1)
        yield dict(material=mat, width=width, fold=fold, model=method, angles=angles,
                   seed=seed, n_train=v.size, params=params, cost=cost)


def main():
    v, Y = load_raw()
    results = []
    for j, mat in enumerate(MAT):
        keep = working_band(v, mat)
        a, y = v[keep], Y[2*j:2*j+2, keep]
        results.extend(estimate(mat, 0, -1, a, y))
        for width in (100, 180):
            for fold, train, _ in blocked_splits(a, width):
                results.extend(estimate(mat, width, fold, a[train], y[:, train]))
            print(f"{mat} {width} cm^-1 controls done", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "controls.json").write_text(json.dumps(results, indent=2, allow_nan=False),
                                       encoding="utf-8")


if __name__ == "__main__":
    main()

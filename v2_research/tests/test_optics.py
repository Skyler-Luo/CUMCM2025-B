"""Regression checks independent of the measured thickness values. Run with Python."""
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import unittest
from pathlib import Path
import sys
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from optics import (ANGLES, MAT, Config, candidates, film_stack, fit, outgoing,
                    reflect, scan, working_band)


def sample(mat):
    return dict(d=5.8 if mat == "SiC" else 4.9, F=.04, S=1.3 if mat == "SiC" else 13.,
                g=.46, b=.001 if mat == "SiC" else .06,
                c10_0=-.025, c15_0=.02, c10_1=-.01, c15_1=.015,
                c10_2=.008, c15_2=.017)


def series(v, p, cfg, returns=100):
    """Independent explicit path summation using thickness in cm and Snell's law."""
    n1, n2 = map(np.sqrt, film_stack(v, p, cfg))
    rows = []
    for angle in ANGLES:
        a = np.deg2rad(angle)
        c0 = np.cos(a)
        c1 = np.sqrt(1 - (np.sin(a) / n1)**2)
        c2 = np.sqrt(1 - (np.sin(a) / n2)**2)
        z = np.exp(4j * np.pi * (p["d"] / 10000) * v * n1 * c1 - p["b"] * (v / 1000)**2)
        R = 0.
        for y0, y1, y2 in [(c0, n1*c1, n2*c2), (1/c0, n1/c1, n2/c2)]:
            front = (y0 - y1) / (y0 + y1)
            back = (y1 - y2) / (y1 + y2)
            ray = 2*y0/(y0 + y1) * 2*y1/(y0 + y1) * back * z
            total = front.copy()
            for _ in range(returns):
                total += ray
                ray *= -front * back * z
            R += .5 * np.abs(total)**2
        x = (v / 1000 - 2.2) / 1.8
        rows.append(100 * R * (1 + sum(p[f"c{angle}_{k}"] * x**k for k in range(3))))
    return np.array(rows)


class OpticsTests(unittest.TestCase):
    def test_finite_sum(self):
        v = np.linspace(450., 4000., 801)
        for mat in MAT:
            p, cfg = sample(mat), Config(mat)
            for mode, n in [(0, 1), (1, 100)]:
                h = reflect(v, p, replace(cfg, feedback=mode))
                np.testing.assert_allclose(h, series(v, p, cfg, n), atol=2e-10)

    def test_zero_thickness(self):
        v = np.linspace(450., 4000., 801)
        for mat in MAT:
            p, cfg = dict(sample(mat), d=0., b=0.), Config(mat, degree=-1)
            n2 = np.sqrt(film_stack(v, p, cfg)[1])
            R = reflect(v, p, cfg, (0,))[0]
            np.testing.assert_allclose(R, 100 * abs((1 - n2) / (1 + n2))**2, atol=1e-10)

    def test_no_interface(self):
        for mat in MAT:
            p = dict(sample(mat), S=.04, g=.1)
            v = np.linspace(450., 4000., 999)
            np.testing.assert_allclose(reflect(v, p, Config(mat)),
                                       reflect(v, dict(p, d=20.), Config(mat, 0)), atol=1e-10)

    def test_passivity(self):
        for mat in MAT:
            p, cfg = sample(mat), Config(mat, degree=-1)
            v = np.linspace(450., 4000., 5001)
            for e in film_stack(v, p, cfg):
                self.assertTrue((outgoing(e).imag >= 0).all())
            h, _, _, q = reflect(v, p, cfg, details=True)
            self.assertTrue((q < 1).all() and (h >= 0).all() and (h <= 100).all())

    def test_recovery(self):
        rng = np.random.default_rng(2025)
        for mat in MAT:
            p, cfg = sample(mat), Config(mat)
            v = np.linspace(450., 4000., 3600)
            v = v[working_band(v, mat)]
            truth = series(v, p, cfg)
            noise = gaussian_filter1d(rng.normal(size=truth.shape), 5., axis=1)
            obs = truth + .05 * noise / noise.std()
            grid, s = scan(v, obs, cfg, stride=4)
            d0 = candidates(grid, s)[0]
            params, _ = fit(v, obs, cfg, d0, stride=3)
            print(f"{mat} synthetic: truth={p['d']}, seed={d0:.3f}, fit={params['d']:.6f}")
            self.assertLess(abs(params["d"] - p["d"]), .025)


if __name__ == "__main__":
    unittest.main(verbosity=2)

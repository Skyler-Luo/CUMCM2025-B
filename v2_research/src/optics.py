"""Single-film reflection and inversion. Frequencies in cm^-1, d in µm, R in percent.

All models use the same amplitude convention exp(-iωt), and the same gain model.
Angles are rows, spectral samples are columns. No fitted thickness is used as input.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
ANGLES = (10, 15)
MAT = ("SiC", "Si")
DATA = ROOT.parent / "data" / "raw"


def load_raw(folder=DATA):
    """Read only the original sheets. Fail visibly on a grid or unit mismatch."""
    grids, spectra = [], []
    for number in range(1, 5):
        df = pd.read_excel(folder / f"附件{number}.xlsx", engine="openpyxl")
        if df.shape[1] != 2 or "波数" not in df.columns[0] or "%" not in df.columns[1]:
            raise ValueError(f"附件{number} 表头或单位有变化")
        v, y = df.to_numpy(dtype=float).T
        if not (np.isfinite(df.to_numpy(dtype=float)).all() and (np.diff(v) > 0).all()):
            raise ValueError(f"附件{number} 存在缺失、重复或乱序")
        if grids and not np.array_equal(v, grids[0]):
            raise ValueError("四份光谱需要相同的波数网格")
        grids.append(v)
        spectra.append(y)
    return grids[0], np.array(spectra)


def working_band(v, material):
    """固定主分析窗口。未入选的点保留并在输出中标记。"""
    mask = (v >= 450) & (v <= 4000)
    if material == "SiC":
        mask &= (v <= 750) | (v >= 1050)
    return mask


def blocked_splits(v, width, nfold=6, gap=10.0):
    """Assign contiguous blocks to paired folds. Exclude both 10 cm^-1 shoulders."""
    label = np.floor((v - 450) / width).astype(int)
    for fold in range(nfold):
        test = label % nfold == fold
        train = ~test
        for block in np.unique(label[test]):
            lo = 450 + block * width
            train &= (v < lo - gap) | (v >= lo + width + gap)
        yield fold, train, test


@dataclass(frozen=True)
class Config:
    material: str
    feedback: float = 1.0     # 0 = 只保留表面和首个返回波，1 = 相干级数求和
    degree: int = 2            # -1: 单位增益，0: 常量，1: 线性，2: 二次
    angle_slack: bool = False  # 仅作角度间系统差异诊断
    fixed_delta: float = 0.0   # 仅供跨材料角度差异检验
    eps_inf: float = 6.56
    to: float = 797.3
    lo: float = 970.1
    damping: float = 3.0
    gamma_f: float = 100.0    # cm^-1，固定并做敏感性分析
    eta_s: float = 0.5        # s 偏振的强度权重
    uniaxial: bool = False     # 光轴沿法线的 SiC 备选模型
    scale_n: float = 1.0
    rough: bool = True         # 是否允许相干返回振幅随波数衰减
    fit_carrier: bool = True
    f_scale: float = 0.2      # soft-L1 转折尺度，单位为反射率百分点
    width: float = 0.0        # 硅过渡层的 10%-90% 宽度，仅作替代模型检验
    slices: int = 24
    tilt: float = 0.0         # 读数中两角度共同的假设偏移，单位度

    def __post_init__(self):
        if self.material not in MAT or self.degree not in (-1, 0, 1, 2):
            raise ValueError("材料或增益阶数错误")
        if self.width and (self.material != "Si" or self.rough):
            raise ValueError("显式过渡层仅用于 Si，并代替经验振幅衰减")


    def background(self, v):
        """红外背景介电函数。对照实验可单独替换背景色散。"""
        if self.material == "SiC":
            z = v**2 + 1j * self.damping * v
            return self.eps_inf * (self.lo**2 - z) / (self.to**2 - z)
        # Chandler-Horowitz & Amirtharaj (2005), λ in µm
        lam2 = (1e4 / v)**2
        return (11.67316 + 1 / lam2 + 0.004482633 / (lam2 - 1.108205**2)) * self.scale_n**2


def outgoing(z):
    """Passive forward wave, including the attenuating branch in a stop band."""
    q = np.sqrt(z + 0j)
    return np.where(q.imag < 0, -q, q)


def film_stack(v, p, cfg):
    """Return ordinary film/substrate permittivities. P^2 is in (1000 cm^-1)^2."""
    u = v / 1000
    e = cfg.background(v)
    film = e - p["F"] / (u * (u + 1j * cfg.gamma_f / 1000))
    sub = e - p["S"] / (u * (u + 1j * p["g"]))
    return film, sub


def transition(u, sin2, y1, y2, film, sub, cfg, pol):
    """递推求渐变过渡层上边界的反射系数。d 定义到浓度变化的中点。"""
    r = 0j
    dy = 3 * cfg.width / cfg.slices
    lower = y2
    for k in range(cfg.slices):
        z = 1.5 - 3 * (k + 0.5) / cfg.slices
        fraction = 1 / (1 + np.exp(-2 * np.log(9) * z))
        e = film + (sub - film) * fraction
        q = outgoing(e - sin2)
        y = e / q if pol == "p" else q
        a = (y - lower) / (y + lower)
        r = (a + r) / (1 + a * r) * np.exp(0.4j * np.pi * u * q * dy)
        lower = y
    a = (y1 - lower) / (y1 + lower)
    return (a + r) / (1 + a * r)


def reflect(v, p, cfg, angles=ANGLES, details=False):
    """Predict measured percent reflectance, optionally return optical diagnostics."""
    v = np.asarray(v, float)[None, :]
    u = v / 1000
    theta = np.deg2rad(np.asarray(angles, float)[:, None] + cfg.tilt)
    sin2, c = np.sin(theta)**2, np.cos(theta)
    film, sub = film_stack(v, p, cfg)
    q1, q2 = outgoing(film - sin2), outgoing(sub - sin2)
    sign = np.where(np.asarray(angles)[:, None] == 10, 1, -1)
    d = p["d"] * (1 + sign * p.get("delta", cfg.fixed_delta) / 2)
    if cfg.width:
        d = d - 1.5 * cfg.width
        if np.min(d) <= 0:
            raise ValueError("过渡层不能穿出薄膜表面")
    optical = 0.0
    loops = []
    for pol, weight in (("s", cfg.eta_s), ("p", 1 - cfg.eta_s)):
        if pol == "s":
            y0, y1, y2 = c, q1, q2
        else:
            if cfg.uniaxial and cfg.material == "SiC":
                z = v**2 + 1j * cfg.damping * v
                bg = 6.78 * (965.8**2 - z) / (782.1**2 - z)
                eo = cfg.background(v)
                fz = bg + (film - eo) * 0.29 / 0.42
                sz = bg + (sub - eo) * 0.29 / 0.42
                q1 = outgoing(film * (1 - sin2 / fz))
                q2 = outgoing(sub * (1 - sin2 / sz))
            y0, y1, y2 = 1 / c, film / q1, sub / q2
        a = (y0 - y1) / (y0 + y1)
        b = (y1 - y2) / (y1 + y2)
        if cfg.width:
            b = transition(u, sin2, y1, y2, film, sub, cfg, pol)
        B = b * np.exp(0.4j * np.pi * u * d * q1 - p.get("b", 0) * u**2)
        amp = a + (1 - a**2) * B / (1 + cfg.feedback * a * B)
        optical = optical + weight * np.abs(amp)**2
        if details:
            loops.append(np.abs(a * B))
    x = (u - 2.2) / 1.8
    gain = np.ones_like(optical)
    for i, angle in enumerate(angles):
        for j in range(cfg.degree + 1):
            gain[i] += p[f"c{angle}_{j}"] * x[0]**j
    measured = 100 * gain * optical
    if details:
        return measured, 100 * optical, gain, np.max(loops, axis=0)
    return measured


def scan(v, y, cfg, angles=ANGLES, step=0.02, upper=40, stride=8):
    """色散校正周期图。每个角度投影消去相同形式的慢变趋势和未知常相位。"""
    use = np.flatnonzero((v >= 1600) & (v <= 4000))[::stride]
    if len(use) < 40:
        raise ValueError("高波数区数据不足，不能初始化")
    nu = v[use]
    u = nu / 1000
    trend = np.stack([np.ones_like(u), u, u**2, u**-2, u**-4], axis=1)
    Q = np.linalg.qr(trend, mode="reduced")[0]
    grid = np.arange(0.5, upper + step / 2, step)
    scores = []
    for i, angle in enumerate(angles):
        q = outgoing(cfg.background(nu) - np.sin(np.deg2rad(angle + cfg.tilt))**2)
        carrier = 4e-4 * np.pi * nu * q.real
        r = y[i, use] - Q @ (Q.T @ y[i, use])
        chunks = []
        for start in range(0, len(grid), 128):
            phase = carrier[:, None] * grid[None, start:start + 128]
            A = np.cos(phase) / u[:, None]**2
            B = np.sin(phase) / u[:, None]**2
            A -= Q @ (Q.T @ A)
            B -= Q @ (Q.T @ B)
            aa, ab, bb = (A*A).sum(0), (A*B).sum(0), (B*B).sum(0)
            ar, br = A.T @ r, B.T @ r
            power = (bb*ar**2 - 2*ab*ar*br + aa*br**2) / (aa*bb - ab**2)
            chunks.append(power / (r @ r))
        scores.append(np.concatenate(chunks))
    return grid, np.asarray(scores)


def candidates(grid, score, n=3):
    """Joint peaks, separated by at least 0.4 µm. Always include the global maximum."""
    s = score.mean(0)
    peaks = find_peaks(s, distance=max(1, round(.4 / (grid[1] - grid[0]))))[0]
    peaks = np.unique(np.r_[peaks, np.argmax(s)])
    return grid[peaks[np.argsort(-s[peaks])[:n]]]


def parameters(cfg, angles, d):
    """初值、下界和上界。局部优化不把厚度锁在扫描主峰附近。"""
    si = cfg.material == "Si"
    spec = {
        "d": (d, max(.5, 1.5 * cfg.width + .01), 40.),
        "S": (14. if si else 1., .01, 36.),
        "g": (.45, .02, 2.),
    }
    if cfg.fit_carrier:
        spec["F"] = (.03, 0., .8)
    if cfg.rough:
        spec["b"] = (.08 if si else .002, 0., .5)
    if cfg.angle_slack and len(angles) == 2:
        spec["delta"] = (0., -.03, .03)
    for a in angles:
        for j in range(cfg.degree + 1):
            lim = .25 if j == 0 else .12
            spec[f"c{a}_{j}"] = (0., -lim, lim)
    return spec


def fit(v, y, cfg, d0, angles=ANGLES, start=None, stride=1):
    """Bounded robust fit. Only pass training samples to this function."""
    spec = parameters(cfg, angles, d0)
    ini, lo, hi = np.array(list(spec.values())).T.copy()
    if start is not None:
        ini = np.array([start.get(k, x) for k, x in zip(spec, ini)])
    ini = np.clip(ini, lo, hi)
    nu = v[::stride]
    target = y[:, ::stride]

    def unpack(z):
        return {"F": 0., **dict(zip(spec, z))}

    def residual(z):
        return (reflect(nu, unpack(z), cfg, angles) - target).ravel()

    sol = least_squares(residual, ini, bounds=(lo, hi), x_scale="jac", loss="soft_l1",
                        f_scale=cfg.f_scale, max_nfev=300, ftol=1e-9)
    if not sol.success or not np.isfinite(sol.cost):
        raise RuntimeError(f"{cfg.material}, start={d0}: {sol.message}")
    return unpack(sol.x), 2 * sol.cost / sol.fun.size


def score(y, prediction):
    """Raw-scale errors in percentage points. R² uses the usual sum of squares."""
    e = np.asarray(prediction) - y
    ss = np.sum((y - np.mean(y, axis=-1, keepdims=True))**2)
    return dict(mae=float(np.mean(abs(e))), rmse=float(np.mean(e**2)**.5),
                r2=float(1 - np.sum(e**2) / ss) if ss > 0 else float("nan"),
                max_abs=float(np.max(abs(e))))

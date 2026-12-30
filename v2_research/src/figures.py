"""Rebuild all plots from the verified result tables."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INK, BLUE, TEAL, GOLD, GRID = "#182f44", "#3963a5", "#007d77", "#ce5c27", "#dbe4e9"
available = {x.name for x in font_manager.fontManager.ttflist}
cn = next((n for n in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC"]
           if n in available), "sans-serif")
mpl.rcParams.update({"font.family": ["DejaVu Sans", cn], "font.size": 12.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#b4c4cc",
                     "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": "#425b72", "ytick.color": "#425b72",
                     "ytick.major.size": 0, "xtick.major.size": 3, "lines.linewidth": 1.8,
                     "legend.frameon": False, "legend.handlelength": 2.2,
                     "axes.titlelocation": "left", "axes.titlepad": 10,
                     "axes.titlesize": 14.5, "axes.titleweight": "bold"})
NU = "波数（cm⁻¹）"


def load(k):
    return pd.read_csv(ROOT / "results" / (k + ".csv"))


def export(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=190, facecolor="white")
    plt.close(fig)


def axes(r=1, c=1, height=3.4, **kw):
    fig, ax = plt.subplots(r, c, figsize=(10.6, height), squeeze=False, layout="constrained", **kw)
    fig.set_constrained_layout_pads(w_pad=.05, h_pad=.05, hspace=.055, wspace=.065)
    for a in ax.flat:
        a.set_axisbelow(True)
        a.grid(axis="y", color=GRID, lw=.9)
    return fig, ax.ravel()


def raw():
    fig, aa = axes(2, height=5.15, sharex=True)
    for a, mat in zip(aa, ("SiC", "Si")):
        d = load(mat + "_spectra")
        v = d.wavenumber_cm
        a.set_title(("碳化硅  ·  附件 1、2" if mat == "SiC" else "硅  ·  附件 3、4"))
        a.axvspan(399, 450, color="#edf0f3")
        if mat == "SiC":
            a.axvspan(750, 1050, color="#f9ebdb")
            a.annotate("750–1050   单独检验", (900, 77), (1330, 78), color=GOLD,
                       arrowprops=dict(arrowstyle="->", color=GOLD))
        for angle, co in [(10, BLUE), (15, TEAL)]:
            a.plot(v, d[f"obs_{angle}"], color=co, lw=1.55, label=f"{angle}°")
        a.set_xlim(390, 4010)
        a.set_ylim(-1, 108 if mat == "SiC" else 96)
        a.set_ylabel("反射率 / %")
        a.legend(ncol=2, loc="upper right")
    aa[-1].set_xlabel(NU)
    export(fig, "raw")


def valley():
    d = load("Si_spectra")
    tab = load("valley")
    fig, aa = axes(1, 2, height=3.65, sharey=True)
    for a, angle in zip(aa, [10, 15]):
        r = tab[(tab.kind == "obs") & (tab.angle == angle)].iloc[0]
        v = d.wavenumber_cm
        a.set_title(f"硅  ·  {angle}°")
        a.plot(v, d[f"obs_{angle}"], color=INK, lw=3.5, alpha=.8, label="实测")
        a.plot(v, d[f"two_fit_{angle}"], color=GOLD, ls=(0, (4, 2)), label="双光束")
        a.plot(v, d[f"multi_fit_{angle}"], color=TEAL, lw=2.05, label="多光束")
        a.set(xlim=(660, 1210), ylim=(-3, 97), xlabel=NU)
        a.set_xticks([700, 800, 900, 1000, 1100, 1200])
        xs = np.array([r.half_left, r.half_right])
        ys = np.interp(xs, v, d[f"obs_{angle}"])
        a.plot(xs, ys, ".-", color=INK, ms=9, lw=1.4)
        a.text(r.center, 39, f"{100*r.ratio:.1f}%", ha="center", color=INK, weight="bold")
    aa[0].set_ylabel("反射率 / %")
    export(fig, "valley")


def period():
    fig, aa = axes(1, 2, height=3.1, sharey=True)
    for a, mat, label in zip(aa, ["SiC", "Si"], ["碳化硅", "硅"]):
        d = load(mat + "_scan")
        peak = d.loc[d.joint.idxmax()]
        a.set_title(f"{label}   {peak.d_um:.2f} μm")
        a.plot(d.d_um, d.joint, color=TEAL)
        a.scatter(peak.d_um, peak.joint, c=GOLD, s=45, zorder=5)
        a.fill_between(d.d_um.to_numpy(), d.joint.to_numpy(), color=TEAL, alpha=.09)
        a.set(xlim=(.5, 16), ylim=(0, 1.05), xlabel="候选厚度 / μm")
        a.set_xticks([1, 4, 7, 10, 13, 16])
    aa[0].set_ylabel("联合投影得分")
    export(fig, "scan")


def fitted(mat):
    d = load(mat + "_spectra")
    sic = mat == "SiC"
    tag = "two" if sic else "multi"
    v = d.wavenumber_cm
    fig, aa = axes(2, 2, height=4.98, sharey="row", sharex="col",
                   gridspec_kw={"height_ratios": [1.8, 1]})
    for i, angle in enumerate((10, 15)):
        a, b = aa[i], aa[i + 2]
        a.set_title(f"附件 {i + (1 if sic else 3)}   ·   {angle}°")
        y = d[f"obs_{angle}"]
        h = d[f"{tag}_fit_{angle}"]
        a.plot(v, y, color=INK, lw=2.7, alpha=.82)
        a.plot(v, h, color=TEAL, lw=2, ls=(0, (5, 2)))
        b.axhline(0, lw=1, color="#8ba1af")
        b.plot(v, y - h, color=BLUE, lw=1.2)
        if sic:
            b.set(xlim=(1120, 2770), ylim=(-1.54, 1.54))
            b.set_xticks([1200, 1600, 2000, 2400])
            a.set_ylim(5, 20.7)
        else:
            b.set(xlim=(450, 4000), ylim=(-3.7, 3.7))
            b.set_xticks([500, 1500, 2500, 3500])
        b.set_xlabel(NU)
    aa[0].set_ylabel("反射率 / %")
    aa[2].set_ylabel("残差 / 百分点")
    export(fig, f"{mat}_fit")


def diagnostics():
    tab = load("feedback")
    fig, aa = axes(1, 2, height=2.85)
    for a, mat, label in zip(aa, ["SiC", "Si"], ["碳化硅", "硅"]):
        t = tab[tab.material == mat]
        a.set_title(label)
        a.plot(t.eta, t.cost/t.cost.iloc[0], 'o-', color=TEAL, ms=4.7)
        a.set(xlim=(-.03, 1.03), ylim=(0, 1.08), xlabel="高阶返回系数 η")
        a.text(.96, t.cost.iloc[-1]/t.cost.iloc[0] + (-.17 if mat == "SiC" else .14),
               f"{100*t.cost.iloc[-1]/t.cost.iloc[0]:.1f}%", ha="right", color=TEAL, weight="bold")
    aa[0].set_ylabel("相对双光束的损失")
    export(fig, "feedback")


def changes():
    data = load("sensitivity")
    fig, aa = axes(1, 2, height=3.65)
    for a, mat in zip(aa, ["SiC", "Si"]):
        cases = [("eps_6.78", "ε∞ = 6.78"), ("eps_6.36", "ε∞ = 6.36"), ("6H_like", "6H 型参数"),
                 ("high_only", "仅用高波数"), ("with_resonance", "加入共振区"), ("uniaxial", "单轴近似")] if mat == "SiC" else [
                 ("index_x1.005", "折射率 +0.5%"), ("index_x0.995", "折射率 −0.5%"),
                 ("transition_0.35", "过渡宽 0.35 μm"), ("transition_0.25", "过渡宽 0.25 μm"),
                 ("no_envelope", "不加振幅衰减"), ("angle_slack", "允许光程偏差")]
        t = data[(data.material == mat) & (data.feedback == 1)].set_index("case").d_um
        a.set_title(("碳化硅" if mat == "SiC" else "硅") + f"  ·  基准 {t.reference:.3f} μm")
        a.axvline(0, color=INK, lw=1.2)
        for i, (name, label) in enumerate(cases):
            delta = (t[name] - t.reference) * 1000
            co = TEAL if delta > 0 else GOLD
            a.plot([0, delta], [i, i], color=co, lw=2)
            a.scatter(delta, i, color=co, s=32, zorder=3)
            a.annotate(f"{delta:+.1f}", (delta, i), xytext=(7 if delta>0 else -7, 0),
                       textcoords="offset points", va="center", ha="left" if delta>0 else "right", fontsize=11.8)
        a.set_yticks(range(len(cases)), labels=[q[1] for q in cases])
        a.set_ylim(len(cases)-.45, -.6)
        a.set_xlim((-205, 235) if mat == "SiC" else (-26, 26))
        a.set_xlabel("相对基准的厚度变化 / nm")
    export(fig, "sensitivity")


if __name__ == "__main__":
    raw()
    valley()
    period()
    fitted("SiC")
    fitted("Si")
    diagnostics()
    changes()

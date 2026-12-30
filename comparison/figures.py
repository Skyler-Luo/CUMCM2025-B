"""Produce the README figures from the released data, without network access."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "v2_research" / "results"
OUT = ROOT / "comparison" / "results"
ART = ROOT / "assets"
ART.mkdir(exist_ok=True)
INK, MUTED, BLUE, TEAL, RUST, GRID = "#142e44", "#476178", "#2654a2", "#00796d", "#bf501f", "#d7e2e6"
available = {f.name for f in font_manager.fontManager.ttflist}
cn = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC",
                        "PingFang SC", "SimHei", "WenQuanYi Micro Hei") if s in available), None)
if not cn:
    raise RuntimeError("Install a Simplified Chinese font such as Noto Sans CJK SC before plotting.")
mpl.rcParams.update({
    "font.family": ["DejaVu Sans", cn], "font.size": 13, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white"
})
MATERIALS = [("SiC", "碳化硅"), ("Si", "硅")]


def label(fig, x, y, text, size=14, color=INK, bold=False, **kwargs):
    return fig.text(x, y, text, fontsize=size, color=color, weight="bold" if bold else "normal",
                    va="center", **kwargs)


def finish(fig, name):
    fig.savefig(ART / (name + ".png"), dpi=150, facecolor="white")
    plt.close(fig)


def overview():
    fig = plt.figure(figsize=(14, 5.6))
    stats = pd.read_csv(V2 / "joint.csv").query("feedback == 1 and angle == 'joint'")
    for j, (mat, title) in enumerate(MATERIALS):
        x = .068 + j*.488
        df = pd.read_csv(V2 / f"{mat}_spectra.csv")
        d = stats.loc[stats.material == mat, "d_um"].item()
        label(fig, x-.012, .90, f"{title}  {mat}", 22, bold=True)
        label(fig, x+.408, .90, f"{d:.2f} μm", 23, TEAL, True, ha="right")
        label(fig, x-.012, .807, f"附件 {2*j+1} 与 {2*j+2}    ·    实测反射率（%）", 13, MUTED)
        label(fig, x+.408, .807, "V2 多光束联合厚度", 12.5, MUTED, ha="right")
        ax = fig.add_axes([x,.21,.404,.525])
        ax.grid(axis="y", color=GRID, lw=.85)
        ax.set(xlim=(390,4050), ylim=(-1,106), xticks=[500,1000,2000,3000,4000],
               yticks=[0,25,50,75,100])
        if j == 0:
            ax.axvspan(750,1050, color="#fbe7d8", zorder=0)
            ax.annotate("强共振区", (960,84), (1530,86), color=RUST, fontsize=12,
                        arrowprops=dict(arrowstyle="-", color=RUST))
        for angle, col, ls in [(10, INK, "-"), (15, "#b64c21", (0,(5,2.2)))]:
            ax.plot(df.wavenumber_cm, df[f"obs_{angle}"], lw=1.75, color=col, ls=ls,
                    label=f"{angle}°")
        ax.set_xlabel("波数（cm⁻¹）", labelpad=8)
        ax.legend(loc="upper right", ncol=2, fontsize=13, borderaxespad=.1, columnspacing=1.35,
                  frameon=True, edgecolor="none", facecolor="white", framealpha=1.)
    fig.add_artist(Line2D([.506,.506],[.09,.94], transform=fig.transFigure, color=GRID, lw=1))
    finish(fig, "overview")


def comparison(*, include_refit=True):
    """Show the published V1 parameters on the homepage and add the refit in the detailed study."""
    height = 7.35 if include_refit else 6.02
    scale = 7.35 / height
    fig = plt.figure(figsize=(14, height))
    label(fig,.038,1-.06*scale,"同一波段能看到几个波谷？",22,bold=True)
    label(fig,.966,1-.06*scale,"附件 3    /    硅    /    10°",14,MUTED,ha="right")
    df = pd.read_csv(OUT / "Si_predictions.csv")
    data = pd.read_csv(V2 / "Si_spectra.csv").query("used == 1")
    stats = pd.read_csv(OUT / "periods.csv").query("angle == 10").set_index("model")
    nu = df.wavenumber_cm.to_numpy()
    measured = data.obs_10.to_numpy()
    centers = np.fromstring(stats.loc["obs","centers_cm"], sep=" ")
    rows = [("obs","原始光谱",measured,INK),
            ("paper","V1 论文参数回代",df.paper_0_10.to_numpy(),BLUE)]
    if include_refit:
        rows.append(("v1","V1 同波段重拟合",df.v1_0_10.to_numpy(),BLUE))
    rows.append(("v2_multi","V2 共享厚度" if include_refit else "V2 双角度联合反演",
                 data.multi_fit_10.to_numpy(),TEAL))
    label(fig,.038,1-.138*scale,"纵轴为反射率（%）。左侧列出谷数和平均间距，浅色竖线对齐实测谷底。",13,MUTED)
    for j, (k,title,curve,col) in enumerate(rows):
        y = 1 - (.339 + j*.181)*scale
        t = stats.loc[k]
        label(fig,.038,y+.098*scale,title,15,col,True)
        label(fig,.038,y+.036*scale,f"{int(t.n_valleys)} 个谷  ·  {t.mean_spacing_cm:.1f} cm⁻¹",12.3,MUTED)
        ax = fig.add_axes([.265,y,.695,.155*scale])
        ax.set(xlim=(1600,3110), ylim=(16,44), yticks=[20,30,40],
               xticks=np.arange(1600,3101,200))
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y",color=GRID,alpha=.6)
        for c in centers:
            ax.axvline(c,color="#a0c8bf",lw=1.4,ls=(0,(3,3)))
        ax.plot(nu,curve,lw=2.25,color=col)
        troughs = np.fromstring(t.centers_cm, sep=" ")
        ax.scatter(troughs, np.interp(troughs,nu,curve), s=53, color=col,
                   edgecolors="white",lw=1.2,zorder=5)
        if j < len(rows) - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("波数（cm⁻¹）",labelpad=5)
    finish(fig,"comparison" if include_refit else "paper_vs_v2")


def validation():
    fig = plt.figure(figsize=(14,5.6))
    tab = pd.read_csv(OUT / "scores.csv").query("width > 0 and angle == 'joint'")
    label(fig,.04,.922,"留出波段的反射率误差",22,bold=True)
    label(fig,.96,.922,"MAE / 百分点    ·    越低越好",13,MUTED,ha="right")
    for i,(mat,title) in enumerate(MATERIALS):
        x = .053+.49*i
        label(fig,x,.788,f"{title}  {mat}",16,INK,True)
        ax=fig.add_axes([x,.217,.4,.482])
        for j,(model,name,color) in enumerate([("v1","V1 同波段重拟合",BLUE),
                                                ("v2_multi","V2 共享厚度",TEAL)]):
            values=tab[(tab.material==mat)&(tab.model==model)].sort_values("width").mae
            loc=np.array([3.,.8])-.76*j
            ax.barh(loc,values,.56,color=color,label=name)
            for t,v in zip(loc,values):
                ax.text(v+.075,t,f"{v:.3f}",va="center",fontsize=13,color=color,weight="bold")
        ax.set(xlim=(0,4.55),ylim=(-.46,3.53),xticks=range(5),yticks=[])
        ax.grid(axis="x",color=GRID)
        for t,w in [(3.51,100),(1.31,180)]:
            ax.text(0,t,f"块宽 {w} cm⁻¹",va="bottom",fontsize=12,color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.008),
               ncol=2,columnspacing=3,handlelength=1.35,fontsize=14)
    finish(fig,"validation")


def sensitivity():
    fig=plt.figure(figsize=(14,6.25))
    label(fig,.04,.935,"建模假设改变后，厚度偏移多少？",22,bold=True)
    label(fig,.96,.935,"相对 V2 主估计的差值 / nm",13,MUTED,ha="right")
    s=pd.read_csv(V2/"sensitivity.csv").query("feedback == 1")
    choices=[
        [("6H_like","换用 6H 参数"),("eps_6.78","背景常数 6.78"),
         ("eps_6.36","背景常数 6.36"),("high_only","仅高波数段"),
         ("with_resonance","纳入共振区"),("constant_gain","常量增益")],
        [("index_x0.995","折射率 −0.5%"),("index_x1.005","折射率 +0.5%"),
         ("no_envelope","关闭振幅衰减"),("constant_gain","常量增益"),
         ("angle_plus1","入射角 +1°"),("angle_minus1","入射角 −1°")]]
    for j,(mat,title) in enumerate(MATERIALS):
        d=s[s.material==mat].set_index("case").d_um
        x=.04+j*.49
        label(fig,x,.816,f"{title}  {mat}",16,INK,True)
        label(fig,x+.421,.816,f"基准 {d.reference:.4f} μm",13,MUTED,ha="right")
        ax=fig.add_axes([x+.145,.147,.285,.594])
        lim=210 if not j else 24
        ax.set(xlim=(-lim,lim),ylim=(-.5,5.5),yticks=[],xticks=[-.75*lim,0,.75*lim] if j else [-150,0,150])
        ax.grid(axis="x",color=GRID)
        ax.axvline(0,lw=1.2,color=MUTED)
        for i,(case,caption) in enumerate(choices[j]):
            y=5-i
            diff=(d[case]-d.reference)*1e3
            col=TEAL
            label(fig,x,.147+.594*(y+.5)/6,caption,12.8)
            ax.plot([0,diff],[y,y],lw=3,color=col)
            ax.scatter([diff],[y],s=56,color=col,zorder=4)
            ax.text(diff+(1 if diff>=0 else -1)*.068*lim,y,f"{diff:+.1f}",fontsize=12,
                    ha="left" if diff>=0 else "right",va="center",color=col)
    label(fig,.04,.041,"两图横轴尺度不同。每行只改变所列设定，数值用于敏感性分析。",12,MUTED)
    finish(fig,"sensitivity")


if __name__ == "__main__":
    overview()
    comparison()
    comparison(include_refit=False)
    validation()
    sensitivity()

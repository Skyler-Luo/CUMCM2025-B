# CUMCM2025-B · 碳化硅外延层厚度的确定

🏆 2025 年高教社杯全国大学生数学建模竞赛 B 题，参赛论文荣获**江苏省三等奖**！🎉

[赛题原文](problem/topic-B.pdf) · [原始数据](data/README.md) · [参赛论文](v1_competition/paper/paper.pdf) · [建模报告](v2_research/report/analysis.pdf) · [对照实验](comparison/README.md) · [交互光谱](#交互光谱) · [快速开始](#-快速开始)

赛题给出了碳化硅晶圆（附件 1、2）和硅晶圆（附件 3、4）的红外反射光谱。每组光谱的入射角依次为 10° 和 15°，每条光谱含 7,469 个观测点。

红外光在外延层的上下界面反射，形成干涉条纹。**条纹间距**反映光学厚度，**波谷宽度**反映多次反射的强弱。

![左图为膜内往返零至三次的光路，右图为附件 3 在 10° 下的实测反射率与双光束、多光束模型的拟合曲线](assets/interference.svg)

- **[V1 · 参赛方案](v1_competition/README.md)**　分别分析两个角度的光谱。第二问根据峰谷位置估计膜厚，第三问用传输矩阵法拟合整条光谱。
- **[V2 · 赛后方案](v2_research/README.md)**　联合拟合同一片晶圆的两条光谱，用条纹间距估计膜厚，用波谷形状检验多次反射的影响。

## 📊 外延层厚度（μm）

第二问采用**双光束模型**，只考虑表面反射光和首次返回光。第三问采用**多光束模型**，计入膜内的多次反射。

| 题目与材料 | V1 论文结果 | V2 联合反演 |
|---|---:|---:|
| 第二问·碳化硅 | 7.6883 ± 0.0237 | **7.38005** |
| 第三问·碳化硅 | 7.257 / 7.284 | **7.38025** |
| 第三问·硅 | 7.313 / 7.272 | **3.40667** |

V1 分别估计 10° 和 15° 下的膜厚，第二问取加权平均，第三问按此顺序列出[论文结果](comparison/paper_values.csv)。V2 [联合拟合](v2_research/results/joint.csv)时，两条光谱共用一个膜厚参数。

![碳化硅和硅晶圆在两个入射角下的实测反射率、碳化硅的强共振区及 V2 多光束模型的膜厚估计](assets/overview.png)

对于硅，V1 的膜厚估计值约为 V2 的两倍。附件 3 的[实测波谷间距](#波谷间距)更接近 V2 的预测。

## 🔬 三问的建模方法

### 问题一 · 从干涉条纹求膜厚

记真空波数为 ν（cm⁻¹），膜厚为 d（μm），折射率为 n(ν)，入射角为 θ。在吸收较弱、界面相移近似恒定的波段，将两束反射光的光程差除以真空波长，得到干涉级次

$$
m(\nu)=2\times10^{-4}d\,\nu\sqrt{n(\nu)^2-\sin^2\theta}
$$

式中 10⁻⁴ 是微米到厘米的换算系数。相邻波谷相差一个级次，因此在折射率近似不变时，**外延层越厚，波谷间距越小**。

V1 直接匹配波峰和波谷的干涉级次。V2 在考虑材料色散后，用条纹周期估计膜厚初值。

<details>
<summary>查看参赛论文中的光路图</summary>

**双光束**　表面反射光与首次返回光

![双光束干涉光路](v1_competition/paper/img/image1.png)

**多光束**　光在膜内多次往返

![多光束干涉光路](v1_competition/paper/img/image2.png)

</details>

### 问题二 · 碳化硅厚度反演

**V1** 用 Drude–Sellmeier 模型描述材料色散。对两条光谱分别做小波去噪，定位峰谷，再用差分进化算法估计膜厚和载流子参数，使波峰级次接近整数、波谷级次接近半整数。

**V2** 用声子振子模型描述晶格振动，用 Drude 项描述自由载流子的响应。先在 1600–4000 cm⁻¹ 波段扫描候选膜厚，再避开强共振区，拟合 450–750 cm⁻¹ 和 1050–4000 cm⁻¹ 两段原始光谱。拟合时，两条光谱共用膜厚和材料参数，仪器增益则分别估计。

<details>
<summary>查看 V1 的去噪、极值点与级次拟合结果</summary>

![V1 参赛方案极值点拟合汇总](v1_competition/results/figures/combined_summary.png)

[原始光谱](v1_competition/results/figures/raw_spectra_analysis.png) · [小波去噪](v1_competition/results/figures/wavelet_denoising_summary.png) · [去噪残差](v1_competition/results/figures/denoising_residual_analysis.png) · [峰谷定位](v1_competition/results/figures/spectrum_extrema.png) · [干涉级次](v1_competition/results/figures/interference_orders.png) · [复折射率](v1_competition/results/figures/refractive_index.png) · [折射率曲面](v1_competition/results/figures/n_surface.png)

</details>

<details>
<summary>查看 V2 的厚度扫描、联合拟合与残差</summary>

![两种材料的候选厚度得分，主峰分别位于 7.46 和 3.42 微米](v2_research/figures/scan.png)

![碳化硅双角度拟合及反射率残差](v2_research/figures/SiC_fit.png)

[光学参数](v2_research/results/parameters.json) · [单角度估计](v2_research/results/single.csv) · [联合估计](v2_research/results/joint.csv)

</details>

### 问题三 · 多次反射对膜厚估计的影响

V2 用 a 表示表面的振幅反射系数，用 B 表示光在膜内往返一次的复振幅因子。B 包含传播、衬底反射和相干衰减。对每种偏振，双光束模型的振幅反射系数为

$$
r_{\mathrm{two}}=a+(1-a^2)B
$$

每多往返一次，返回光的复振幅就乘以 −aB。叠加表面反射光和各次返回光，得到多光束模型的振幅反射系数

$$
r_{\infty}=\frac{a+B}{1+aB}
$$

- **硅**　多次反射使波谷变窄。在 10° 的实测光谱中，940.61 cm⁻¹ 处波谷的半深宽度占两侧峰间距的 **32.1%**。双光束模型预测为 49.9%，多光束模型预测为 **32.2%**。计入多次反射后，双角度联合估计的膜厚从 3.43460 μm 降至 3.40667 μm。
- **碳化硅**　用多光束模型拟合实测光谱，估计膜厚为 7.38025 μm。逐点扣除模型算出的高阶反射项，再用双光束模型拟合，结果为 7.38023 μm。

[硅的波谷形状](v2_research/figures/valley.png) · [谷宽数据](v2_research/results/valley.csv) · [硅全谱拟合](v2_research/figures/Si_fit.png) · [碳化硅修正结果](v2_research/results/SiC_corrected_fits.csv) · [多光束推导（报告第 6 页）](v2_research/report/analysis.pdf#page=6)

## 📈 两套方案的光谱对照

### 波谷间距

在 1600–3110 cm⁻¹ 波段，硅晶圆的实测光谱（附件 3，10°）有 **4 个波谷**，平均间距为 **423.6 cm⁻¹**。

将论文公布的硅参数代入 V1 全谱模型，同一波段内出现 7 个波谷，平均间距为 199.2 cm⁻¹。V2 的联合拟合曲线有 **4 个波谷**，平均间距为 **423.8 cm⁻¹**，与实测值接近。

![附件 3 实测光谱、V1 论文参数预测曲线与 V2 联合拟合曲线的波谷位置](assets/paper_vs_v2.png)

[硅的拟合参数（论文正文第 24 页）](v1_competition/paper/paper.pdf#page=25) · [波谷位置与间距](comparison/results/periods.csv) · [留出波段的预测误差](comparison/README.md#同波段预测)

### 交互光谱

下载[交互光谱文件](v2_research/interactive/explore.html)，用浏览器打开后即可切换附件和模型。横向拖动放大波段，双击复位。选中波段后可查看残差和区间误差，也可导出 CSV。

<details>
<summary>查看材料参数、波段选择与角度约束的影响</summary>

- **碳化硅**　将 4H 型等效光学参数换成 6H 型参数，膜厚估计值从 7.38 μm 增至 7.54 μm。
- **硅**　将模型中的背景折射率调高或调低 0.5%，膜厚估计值相应减小或增大约 0.017 μm。

![模型设定对碳化硅和硅外延层厚度估计值的影响](assets/sensitivity.png)

[敏感性分析](v2_research/results/sensitivity.csv) · [逐段删除](v2_research/results/delete_block.csv) · [跨材料光程修正](v2_research/results/angle_transfer.csv)

</details>

## 🚀 快速开始

可直接查阅[参赛图表](v1_competition/results/figures/)、[V2 拟合结果](v2_research/results/)和[交互光谱](#交互光谱)。如需重新计算，在项目根目录用 Python 3.11 运行以下命令。

```bash
python -m pip install -r requirements.txt
python -B v1_competition/src/run_multi_angle_analysis.py
python -B v2_research/src/run.py --basic
```

- **V1** 输出第二问在 10° 和 15° 下的膜厚估计值及其加权平均值。
- **V2** 读取四份 Excel 文件，将双光束和多光束模型的拟合结果写入 `v2_research/basic/`。

<details>
<summary>查看 V1 全谱拟合、V2 完整分析和对照实验的运行方法</summary>

V1 第三问的[全谱拟合命令](v1_competition/README.md#使用方法)按附件列出，拟合图和数据保存在 `v1_competition/runs/figures/`。[对照实验](comparison/README.md#第三问的厚度复核)比较了不同搜索范围下的膜厚估计。

```bash
# V2 反演、交叉验证、数值检验和绘图
python -B v2_research/src/run.py
python -B v2_research/src/verify.py
python -B v2_research/src/figures.py
python -B v2_research/tests/test_optics.py

# 从保存的参数重建对照表和交互光谱
python -B comparison/compare.py
python -B comparison/figures.py
python -B v2_research/interactive/explorer.py
python -B tools/check_project.py
```

[从头运行全部对照实验](comparison/README.md#复现实验) · [生成建模报告](v2_research/README.md#报告排版)

</details>

## 📁 项目结构

| 目录 | 内容 |
|---|---|
| [problem](problem/) | B 题原文 |
| [data](data/README.md) | 四份原始光谱及对应的 CSV 文件 |
| [v1_competition](v1_competition/README.md) | 参赛论文、代码和图表 |
| [v2_research](v2_research/README.md) | 联合反演、模型验证和建模报告 |
| [comparison](comparison/README.md) | 膜厚、波谷间距和预测误差对比 |
| [tools](tools/) | 数据转换和项目检查脚本 |

## 🙏 致谢

感谢老师的悉心指导，也谢谢并肩作战的队友们！

## 📧 联系方式

欢迎在 [GitHub Issues](https://github.com/Skyler-Luo/CUMCM2025-B/issues) 里交流建模思路或反馈代码问题，也可以发邮件到 [lxywasd@gmail.com](mailto:lxywasd@gmail.com)。

---

⭐ 如果这两套解法对你有启发，欢迎点个 **[Star](https://github.com/Skyler-Luo/CUMCM2025-B)**！

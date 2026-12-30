# V1 · 原始参赛方案

[项目首页](../README.md)　[参赛论文 PDF](paper/paper.pdf)　[参赛图表](results/figures/)　[复算与对比](../comparison/README.md)

2025 年高教社杯全国大学生数学建模竞赛 B 题，江苏省三等奖。参赛方案以 Drude–Sellmeier 模型描述材料色散，分别用干涉级次和全谱反射率求解外延层厚度。

## 三问的求解方法

| 问题 | 计算方法 | 入口 |
|---|---|---|
| 单次内部反射 | 用折射定律、相位差和干涉级次联系波数与膜厚 | [论文](paper/paper.pdf) · [光路示意](paper/img/image1.png) |
| SiC 厚度 | 小波去噪后定位峰谷，差分进化求解厚度和外延层材料参数 | [极值点法](src/iterative_extremum_fitter.py) · [双角度汇总](src/run_multi_angle_analysis.py) |
| 多光束干涉 | Drude–Sellmeier 复折射率和单层膜传输矩阵，分别拟合四条反射光谱 | [全谱法](src/full_spectrum_thickness.py) · [光路示意](paper/img/image2.png) |

对于以 cm⁻¹ 为单位的波数 $\nu$ 和以 μm 为单位的厚度 $d$，V1 第二问使用

$$
m(\nu)=2\times10^{-4} d\,\nu\sqrt{\max(0,\operatorname{Re}(n)^2-\sin^2\theta)}.
$$

对波峰计算到最近整数级次的距离，对波谷计算到最近半整数级次的距离。以两类距离的平方和为目标函数，用差分进化算法估计膜厚和材料参数。

![原始极值点拟合综合结果](results/figures/combined_summary.png)

## 论文结果与代码复算

论文值与不确定度取自正文第 16、24、25 页，复算列为原流程的优化点估计。厚度单位为 μm。

| 问题 | 附件 | 入射角 | 论文值 | 代码点估计 |
|---|---|---:|---:|---:|
| 第二问 SiC | 1 | 10° | 7.746 ± 0.036 | 7.7466 |
| 第二问 SiC | 2 | 15° | 7.646 ± 0.031 | 7.6457 |
| 第二问 SiC | 1、2 | 加权 | 7.6883 ± 0.0237 | 7.6886 |
| 第三问 SiC | 1 | 10° | 7.257 ± 0.087 | 2.6855 |
| 第三问 SiC | 2 | 15° | 7.284 ± 0.053 | 2.8031 |
| 第三问 Si | 3 | 10° | 7.313 ± 0.056 | 4.3738 |
| 第三问 Si | 4 | 15° | 7.272 ± 0.063 | 4.3425 |

第二问中，两个角度的厚度相差约 1.31%。按逆方差加权，论文结果为 **7.6883 μm**，代码复算为 **7.6886 μm**。

第三问采用两组厚度搜索范围。论文附录为 6–15 μm，仓库代码为 2–10 μm。[搜索范围对照与逐角度复算](../comparison/README.md#第三问的厚度复核) · [参赛版本提交](https://github.com/Skyler-Luo/CUMCM2025-B/tree/7525e86d63d7a47ab1aef0e31d0bc4c130e30d0b)

## 使用方法

在仓库根目录运行以下命令。可视化脚本读取 `data/csv/` 下的四份光谱，将图表和去噪数据分别写入 `v1_competition/runs/figures/` 和 `v1_competition/runs/denoised/`。

```bash
python -m pip install -r v1_competition/requirements.txt
python -B v1_competition/src/data_visualization_analysis.py
python -B v1_competition/src/run_multi_angle_analysis.py
```

以附件 1 为例，`--plot` 将极值点、残差直方图、残差散点图和折射率曲面保存到 `v1_competition/runs/figures/附件1/`。添加 `--no-advanced` 可跳过三维图。

```bash
python -B v1_competition/src/iterative_extremum_fitter.py data/csv/附件1.csv --angle 10 --material sic --plot
```

第三问使用全局优化。`--bootstrap 0` 计算点估计，拟合图与 CSV 写入 `runs/figures/`。

```bash
python -B v1_competition/src/full_spectrum_thickness.py data/csv/附件1.csv --angle 10 --material sic --method global --bootstrap 0 --save-figures --save-data
python -B v1_competition/src/full_spectrum_thickness.py data/csv/附件2.csv --angle 15 --material sic --method global --bootstrap 0 --save-figures --save-data
python -B v1_competition/src/full_spectrum_thickness.py data/csv/附件3.csv --angle 10 --material si --method global --bootstrap 0 --save-figures --save-data
python -B v1_competition/src/full_spectrum_thickness.py data/csv/附件4.csv --angle 15 --material si --method global --bootstrap 0 --save-figures --save-data
```

- `--bootstrap 50` 启用 50 次重复拟合。代码按残差标准差生成高斯扰动，论文采用残差有放回抽样。[复算结果](../comparison/results/v1_bootstrap.csv)
- `--plot` 额外弹出图窗。`--output-dir`、`--figure-dpi` 和 `--figure-format` 可修改导出选项。命令行保留了 `lm` 参数名，内部调用的是有界 `trf`。
- 原流程以去噪后的 0–1 反射率计算误差，版本间对照以原始反射率百分数计分，误差单位为百分点。

## 原始文件索引

[原始光谱](results/figures/raw_spectra_analysis.png) · [去噪汇总](results/figures/wavelet_denoising_summary.png) · [去噪残差](results/figures/denoising_residual_analysis.png)

[极值点](results/figures/spectrum_extrema.png) · [干涉级次](results/figures/interference_orders.png) · [折射率](results/figures/refractive_index.png) · [参数曲面](results/figures/n_surface.png) · [迭代记录](results/figures/de_history.png)

[附件 1 拟合图](results/figures/附件1_fit_summary.png) · [附件 2 拟合图](results/figures/附件2_fit_summary.png) · [附件 3 拟合图](results/figures/附件3_fit_summary.png) · [附件 4 拟合图](results/figures/附件4_fit_summary.png)

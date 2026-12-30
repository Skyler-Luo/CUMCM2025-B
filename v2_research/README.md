# V2 · 双角度红外干涉测厚

[项目首页](../README.md)　[原始数据](../data/README.md)　[参赛方案](../v1_competition/README.md)　[跨版本实验](../comparison/README.md)

对每片晶圆的 10° 和 15° 红外反射光谱联合拟合，用条纹间距估计膜厚，再用波谷形状和留出波段的预测误差检验多次反射的影响。

- [建模报告](report/analysis.pdf)　共 11 页，包含三问推导、厚度估计、分波段验证和敏感性分析。[材料参数与参考文献](report/analysis.pdf#page=11)
- [交互光谱](interactive/explore.html)　下载后在浏览器中切换附件、模型和预测方式。横向拖动放大，双击复位。区间 MAE 和 RMSE 随选区更新，选中波段可导出为 CSV。
- [结果目录](results/)　包含逐点拟合、残差、交叉验证预测和修正后的膜厚估计。

## 主要结果

|题目|材料|10° 单独拟合 / μm|15° 单独拟合 / μm|同一晶圆联合估计 / μm|
|---|---|---:|---:|---:|
|第二问，双光束|SiC|7.4176|7.3439|7.38005|
|第三问，多光束|SiC|7.4176|7.3446|7.38025|
|第三问，多光束|Si|3.4235|3.3972|3.40667|

采用 4H 型等效光学参数，碳化硅的多光束厚度估计为 **7.38 μm**。换用 6H 型参数后为 7.54 μm。硅采用室温红外色散关系和自由载流子修正，厚度估计为 **3.41 μm**。

将双光束模型换为多光束模型，硅的留出反射率 MAE 在 100 和 180 cm⁻¹ 两种分块下分别降低 84.73% 和 84.12%，碳化硅分别降低 1.26% 和 0.29%。从碳化硅实测光谱中扣除高阶反射后，再用双光束模型拟合，得到 [7.38023 μm](results/SiC_corrected_fits.csv)。

## 光谱与模型

在 1600–4000 cm⁻¹ 波段，先去除缓慢变化的光谱背景，再按 0.02 μm 的步长扫描 0.5–40 μm 的候选厚度。选取得分最高、间距至少为 0.4 μm 的三个峰作为初值。用子样本筛选出损失最小的一组参数，再用拟合波段内的全部观测点优化。

![候选厚度与周期评分](figures/scan.png)

碳化硅的背景介电函数采用声子振子模型，硅采用室温红外色散关系，两者均加入 Drude 项。对 s、p 偏振分别计算反射率，再取等权平均。双光束模型保留表面反射光和首次返回光，多光束模型叠加各阶返回光。两个角度共享膜厚和材料参数，各自拟合二次增益。

![SiC 联合反演与光谱残差](figures/SiC_fit.png)

![Si 联合反演与光谱残差](figures/Si_fit.png)

附件 3 的深谷位于 940.61 cm⁻¹。半深宽度与两侧峰间距之比实测为 **0.321**，双光束模型预测为 0.499，多光束模型预测为 **0.322**。附件 4 的实测值为 0.323，多光束预测为 0.322。[波谷及半深点位置](results/valley.csv)

![硅深谷的形状与局部宽度](figures/valley.png)

[两个角度独立拟合](results/single.csv)时，硅的厚度相差 0.026 μm。引入角度相关的光程修正后，100 cm⁻¹ 分块下的留出 MAE 从 0.454 降至 0.216 个百分点，联合厚度由 3.4067 变为 3.4103 μm。[跨材料光程修正](results/angle_transfer.csv) · [两套方案对照](../comparison/README.md)

## 从原始数据复算

在项目根目录使用 Python 3.11 运行。

```powershell
python -m pip install -r v2_research/requirements.txt
python -B v2_research/tests/test_optics.py
python -B v2_research/src/run.py
python -B v2_research/src/verify.py
python -B v2_research/src/figures.py
python -B v2_research/interactive/explorer.py
```

- `run.py --basic` 从四份 Excel 读取数据，完成输入检查、厚度扫描和双光束、多光束拟合，结果写入 `v2_research/basic/`。
- `run.py` 完整运行后把结果写入 `v2_research/results/`。使用 `--out 目录` 指定其他输出位置。
- `verify.py` 核对逐点预测、留出误差和反射率范围，计算高阶修正量、半深宽度及跨材料光程修正，并检验扫描范围和初值对结果的影响。
- `test_optics.py` 用 100 束返回光的显式求和结果检验反射公式，覆盖零膜厚、无界面、被动性和含噪合成光谱的厚度反演。
- `figures.py` 用结果表生成报告插图，中文字体可选微软雅黑或 Noto Sans CJK SC。

- `explorer.py` 将 V2 结果与 [对照实验结果](../comparison/README.md#复现实验) 打包成离线交互页。

### 报告排版

[报告正文](report/source/content.txt)用 `%%` 分页，`|` 分隔表格列，`=` 标记公式，`!` 引用插图。[样式表](report/source/style.css)设置 A4 版面、标题层级和图表样式。

```powershell
python -B v2_research/report/source/build.py --html-only
```

运行后打开 `v2_research/report/source/index.html` 预览。生成 PDF 时，安装 Node.js、Playwright 和 Chrome 或 Edge，去掉 `--html-only` 运行。脚本逐页检查边界后导出 [analysis.pdf](report/analysis.pdf)。可通过 `CHROME_PATH` 指定浏览器路径。

## 计算约定与文件索引

- `optics.py` 中对每个偏振采用同一切向电场约定，`feedback=0` 表示只计算首个返回波，`feedback=1` 表示相干求和。两角度共同估计厚度和材料参数，各有独立的慢变增益。
- [input_audit.csv](results/input_audit.csv) 记录原始 Excel 的 SHA-256、采样网格、最高反射率与入选点数。
- `joint.csv` 与 `single.csv` 分别记录共享厚度拟合和单角度独立拟合。列 `mae`、`rmse` 和 `max_abs` 均使用反射率百分点，`d_um` 使用微米。
- `*_scan.csv`、`*_starts.csv`、`wide_scan.csv`、`carrier_starts.csv` 记录周期扫描、局部极值起点和材料参数起点检验。
- `*_spectra.csv` 中 `used=0` 的点保留原始观测，模型列为空。`fit` 含增益，`optical` 为不含增益的反射率百分数，`res` 为实测减预测，`loop` 为两偏振中较大的往返振幅比。
- `parameters.json` 记录软件版本和模型参数。F 与 S 是归一化的等离子体频率平方，g 是衬底归一化阻尼。增益为 1 加上 c0、c1、c2 对应的常数、一次和二次项。b 是有效相干衰减系数。
- `cv.csv`、`folds.csv` 与 `*_cv100.csv`、`*_cv180.csv` 分别给出总体、逐折和逐点的留出结果。`slack` 引入两角度间的光程差异，`sharp` 固定 b=0，`constant_gain` 采用常量增益。
- `valley.csv`、`loop.csv`、`feedback.csv` 记录谷形、分波段高阶影响和连续调节高阶返回系数的结果。
- [碳化硅修正结果](results/SiC_corrected_fits.csv)列出扣除高阶反射后的膜厚估计。运行 `python -B v2_research/src/verify.py` 可在本地生成 `v2_research/results/SiC_correction.csv`，查看各波数的修正量和修正光谱。
- [sensitivity.csv](results/sensitivity.csv)、[delete_block.csv](results/delete_block.csv) 和 [angle_transfer.csv](results/angle_transfer.csv) 分别记录参数敏感性、逐段删除和跨材料光程修正实验。`sign` 为 1、0、−1 时分别表示同向修正、无修正和反向修正。

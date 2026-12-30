<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>红外干涉光谱对照 · 2025 数模 B 题</title>
<style>__style.css__</style>
</head>
<body>
<main>
  <header>
    <div class="identity">
      <svg aria-hidden="true" viewBox="0 0 52 37" width="52" height="37" fill="none" stroke-width="3.3" stroke-linecap="round">
        <path d="M2 18 Q10 -11 17 18 T32 18 T48 18" stroke="#00796d"/>
        <path d="M2 24 Q13 2 25 24 T48 24" stroke="#2654a2"/>
      </svg>
      <h1>红外干涉光谱对照</h1>
      <span class="course">2025 全国大学生数学建模竞赛 B 题</span>
    </div>
    <button id="download"><svg width="17" height="17" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M10 2v10m-4-4 4 4 4-4M3 13v4h14v-4"/></svg>导出区间 CSV</button>
  </header>
  <nav aria-label="选择附件" id="files"></nav>
  <section class="instrument">
    <div class="selectors">
      <label>参照曲线<select id="ref"></select></label>
      <label>评价方式<select id="kind">
        <option value="0">拟合波段</option>
        <option value="100">留出预测 · 100 cm⁻¹</option>
        <option value="180">留出预测 · 180 cm⁻¹</option>
      </select></label>
    </div>
    <div class="plot">
      <div id="bands" aria-label="波段选择"></div>
      <div class="legend">
        <button aria-pressed="true" data-line="obs"><i></i>实测</button>
        <button aria-pressed="true" data-line="ref"><i></i><span id="refname"></span></button>
        <button aria-pressed="true" data-line="multi"><i></i>V2 联合多光束</button>
      </div>
      <canvas id="chart" tabindex="0" aria-label="上图为反射率，下图为实测减预测的残差。左右键选点，Esc 还原全谱。"></canvas>
      <div id="value"></div>
      <div class="rail">
        <span>全谱定位</span>
        <canvas id="overview" aria-label="全谱概览。拖动或点击调整主图所选区间。"></canvas>
        <button id="reset">还原全谱</button>
      </div>
    </div>
    <aside>
      <div id="range"></div>
      <div id="count"></div>
      <table aria-label="所选区间内的预测误差">
        <thead><tr><th>误差指标</th><th id="metricRef">参照</th><th>V2 联合</th></tr></thead>
        <tbody>
          <tr><th>MAE</th><td id="maeRef"></td><td id="maeV2"></td></tr>
          <tr><th>RMSE</th><td id="rmseRef"></td><td id="rmseV2"></td></tr>
        </tbody>
      </table>
      <p class="muted">误差单位为反射率百分点。灰底区域不计分。</p>
      <div class="estimates">
        <h2>全量厚度估计 <span>μm</span></h2>
        <div><span id="dName"></span><b id="dRef"></b></div>
        <div><span>V2 联合多光束</span><b id="dV2"></b></div>
      </div>
      <p id="note"></p>
      <p id="mode"></p>
    </aside>
  </section>
  <footer>主图横向拖动可放大，双击还原。点击图例可隐藏曲线，方向键可逐点查看。残差为实测减预测。<span>所有数据均嵌入本页，可离线查看。</span></footer>
</main>
<script type="application/json" id="spectra">__DATA__</script>
<script>__chart.js__</script>
</body>
</html>

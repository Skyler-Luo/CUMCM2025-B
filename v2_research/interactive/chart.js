"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("spectra").textContent);
const nu = data.nu, canvas = $("chart"), rail = $("overview");
const ink = "#142e44", blue = "#2654a2", green = "#00796d", orange = "#b65022";
const refs = {
  v1: ["V1 同波段重拟合", "V1 逐角度拟合，使用与 V2 一致的波段和原始反射率。", blue],
  paper: ["V1 论文参数回代", "将原论文第 24 页的五个硅参数代入 V1 代码，保留论文公布的有效位数。", blue],
  v1_native: ["V1 原流程复算", "沿用仓库原始全谱算法与小波去噪，显示全局优化的点估计。图中只展示共同评价波段。", blue],
  passive: ["V1 符号对照", "只改变复折射率与传输矩阵的符号配合，按同一波段重拟合。这是单独的诊断实验。", blue],
  two: ["V2 联合双光束", "同一块晶圆共享厚度。双光束保留表面和第一次内部返回光，多光束对后续返回光相干求和。", orange],
  v2_single: ["V2 单角度多光束", "只用当前角度拟合。独立估计允许两个角度得到不同厚度，联合估计要求同片共享厚度。", orange]
};
const colors = {obs:ink, ref:blue, multi:green};
const visible = {obs:true, ref:true, multi:true};
let file=2, a=0, b=nu.length-1, focusIndex=null, dragStart=null, railStart=null;
let current, lines, folds, coords, spans, ref="v1";
const material = () => file < 2 ? "SiC" : "Si";
const angle = () => file % 2 ? "15" : "10";
const kind = () => $("kind").value;
const clamp = (i,lo,hi) => Math.max(lo, Math.min(i,hi));
const index = x => clamp(Math.round((x-nu[0])*(nu.length-1)/(nu.at(-1)-nu[0])),0,nu.length-1);
const button = (box, text, action) => {
  const el=document.createElement("button");
  el.textContent=text; el.onclick=action; $(box).append(el); return el;
};
function choose(i, preset=0) {
  file=i;
  current=data[material()][angle()];
  [...$("files").children].forEach((el,j)=>el.setAttribute("aria-pressed",i===j));
  spans=[["全谱",nu[0],nu.at(-1)]];
  if (file<2) spans.push(["共振区",700,1100],["低波数",450,750],["主要条纹",1050,2350]);
  else spans.push(["波谷对照",1600,3110],["最深谷",660,1210],["低波数",450,1600]);
  spans.push(["高波数",1600,4000]);
  $("bands").replaceChildren();
  spans.forEach(([title,x,y],j)=>button("bands",title,()=>zoom(x,y,j)));
  choices();
  zoom(spans[preset][1],spans[preset][2],preset);
}
function choices() {
  const list=Object.keys(refs).filter(k=>current.lines[k+"_"+kind()]);
  if (!list.includes(ref)) ref="v1";
  $("ref").replaceChildren(...list.map(k=>new Option(refs[k][0],k)));
  $("ref").value=ref;
}
function zoom(x,y,selected=-1) {
  a=index(x); b=index(y);
  if(nu[a]<x) a++;
  if(nu[b]>y) b--;
  if (b-a<10) { a=clamp(a-5,0,nu.length-11); b=a+10; }
  if(a===0 && b===nu.length-1) selected=0;
  focusIndex=dragStart=railStart=null;
  [...$("bands").children].forEach((el,i)=>el.setAttribute("aria-pressed",i===selected));
  evaluate();
}
function reset(){zoom(nu[0],nu.at(-1),0)}
function evaluate(){
  const [name,why,color]=refs[ref], key=kind(), src=current.lines;
  lines={obs:src.obs,ref:src[ref+"_"+key],multi:src["multi_"+key]};
  folds=src["fold"+key];
  colors.ref=color;
  document.documentElement.style.setProperty("--ref",color);
  $("refname").textContent=$("dName").textContent=name;
  $("metricRef").textContent=ref==="two"?"双光束":ref==="v2_single"?"单角度":"V1";
  $("note").textContent=why;
  $("mode").textContent=(file<2?"SiC 主模型排除 750–1050 cm⁻¹ 共振带。":"")+
    (folds?"每折重新估计参数，曲线在折间断开。上方厚度来自全量拟合。":
           "缩放只更新区间误差，厚度沿用全量估计。");
  $("dRef").textContent=current.thickness[ref].toFixed(ref==="paper"?3:4);
  $("dV2").textContent=current.thickness.multi.toFixed(4);
  $("range").textContent=nu[a].toFixed(1)+" – "+nu[b].toFixed(1)+" cm⁻¹";
  let n=0;
  for(const [k,id] of [["ref","Ref"],["multi","V2"]]){
    let total=0,square=0;
    n=0;
    for(let i=a;i<=b;i++){
      if(lines.ref[i]==null || lines.multi[i]==null) continue;
      const e=lines.obs[i]-lines[k][i];
      n++;total+=Math.abs(e);square+=e*e;
    }
    $("mae"+id).textContent=n?(total/n).toFixed(3):"—";
    $("rmse"+id).textContent=n?Math.sqrt(square/n).toFixed(3):"—";
  }
  $("count").textContent="计分 "+n.toLocaleString("en-US")+" / "+(b-a+1).toLocaleString("en-US")+" 个采样点";
  draw(); drawRail();
}
function surface(el){
  const w=el.clientWidth,h=el.clientHeight,pixel=Math.min(2,window.devicePixelRatio||1);
  if(!w || !h) return null;
  if(el.width!==Math.round(w*pixel)||el.height!==Math.round(h*pixel)){
    el.width=Math.round(w*pixel);el.height=Math.round(h*pixel);
  }
  const g=el.getContext("2d");
  g.setTransform(pixel,0,0,pixel,0,0);g.clearRect(0,0,w,h);
  return {g,w,h};
}
function drawRail(left=a,right=b){
  const state=surface(rail);if(!state)return;
  const {g,w,h}=state, x=i=>i*w/(nu.length-1);
  const y=v=>h-3-(h-6)*v/105;
  g.lineWidth=1.4;g.strokeStyle="#4c697f";g.beginPath();
  for(let i=0;i<nu.length;i++)g.lineTo(x(i),y(lines.obs[i]));
  g.stroke();g.fillStyle="#d6e0e8a0";
  g.fillRect(0,0,x(left),h);g.fillRect(x(right),0,w-x(right),h);
  g.fillStyle="#00867522";g.fillRect(x(left),0,x(right)-x(left),h);
  g.strokeStyle=green;g.lineWidth=1.5;g.strokeRect(x(left),.75,x(right)-x(left),h-1.5);
  g.fillStyle=green;
  for(const i of [left,right])g.fillRect(clamp(x(i)-2,0,w-4),h*.24,4,h*.52);
}
function readout(){
  const box=$("value"),i=focusIndex;
  box.replaceChildren();
  if(i==null) {
    box.textContent="移动指针查看反射率，横向拖动放大区间";
    return;
  }
  const item=(s,col)=>{
    const el=document.createElement("span");
    el.textContent=s;el.style.color=col;box.append(el);
  };
  item(nu[i].toFixed(3)+" cm⁻¹",ink);
  for(const [k,label] of [["obs","实测"],["ref","参照"],["multi","V2 联合"]]){
    if(!visible[k])continue;
    const v=lines[k][i];
    item(label+" "+(v==null?"未纳入":v.toFixed(3)+"%"),colors[k]);
  }
  if(folds && folds[i]!=null)item("第 "+(folds[i]+1)+" 折",ink);
}
function draw(){
  const state=surface(canvas);
  if(!state)return;
  const {g,w,h}=state;
  const l=w>500?54:41,r=w-14,lo=nu[a],hi=nu[b];
  const X=v=>l+(v-lo)*(r-l)/(hi-lo);
  const p1=29,p2=Math.round(.59*h),p3=p2+46,p4=h-42;
  coords={l,r};
  let mn=Infinity,mx=-Infinity,ma=0,n=0;
  for(let i=a;i<=b;i++){
    for(const k of Object.keys(lines)){
      const v=lines[k][i];
      if(!visible[k]||v==null)continue;
      mn=Math.min(mn,v);mx=Math.max(mx,v);
      if(k!=="obs"){ma=Math.max(ma,Math.abs(lines.obs[i]-v));n++}
    }
  }
  if(!Number.isFinite(mn)){mn=0;mx=1}
  const pad=Math.max(.02,(mx-mn)*.08);
  mn=Math.max(0,mn-pad);mx+=pad;ma=Math.max(.001,ma*1.08);
  const Y=y=>p2-(p2-p1)*(y-mn)/(mx-mn), E=e=>(p3+p4)/2-(p4-p3)*e/(2*ma);
  function line(x,y,x2,y2,color,width=1){
    g.strokeStyle=color;g.lineWidth=width;g.beginPath();g.moveTo(x,y);g.lineTo(x2,y2);g.stroke();
  }
  g.fillStyle="#e6ebef";
  const blocked=[[nu[0],450],[4000,nu.at(-1)]];
  if(file<2)blocked.push([750,1050]);
  for(let [x,y] of blocked){
    x=Math.max(lo,x);y=Math.min(hi,y);
    if(x<y)for(const [u,v] of [[p1,p2],[p3,p4]])g.fillRect(X(x),u,X(y)-X(x),v-u);
  }
  g.font=(w>500?"13":"11")+"px Segoe UI,Microsoft YaHei,sans-serif";
  g.fillStyle="#486274";g.textAlign="left";
  g.fillText("反射率 / %",l,16);g.fillText("残差 / 百分点",l,p3-13);
  g.textAlign="right";
  function axis(y,value,range){
    line(l,y,r,y,"#dce6eb");
    g.fillText(value.toFixed(range<.1?3:range<1?2:range<15?1:0),l-6,y+4);
  }
  const target=(mx-mn)/4, unit=10**Math.floor(Math.log10(target));
  const tick=unit*[1,1.5,2,2.5,3,4,5,6,8,10].find(x=>x*unit>=target);
  for(let t=Math.ceil(mn/tick)*tick;t<=mx;t+=tick)axis(Y(t),t,tick*3);
  if(n)for(const j of [-1,0,1])axis(E(j*ma),j*ma,ma);
  let width=(hi-lo)/(w>640?9:w>440?6:4),step=10**Math.floor(Math.log10(width));
  step*=[1,2,2.5,5,10].find(k=>k*step>=width)||10;
  g.textAlign="center";
  for(let x=Math.ceil(lo/step)*step;x<=hi;x+=step){
    const z=X(x);if(z>r-5)continue;
    line(z,p4,z,p4+4,"#95aab6");
    g.fillText(x.toFixed(Number.isInteger(step)?0:1),z,p4+18);
  }
  g.fillText("波数 / cm⁻¹",(l+r)/2,h-2);
  for(const k of ["obs","ref","multi"]){
    if(!visible[k])continue;
    g.strokeStyle=colors[k];g.lineWidth=k==="obs"?3.2:2;
    g.globalAlpha=k==="obs"?.87:1;
    g.setLineDash(k==="ref"?[7,4]:[]);
    for(const residual of k==="obs"?[false]:[false,true]){
      g.beginPath();let pen=false;
      for(let i=a;i<=b;i++){
        const v=lines[k][i];
        if(v==null){pen=false;continue}
        const x=X(nu[i]), y=residual?E(lines.obs[i]-v):Y(v);
        if(folds && k!=="obs" && folds[i]!==folds[i-1])pen=false;
        if(pen)g.lineTo(x,y);else g.moveTo(x,y);
        pen=true;
      }
      g.stroke();
    }
    g.setLineDash([]);g.globalAlpha=1;
  }
  if(!n)g.fillText("当前区间无可见模型值",(l+r)/2,(p3+p4)/2);
  if(dragStart!=null && focusIndex!=null){
    g.fillStyle="#00796d24";g.fillRect(X(nu[dragStart]),p1,X(nu[focusIndex])-X(nu[dragStart]),p4-p1);
  }
  if(focusIndex!=null){
    const i=focusIndex,x=X(nu[i]);
    line(x,p1,x,p4,"#86a2b2");
    for(const k of Object.keys(lines)){
      const v=lines[k][i];
      if(v==null||!visible[k])continue;
      g.beginPath();g.fillStyle=colors[k];g.arc(x,Y(v),3.4,0,2*Math.PI);g.fill();
    }
  }
  readout();
}
function position(e){
  const f=(e.clientX-canvas.getBoundingClientRect().left-coords.l)/(coords.r-coords.l);
  return clamp(index(nu[a]+f*(nu[b]-nu[a])),a,b);
}
canvas.onpointermove=e=>{focusIndex=position(e);draw()};
canvas.onpointerdown=e=>{
  if(e.button!==0)return;
  canvas.setPointerCapture(e.pointerId);dragStart=focusIndex=position(e);draw();
};
canvas.onpointerup=e=>{
  focusIndex=position(e);const start=dragStart;dragStart=null;
  if(start!=null&&Math.abs(start-focusIndex)>12)
    zoom(nu[Math.min(start,focusIndex)],nu[Math.max(start,focusIndex)]);
  else draw();
};
canvas.onpointercancel=()=>{dragStart=focusIndex=null;draw()};
canvas.onpointerleave=()=>{if(dragStart==null){focusIndex=null;draw()}};
canvas.ondblclick=reset;
canvas.onkeydown=e=>{
  if(e.key==="Escape")reset();
  if(["ArrowLeft","ArrowRight"].includes(e.key)){
    e.preventDefault();
    focusIndex=clamp((focusIndex??Math.floor((a+b)/2))+(e.key==="ArrowLeft"?-1:1),a,b);
    draw();
  }
};
function railIndex(e){
  const rect=rail.getBoundingClientRect();
  return clamp(Math.round((nu.length-1)*(e.clientX-rect.left)/rect.width),0,nu.length-1);
}
rail.onpointerdown=e=>{
  if(e.button!==0)return;
  rail.setPointerCapture(e.pointerId);railStart=railIndex(e);
};
rail.onpointermove=e=>{
  if(railStart!=null)drawRail(Math.min(railStart,railIndex(e)),Math.max(railStart,railIndex(e)));
};
rail.onpointerup=e=>{
  if(railStart==null)return;
  const j=railIndex(e),size=b-a;
  if(Math.abs(railStart-j)<16){
    const left=clamp(j-Math.floor(size/2),0,nu.length-1-size);
    zoom(nu[left],nu[left+size]);
  }else zoom(nu[Math.min(railStart,j)],nu[Math.max(railStart,j)]);
};
rail.onpointercancel=()=>{railStart=null;drawRail()};
document.querySelectorAll("[data-line]").forEach(btn=>btn.onclick=()=>{
  const k=btn.dataset.line;
  if(visible[k]&&Object.values(visible).filter(Boolean).length===1)return;
  visible[k]=!visible[k];btn.setAttribute("aria-pressed",visible[k]);draw();
});
$("kind").onchange=()=>{choices();evaluate()};
$("ref").onchange=()=>{ref=$("ref").value;evaluate()};
$("reset").onclick=reset;
$("download").onclick=()=>{
  const label=refs[ref][0];
  const rows=[["波数(cm-1)","实测(%)",label+"(%)","V2联合多光束(%)",label+"残差(百分点)",
               "V2联合多光束残差(百分点)","留出折(1-6)","纳入评价"].join(",")];
  for(let i=a;i<=b;i++){
    const residual=k=>lines[k][i]==null?"":(lines.obs[i]-lines[k][i]).toFixed(7);
    rows.push([nu[i],lines.obs[i],lines.ref[i],lines.multi[i],residual("ref"),residual("multi"),
               folds&&folds[i]!=null?folds[i]+1:"",Number(lines.ref[i]!=null&&lines.multi[i]!=null)].join(","));
  }
  const tag=document.createElement("a");
  tag.href=URL.createObjectURL(new Blob(["\ufeff"+rows.join("\r\n")],{type:"text/csv;charset=utf-8"}));
  tag.download=[material(),angle(),ref,folds?"cv"+kind():"fit",Math.round(nu[a])+"-"+Math.round(nu[b])].join("_")+".csv";
  tag.click();setTimeout(()=>URL.revokeObjectURL(tag.href),1500);
};
["碳化硅","碳化硅","硅","硅"].forEach((name,i)=>{
  const el=button("files","",()=>choose(i));
  el.innerHTML="<span>附件 "+(i+1)+"</span>"+name+"<small>"+(i%2?15:10)+"°</small>";
});
choose(2,1);
new ResizeObserver(()=>{draw();drawRail()}).observe(canvas);

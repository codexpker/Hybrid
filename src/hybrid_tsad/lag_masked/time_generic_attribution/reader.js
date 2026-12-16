(() => {
"use strict";
const data=JSON.parse(document.getElementById("data").textContent);
const $=(tag,parent,attrs={},text)=>{
  const elem=document.createElement(tag);
  for (const [k,v] of Object.entries(attrs)) elem.setAttribute(k,v);
  if(text!==undefined) elem.textContent=text;
  parent.append(elem);
  return elem;
};
const fmt=(v,n=5)=>(v<0?"−":v>0?"+":"")+Math.abs(v).toFixed(n);
function frame(key,title,options,legend,note,rows) {
  const box=document.getElementById("plot-"+key);
  const label="title-"+key;
  $("figcaption",box,{id:label},title);
  const controls=$("div",box,{"class":"controls"});
  const selectors=options.map(([name,values,labels])=>{
    const select=$("select",controls,{"aria-label":name});
    values.forEach((v,i)=>$("option",select,{value:v},labels[i]));
    return select;
  });
  $("span",controls,{"class":"notation"},legend);
  const plot=$("div",box,{"class":"chart",role:"group","aria-labelledby":label});
  const focus=$("div",box,{"class":"detail","aria-live":"polite"});
  $("div",box,{"class":"chart-note"},note);
  function draw(){
    plot.replaceChildren();
    plot.scrollTop=0;
    const items=rows(...selectors.map(s=>s.value));
    const max=Math.max(1e-6,...items.flatMap(v=>[Math.abs(v.x),...v.spread.map(Math.abs)]));
    const step=Math.pow(10, Math.floor(Math.log10(max))-1);
    const lim=Math.ceil(1.06*max/step)*step;
    const loc=t=>(.5+t/(2*lim))*100;
    const ax=$("div",plot,{"class":"ax","aria-hidden":"true"});
    $("span",ax,{},key==="devices"?"SMD · 28 台":key==="timing"?"方向及位置":"同轴配对");
    const tick=$("div",ax,{"class":"ticks"});
    for(const a of [-lim,0,lim])$("span",tick,{},a===0?"0":fmt(a,Math.max(2,-Math.floor(Math.log10(lim))+1)));
    $("span",ax,{style:"text-align:right"},key==="timing"?"Δ AUC":"三次均值");
    let current;
    for(const item of items){
      const r=$("div",plot,{"class":"row",tabindex:"0",role:"img","aria-label":item.msg});
      $("span",r,{},item.name);
      const color=item.x<0?"dec":"inc";
      const track=$("span",r,{"class":"track "+color});
      const bar=(a,b,cls)=>$("i",track,{"class":cls,style:"left:"+loc(Math.min(a,b))+"%;width:"+Math.abs(loc(a)-loc(b))+"%"});
      bar(0,item.x,"segment");
      if (item.ci) bar(...item.spread,"interval");
      else item.spread.forEach((t,i)=>$("i",track,{"class":"dot",style:"left:"+loc(t)+"%;top:"+(20+30*i)+"%"}));
      $("i",track,{"class":"mean",style:"left:"+loc(item.x)+"%"});
      $("span",r,{"class":"value "+color},fmt(item.x));
      const active=()=>{
        if(current===r) return;
        if(current)current.classList.remove("selected");
        current=r;
        r.classList.add("selected");
        focus.textContent=item.msg;
      };
      for(const e of ["mouseenter","focus","click"]) r.addEventListener(e,active);
      if(!current)active();
    }
  }
  for(const s of selectors) s.addEventListener("change",draw);
  draw();
}
const legend="◆ 三次均值　○ 自上而下依次为三次训练";
const objective=["比较方向",data.contrasts,data.comparisons];
const row=(name,v,desc)=>({
  name,x:v.reduce((a,b)=>a+b,0)/v.length,spread:v,
  msg:name+"　"+desc+"　"+v.map((t,i)=>data.seeds[i]+"  "+fmt(t)).join("  /  ")
});
frame("real","各域的匹配增量", [objective,["评价指标",data.metrics,data.labels]],legend,
 "横轴为原指标之差。G 指 Generic，B 指 Base。FPR 上升意味着更多正常点触发告警。I 等于 FrFT 内的目标效应减去 Time 内的目标效应。",
 (contrast,metric)=>data.keys.map(([domain,panel],i)=>{
   const values=data.seeds.map(s=>data.deltas.find(x=>x.domain===domain&&x.panel===panel&&x.comparison===contrast&&Number(x.seed)===s)[metric]);
   return row(data.panels[i],values,data.comparisons[data.contrasts.indexOf(contrast)]+" · "+data.labels[data.metrics.indexOf(metric)]);
 }));
frame("devices","SMD 的逐设备 AP 变化", [["时间范围",["public","query"],["公共","QUERY"]],objective],legend,
 "按三次平均差从大到小排列。上下滚动查看全部设备，悬停、点击或用 Tab 查看每次配对差。训练重复共用相同事件。",
 (panel,c)=>data.devices.filter(d=>d.panel===panel&&d.comparison===c).sort((a,b)=>b.AP-a.AP)
  .map(z=>row(z.file,data.seeds.map(s=>z["AP_"+s]),data.comparisons[data.contrasts.indexOf(c)])));
frame("timing","配平时滞的局部与系统代价", [["表示",["Generic-Time","Generic-FrFT"],["Time","FrFT"]],["读出",["official","A2"],["正式评分","A2 诊断"]]],
 "◆ Generic − Base　细线为背景配对 95% 区间",
 "仅一个合成训练种子。每批背景的两种方向和四个波形格共同重抽，不能用背景区间推断跨训练重复性。",
 (c,read)=>["both","EL-EE","LE-LL"].flatMap(d=>["local","system"].map(l=>{
    const z=data.timing.find(r=>r.comparison===c&&r.read===read&&r.direction===d&&r.level===l);
    const name=(d==="both"?"合并":d.replace("-","−"))+" · "+(l==="system"?"系统":"局部");
    return {name,x:z.auc,spread:[z.auc_lo,z.auc_hi],ci:true,
       msg:name+"　AUC 差 "+fmt(z.auc,6)+"　95% 区间 ["+fmt(z.auc_lo,6)+", "+fmt(z.auc_hi,6)+"]"};
  })));
})();
(() => {
  "use strict";
  const $ = q => document.querySelector(q);
  const data = JSON.parse($('#dataset').textContent);
  const colours = {Time:'#254964',Uniform:'#c06b26',Excess:'#078378','E-S':'#82738c'};
  const label = {Time:'Time-G',Uniform:'Uniform',Excess:'Excess','E-S':'E-S 旧读出'};
  const cn = {AP:'AP',ROC_AUC:'ROC-AUC',VUS_PR:'VUS-PR',VUS_ROC:'VUS-ROC',tpr5:'TPR@5%',fpr:'源阈 FPR',tpr:'源阈 TPR'};
  const axes = [['PSM','public'],['SWAT','public'],['SMD','public'],['SKAB','public'],['PSM','query'],['SMD','query']];
  const title = (d,p) => d.replace('SWAT','SWaT')+' '+(p==='query'?'QUERY':'公共');
  const series = {all:'三次均值',2025:'2025',2026:'2026',2027:'2027'};
  const percent = n => (n*100).toFixed(2)+'%';
  const sign = n => (n<0?'−':n>0?'+':'')+Math.abs(n).toFixed(4);
  const mean = a => {
    if(a.length===0 || a.some(x=>!Number.isFinite(x))) throw Error('missing result');
    return a.reduce((x,y)=>x+y,0)/a.length;
  };
  function tag(name,css,parent,text) {
    const el = document.createElement(name);
    if(css) el.className=css;
    if(text!=null) el.textContent=text;
    parent.append(el);
    return el;
  }
  function picker(el,name,vals,value){
    const lab = tag('label','',el.querySelector('.controls'),name);
    const sel = tag('select','',lab);
    sel.setAttribute('aria-label',name);
    for(const [k,s] of Object.entries(vals))sel.add(new Option(s,k));
    sel.value=value;
    return sel;
  }
  function setup(id,options,draw) {
    const el=$('#'+id),plot=el.querySelector('.plot');
    const controls=options.map(o=>picker(el,...o));
    const selection=tag('div','print-label',el.querySelector('.controls').parentNode);
    el.querySelector('.controls').after(selection);
    function update(){
      selection.textContent=controls.map(c=>c.getAttribute('aria-label')+' '+c.selectedOptions[0].text).join(' · ');
      plot.replaceChildren();
      draw(plot,...controls.map(x=>x.value));
    }
    controls.forEach(x=>x.addEventListener('change',update));
    update();
  }
  function legend(dst,keys,colours,names) {
    const node=tag('div','legend',dst);
    for(const k of keys) {
      const s=tag('span','',node);
      tag('i','',s).style.background=colours[k];
      s.append(names[k]);
    }
  }
  function grouped(p,keys,rows,chance=false) {
    legend(p,keys,colours,label);
    for(const [name,values] of rows) {
      const group=tag('div','sgroup',p);
      tag('span','',group,name);
      const body=tag('div','',group);
      for(const k of keys){
        const l=tag('div','line',body);
        l.setAttribute('aria-label',label[k]+' '+values[k].toFixed(4));
        l.title=label[k]+' · '+values[k].toFixed(5);
        const track=tag('div','track',l);
        const bar=tag('i','',track);
        bar.style.width=(100*values[k])+'%';
        bar.style.background=colours[k];
        if(chance)tag('i','dash',track).style.left='50%';
        tag('span','',l,values[k].toFixed(4));
      }
    }
  }
  function bar(dst,key,value,lower,upper,sub='') {
    const out=tag('div','signedbar '+sub,dst);
    tag('span','',out,key);
    const pos=x=>100*(x-lower)/(upper-lower);
    const bg=tag('div','track',out);
    const b=tag('i','',bg);
    b.style.left=pos(Math.min(value,0))+'%';
    b.style.width=Math.abs(pos(value)-pos(0))+'%';
    b.style.background=value<0?'#bc5239':'#138775';
    tag('i','rule',bg).style.left=pos(0)+'%';
    tag('span',value<0?'negative':'positive',out,sign(value));
    return out;
  }
  setup('overview',[],p=>{
    const block=tag('div','barlist',p);
    tag('div','markhead',block,'独立合成背景  /  系统 ROC-AUC 差');
    for(const x of data.control_ci)bar(block,x.task==='timing'?'配平错位':'微弱变化',x.auc,-.36,.15,'ind');
    tag('div','markhead',block,'真实数据  /  完整 AP 差');
    for(const [d,r] of axes){
      const x=data.overview.find(x=>x.domain===d&&x.panel===r);
      bar(block,title(d,r),x.mean,-.36,.15,'ind');
    }
    tag('p','',p,'Excess 减 Time-G。竖线为零，向右表示提高。上下两组采用不同指标，效应大小应在组内解释。');
  });
  setup('real',[
    ['指标',cn,'AP'],['重复',series,'all'],['对照',{'three':'三个主判据',four:'含历史 E-S'},'three']
  ],(p,metric,seed,old)=>{
    const keys=old==='three'?data.methods:[...data.methods,'E-S'];
    const rows=axes.map(([d,r])=>{
      const a=data.real.filter(v=>v.domain===d&&v.panel===r&&(seed==='all'||String(v.seed)===seed));
      return [title(d,r),Object.fromEntries(keys.map(k=>[k,mean(a.filter(v=>v.method===k).map(v=>v[metric]))]))];
    });
    grouped(p,keys,rows);
    tag('p','',p,cn[metric]+' · '+series[seed]+'。'+(metric==='fpr'?'误报率越低越好。':'条长对应 0 至 1。')+'各评价轴独立展示，公共与 QUERY 不合并。');
  });
  setup('devices',[
    ['评价轴',{public:'公共',query:'QUERY'},'query'],
    ['相对',{'Excess-Time':'Excess − T','Excess-Uniform':'Excess − Uniform','Uniform-Time':'Uniform − T'},'Excess-Time'],
    ['重复',series,'all'],['排序',{effect:'按差值',id:'按设备号'},'effect']
  ],(p,axis,cmp,seed,order)=>{
    const a=data.devices.filter(x=>x.panel===axis&&x.comparison===cmp&&(seed==='all'||String(x.seed)===seed));
    const rows=Array.from(new Set(a.map(x=>x.file))).map(k=>[k,mean(a.filter(x=>x.file===k).map(x=>x.AP))]);
    const wins=rows.filter(r=>r[1]>0).length;
    const loss=rows.filter(r=>r[1]<0).length;
    rows.sort((a,b)=>order==='effect'?a[1]-b[1]:a[0].localeCompare(b[0],'en',{numeric:true}));
    const lo=Math.min(-.18,Math.min(...rows.map(x=>x[1]))*1.05);
    const hi=Math.max(.08,Math.max(...rows.map(x=>x[1]))*1.05);
    tag('div','markhead',p,'28 台设备 · 平均 '+sign(mean(rows.map(r=>r[1])))+'　提高 '+wins+'　下降 '+loss+'　持平 '+(28-wins-loss));
    const l=tag('div','barlist',p);
    for (const row of rows){
      const b=bar(l,row[0],row[1],lo,hi);
      b.title=a.filter(x=>x.file===row[0]).map(x=>x.seed+'  '+sign(x.AP)).join('    ');
    }
    tag('p','',p,'每台设备先在同一种子内配对。横轴以竖线为零，左右共用当前视图的线性刻度。各设备以相同权重进入平均。');
  });
  const dims={
    timing:['timing','paired'],el:['timing','EL-EE'],le:['timing','LE-LL'],
    weak:['weak','paired'],positive:['weak','+'],negative:['weak','-']
  };
  setup('mechanism',[
    ['任务',{timing:'四格合并',el:'EL 对 EE',le:'LE 对 LL',weak:'弱变化合并',positive:'正向弱变化',negative:'负向弱变化'},'timing'],
    ['背景',{confirm:'确认',existing:'历史'},'confirm'],
    ['层级',{system:'未知位置系统',local:'已知接收端'},'system'],
    ['指标',{auc:'ROC-AUC',ap:'平衡 AP',fpr:'校准 FPR',tpr:'校准 TPR',tpr5:'TPR@5%'},'auc']
  ],(p,x,cohort,level,m)=>{
    const [task,direction]=dims[x];
    const metric=['auc','ap','fpr','tpr','tpr5'].indexOf(m);
    const groups={'all':'全部条件','noise-0.04':'噪声 0.04','noise-0.4':'噪声 0.4','lag-4':'滞后 4','lag-8':'滞后 8','lag-16':'滞后 16','visibility-0-2':'可见 0–2 次','visibility-3-5':'可见 3–5 次'};
    const rows=Object.entries(groups).map(([k,caption])=>[caption,Object.fromEntries(data.methods.map(n=>[n,data.controls[[cohort,task,direction,level,k,n].join('|')][metric]]))]);
    grouped(p,data.methods,rows,metric<2);
    tag('p','',p,(metric<2?'虚线表示 0.5。':'')+(m==='fpr'?'越低越好。':'')+'同一批背景的分层结果，不能相加为独立样本数。可见次数只用于解释。');
  });
  const groupLabels={'EE':'EE 协调','LL':'LL 协调','EL':'EL 错位','LE':'LE 错位','normal':'正常','+':'正向','-':'负向',clean:'正常',positive:'异常',large:'大变幅正常'};
  const pools={'confirm|timing':'配平确认','existing|timing':'配平旧批','confirm|weak':'弱变化确认','existing|weak':'弱变化旧批','TEP|fit':'TEP 正常 FIT','HAI|fit':'HAI 正常 FIT','HAI|holdout':'HAI 校准'};
  for(const [d,p] of axes)pools[d+'|'+p]=title(d,p);
  setup('signs',[
    ['数据',pools,'SMD|query'],
    ['分量',{end:'末点绝对残差',abs:'平均绝对残差',sum:'残差和的幅值',diff:'相邻差分'},'end']
  ],(p,scope,coord)=>{
    const keys=['neg','zero','pos'], colors={neg:'#25716e',zero:'#c7d3d9',pos:'#bc5926'};
    legend(p,keys,colors,{neg:'负值 · 帮助解释',zero:'零值 · 含无支持',pos:'正值 · 计入候选'});
    for(const [g,n] of Object.entries(groupLabels)){
      const item=data.signs[[scope,g,coord].join('|')];
      if(!item)continue;
      const row=tag('div','signrow',p);
      tag('span','',row,n);
      const body=tag('div','',row);
      const bg=tag('div','stack',body);
      const pct=tag('div','perc',body);
      keys.forEach((k,i)=>{
        const tile=tag('i','',bg);
        tile.style.width=(100*item[i])+'%';tile.style.background=colors[k];
        tag('span','',pct,['负 ','零 ','正 '][i]+percent(item[i]));
      });
    }
    tag('p','',p,'视图内 δ 的分布。合成数据看已知接收端，真实数据保留所有通道。真实面板的大变幅组是完整正常窗的子集。');
  });
  for(const a of document.querySelectorAll('a[href^="#"]')){
    a.addEventListener('click',()=>{
      const dest=document.getElementById(a.hash.slice(1));
      if(dest&&dest.matches('details'))dest.open=true;
    });
  }
  function follow(){
    const e=document.getElementById(location.hash.slice(1));if(e&&e.matches('details'))e.open=true;
  }
  window.addEventListener('hashchange',follow);
  follow();
  const navlinks=Array.from(document.querySelectorAll('nav a'));
  const update=()=>{
    let id='#top';
    for (const a of navlinks)if($(a.hash).getBoundingClientRect().top<120)id=a.hash;
    for(const a of navlinks)a.classList.toggle('active',a.hash===id);
  };
  window.addEventListener('scroll',update,{passive:true});
  update();
  $('#print').onclick=()=>window.print();
})();

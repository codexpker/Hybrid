(() => {
  "use strict";
  const el = id => document.getElementById(id);
  const text = (v, signed=false) => v === null ? "缺" : (signed && v > 0 ? "+" : "") + v.toFixed(signed ? 4 : 3);
  function refresh(){
    const domain = el("domain").value;
    const quantity = el("quantity").value;
    const width = Number(el("width").value);
    const use = row => row.panel === el("panel").value && row.width === width;
    const rows = payload.stats.filter(row => use(row) && row.domain === domain && row.quantity === quantity);
    const info = rows[0];
    el("units").textContent = domain === "PSM" ? "PSM · 事件等权，未匹配部分仍保留在完整评价中" :
      "SMD · " + info.n_units + " / 28 台有共同支持" + (info.fixed_sparse ? "，其中 " + info.fixed_sparse + " 台因簇数过少在宏平均区间内固定点估计" : "");
    el("forest").innerHTML = payload.order.map(name => {
      const r = rows.find(row => row.score === name);
      return '<div class="range"><b>' + payload.names[name] + '</b>' +
        '<div class="track" aria-hidden="true"><i style="left:' + 100*r.lo + '%;width:' + 100*(r.hi-r.lo) +
        '%"></i><strong style="left:' + (r.value*100) + '%"></strong></div>' +
        '<span><em>' + text(r.value) + '</em>　[' + text(r.lo) + ', ' + text(r.hi) + ']</span></div>';
    }).join("");
    el("machines").hidden = domain !== "SMD";
    el("machinebody").innerHTML = payload.units.filter(use)
      .sort((a,b) => a.task.localeCompare(b.task,"en",{numeric:true}))
      .map(r => "<tr><td>" + r.task + "</td><td>" + r.supported + " / " + r.events + "</td><td>" +
       r.pairs + "</td><td>" + text(r.end_win) + "</td><td>" + text(r.diff_win) + "</td>" +
       [r.delta_win,r.delta_AP].map(v => '<td class="' + (v > 0 ? "up" : v < 0 ? "down" : "") +
       '">' + text(v,true) + "</td>").join("") + "</tr>").join("");
  }
  document.querySelectorAll("select").forEach(node => node.addEventListener("change",refresh));
  refresh();
})();
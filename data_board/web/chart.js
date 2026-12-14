// Capa fina sobre ECharts. Python manda un payload JSON y aquí solo:
//  1) convertimos los números de "anim" en funciones animationDelay(idx),
//  2) pintamos (o avisamos del error),
//  3) gestionamos el resize y repetir la animación.
//
// makeRenderer(el, opts) crea UN gráfico dentro de ``el``; la página de un solo
// gráfico (index.html) y el tablero (dashboard.html) usan la misma función.
//   opts.embedded -> sin título interno (la tarjeta lo muestra) y leyenda compacta
//   opts.onError(err, theme) / opts.onOk()
(function () {
  // Formato de números en español: 507991.46 -> "507.991,46"; ejes compactos "500 mil".
  const nf = new Intl.NumberFormat("es-ES", { maximumFractionDigits: 2 });
  const nfCompact = new Intl.NumberFormat("es-ES", { notation: "compact", maximumSignificantDigits: 3 });
  const MONO = 'ui-monospace, "SF Mono", Menlo, monospace';   // cifras de los ejes: monoespaciada, como en la interfaz
  const fmt = (v) => (typeof v === "number" ? nf.format(v) : v);

  function applyFormatting(option) {
    const axes = [].concat(option.xAxis || [], option.yAxis || []);
    axes.forEach((a) => {
      if (a.type === "value") a.axisLabel = Object.assign({}, a.axisLabel, { formatter: (v) => nfCompact.format(v), fontFamily: MONO, fontSize: 11 });
    });
    option.tooltip = Object.assign({}, option.tooltip, { valueFormatter: fmt });
    if (option.series[0] && option.series[0].type === "pie") {
      option.tooltip.formatter = (p) => `${p.marker}${p.name}: <b>${fmt(p.value)}</b> (${p.percent}%)`;
    }
    option.series.forEach((s) => {
      if (s.label && s.label.show && s.type !== "pie" && s.label.formatter == null) {
        s.label.formatter = (p) => fmt(Array.isArray(p.value) ? p.value[1] : p.value);
      }
    });
  }

  function applyAnimation(option, anim) {
    if (!anim.enabled) { option.animation = false; return; }
    const { seriesOffset, duration, type, pieEffect } = anim;
    // The whole cascade lasts at most MAX_CASCADA ms, however many elements there are: the analysis charts send a
    // fixed stagger (12 ms), and a scatter of 1,800 points took ~20 s to appear.
    const MAX_CASCADA = 1400;

    option.series.forEach((s, si) => {
      const base = si * seriesOffset;
      const n = Array.isArray(s.data) ? s.data.length : 0;
      const stagger = n > 1 ? Math.min(anim.stagger, MAX_CASCADA / n) : anim.stagger;

      if ((type === "bar" || type === "histogram") && anim.stacked) {
        // Apiladas: la columna entera crece como UNA sola barra. Cada tramo
        // ocupa su parte del tiempo (duration / nTramos), uno tras otro de
        // abajo arriba, con easing lineal para que no se note el "salto" entre tramos.
        const n = option.series.length;
        s.animationDuration = duration / n;
        s.animationEasing = "linear";
        s.animationDelay = (idx) => idx * stagger + si * (duration / n);
      } else if (type === "bar" || type === "histogram") {
        // Barras: crecen desde el eje, una tras otra de izquierda a derecha.
        s.animationDelay = (idx) => base + idx * stagger;
      } else if (type === "line" || type === "area") {
        // La línea se dibuja de izquierda a derecha (clip de ECharts) en "duration".
        // Los puntos aparecen cuando la línea pasa por ellos.
        s.animationDuration = duration * 1.4;
        s.animationDelay = (idx) => base + (n > 1 ? (idx / (n - 1)) * duration * 1.2 : 0);
      } else if (type === "scatter") {
        // Puntos: brotan con rebote en orden de x (barrido izquierda -> derecha).
        const xs = s.data.map((d) => (Array.isArray(d) ? d[0] : d.value[0]));
        const rank = new Array(n);
        xs.map((x, i) => [x, i]).sort((a, b) => (a[0] > b[0] ? 1 : a[0] < b[0] ? -1 : 0))
          .forEach(([, i], r) => (rank[i] = r));
        s.animationDelay = (idx) => base + rank[idx] * stagger;
      } else if (type === "pie") {
        // sweep: ECharts barre el círculo entero (animationType "expansion").
        // pop: cada porción escala desde el centro, en cascada.
        if (pieEffect === "pop") s.animationDelay = (idx) => idx * stagger;
      }
    });
  }

  // En el tablero, el título lo pone la cabecera de la tarjeta: ganamos altura útil.
  // La leyenda de las series la pinta la cabecera de la tarjeta (opts.onLegend), alineada con el título; ECharts
  // la mantiene oculta para poder seguir activando/desactivando series. Las tartas conservan la suya (una por porción).
  function applyEmbedded(option, onLegend) {
    option.title = { show: false };
    const pie = option.series[0] && option.series[0].type === "pie";
    const items = [];
    if (option.legend && !pie && onLegend) {
      const pal = option.color || [];
      option.series.forEach((s, i) => {
        if (s.name == null || s.name === "") return;
        const c = (s.itemStyle && s.itemStyle.color) || (s.lineStyle && s.lineStyle.color) || s.color || pal[i % (pal.length || 1)];
        items.push({ name: String(s.name), color: typeof c === "string" ? c : pal[i % (pal.length || 1)] });
      });
      option.legend = Object.assign({}, option.legend, { show: false });
    } else if (option.legend) option.legend = Object.assign({}, option.legend, { top: 6, right: 12 });
    const top = option.legend && option.legend.show !== false ? 40 : 30;   // 30: sitio para el nombre del eje vertical
    // Barras horizontales: el nombre del eje de valores va debajo de sus etiquetas, a la derecha (builder.py); con 12 px se cortaba.
    const xa = option.xAxis && !Array.isArray(option.xAxis) ? option.xAxis : null;
    const bottom = xa && xa.name && xa.nameLocation === "end" && xa.type === "value" ? 30 : 12;
    if (option.grid && !Array.isArray(option.grid)) option.grid = Object.assign({}, option.grid, { top, left: 16, right: 20, bottom });
    if (onLegend) onLegend(items);
  }


  // ---- series "custom" de los análisis: Python manda el NOMBRE del dibujo y aquí se pone la función.
  //   intervalo   [categoría, lo, hi] -> barra de error vertical con remates
  //   intervalo_h [categoría, lo, hi] -> horizontal
  //   bin         [x0, x1, cuenta]    -> barra de histograma sobre un eje de valores
  //   flotante    [x0, x1, lo, hi]    -> rectángulo flotante (rootograma)
  const RENDER = {
    intervalo(params, api) {
      const a = api.coord([api.value(0), api.value(1)]), b = api.coord([api.value(0), api.value(2)]);
      const c = api.visual("color"), w = 6;
      const st = { stroke: c, lineWidth: 2 };
      return { type: "group", children: [
        { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: st },
        { type: "line", shape: { x1: a[0] - w, y1: a[1], x2: a[0] + w, y2: a[1] }, style: st },
        { type: "line", shape: { x1: b[0] - w, y1: b[1], x2: b[0] + w, y2: b[1] }, style: st }] };
    },
    intervalo_h(params, api) {
      const a = api.coord([api.value(1), api.value(0)]), b = api.coord([api.value(2), api.value(0)]);
      const c = api.visual("color"), w = 6;
      const st = { stroke: c, lineWidth: 2 };
      return { type: "group", children: [
        { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: st },
        { type: "line", shape: { x1: a[0], y1: a[1] - w, x2: a[0], y2: a[1] + w }, style: st },
        { type: "line", shape: { x1: b[0], y1: b[1] - w, x2: b[0], y2: b[1] + w }, style: st }] };
    },
    // banda [x, lo, hi] (una fila por punto): se dibuja entera como un polígono en el primer elemento
    banda(params, api) {
      if (params.dataIndexInside !== 0) return null;
      const n = params.dataInsideLength, top = [], bot = [];
      for (let i = 0; i < n; i++) {
        const x = api.value(0, i), lo = api.value(1, i), hi = api.value(2, i);
        if (!isFinite(lo) || !isFinite(hi)) continue;
        top.push(api.coord([x, hi])); bot.push(api.coord([x, lo]));
      }
      if (top.length < 2) return null;
      return { type: "polygon", shape: { points: top.concat(bot.reverse()) }, style: api.style(), silent: true };
    },
    // flotante [x0, x1, lo, hi] -> rectángulo de lo a hi (barras colgantes del rootograma)
    flotante(params, api) {
      const p0 = api.coord([api.value(0), api.value(2)]), p1 = api.coord([api.value(1), api.value(3)]);
      const x = Math.min(p0[0], p1[0]) + 0.5, w = Math.max(Math.abs(p1[0] - p0[0]) - 1, 0.5);
      const y = Math.min(p0[1], p1[1]), h = Math.abs(p0[1] - p1[1]);
      const shape = echarts.graphic.clipRectByRect({ x, y, width: w, height: h }, params.coordSys);
      return shape && { type: "rect", shape, style: api.style() };
    },
    bin(params, api) {
      const p0 = api.coord([api.value(0), 0]), p1 = api.coord([api.value(1), api.value(2)]);
      const x = Math.min(p0[0], p1[0]) + 0.5, w = Math.max(Math.abs(p1[0] - p0[0]) - 1, 0.5);
      const shape = echarts.graphic.clipRectByRect({ x, y: p1[1], width: w, height: p0[1] - p1[1] }, params.coordSys);
      return shape && { type: "rect", shape, style: api.style() };
    },
  };
  function applyRenderers(option) {
    (option.series || []).forEach((s) => { if (s.type === "custom" && typeof s.renderItem === "string") s.renderItem = RENDER[s.renderItem]; });
  }

  // ---- gráficos que son tablas (atípicos, AIC, contingencia): HTML en lugar de canvas
  function drawTable(host, t, theme) {
    const box = document.createElement("div");
    box.className = "stats-tabla";
    const tbl = document.createElement("table");
    const thead = tbl.createTHead().insertRow();
    t.columnas.forEach((c, j) => { const th = document.createElement("th"); th.textContent = c; th.style.textAlign = t.alinear[j] || "right"; thead.appendChild(th); });
    const tb = tbl.createTBody();
    t.filas.forEach((f, i) => {
      const tr = tb.insertRow();
      if ((t.destacar || []).includes(i)) tr.className = "dest";
      f.forEach((v, j) => { const td = tr.insertCell(); td.textContent = v; td.style.textAlign = t.alinear[j] || "right"; });
    });
    box.appendChild(tbl);
    if (t.nota) { const n = document.createElement("p"); n.className = "nota"; n.textContent = t.nota; box.appendChild(n); }
    if (!t.filas.length && !t.nota) box.textContent = "Sin filas.";
    host.appendChild(box);
    return box;
  }

  // ---- tarjeta de cifras: un punto con el color del semáforo, SIEMPRE arriba a la derecha del gráfico; al pasar el
  //   ratón se despliega la tarjeta completa, que puede salirse del gráfico (se pinta en <body>). Un clic la fija
  //   («full», dentro del gráfico) y su × la vuelve a punto. Decisiones de jorge del 2026-12-11.
  //   (collectMarks/score solo quedan para debugCard.)
  const MAX_FRAC = 0.02, INSET = 6;
  const SYM = { verde: "✓", amarillo: "~", rojo: "✕", no_requerido: "–", neutro: "" };

  function el_(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }

  function buildCard(t) {
    const root = el_("div", "tarjeta");
    root.dataset.punto = t.punto || "neutro";
    const pill = el_("button", "tj-pill");
    pill.type = "button";
    pill.title = "Cifras clave (clic para dejarlas fijas)";
    pill.append(el_("i", "tj-dot"), el_("span", "tj-sym", SYM[t.punto] || "Σ"));
    const panel = el_("div", "tj-panel");
    const head = el_("div", "tj-h");
    head.append(el_("span", "tj-t", t.titulo));
    const unpin = el_("button", "tj-unpin", "×");
    unpin.type = "button"; unpin.title = "Dejar de fijar";
    head.append(unpin);
    panel.append(head);
    if (t.hipotesis) {   // H0 y H1 una debajo de la otra
      const hip = el_("div", "tj-hip");
      String(t.hipotesis).split(/\s+·\s+(?=H1\b)/).forEach((h) => hip.append(el_("div", null, h)));
      panel.append(hip);
    }
    const full = el_("div", "tj-lines full");
    (t.lineas || []).forEach((l) => full.append(el_("div", "tj-l", l)));
    const comp = el_("div", "tj-lines compact");
    (t.compacta || []).forEach((l) => comp.append(el_("div", "tj-l", l)));
    panel.append(comp, full);
    if ((t.semaforo || []).length) {
      const sem = el_("div", "tj-sem");
      t.semaforo.forEach((s) => {
        const it = el_("span", "tj-s " + s.estado);
        it.title = s.detalle || "";
        it.append(el_("i", "tj-dot"), document.createTextNode((SYM[s.estado] || "") + " " + s.nombre));
        sem.append(it);
      });
      panel.append(sem);
    }
    if (t.aviso) panel.append(el_("div", "tj-aviso", t.aviso));
    root.append(pill, panel);
    return { root, pill, unpin };
  }

  const hit = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
  function segHit(r, x1, y1, x2, y2) {   // Liang-Barsky: ¿corta el segmento al rectángulo?
    let t0 = 0, t1 = 1; const dx = x2 - x1, dy = y2 - y1;
    const p = [-dx, dx, -dy, dy], q = [x1 - r.x, r.x + r.w - x1, y1 - r.y, r.y + r.h - y1];
    for (let i = 0; i < 4; i++) {
      if (p[i] === 0) { if (q[i] < 0) return false; continue; }
      const t = q[i] / p[i];
      if (p[i] < 0) { if (t > t1) return false; if (t > t0) t0 = t; } else { if (t < t0) return false; if (t < t1) t1 = t; }
    }
    return true;
  }

  // Marcas del gráfico en píxeles: {soft: [...], hard: [...]} con rectángulos {x,y,w,h} o segmentos {seg:[x1,y1,x2,y2]}.
  function collectMarks(chart, area) {
    const soft = [], hard = [];
    const model = chart.getModel();
    if (!model) return { soft, hard };
    model.eachSeries((s, si) => {
      const data = s.getData(), n = data.count(), type = s.subType, opt = s.option || {};
      const dest = !!opt.destacado, out = dest ? hard : soft;
      const step = Math.max(1, Math.floor(n / 1500));
      let prev = null;
      if (type === "line") {   // las líneas guardan sus puntos a nivel de serie (x0, y0, x1, y1...)
        const pts = data.getLayout("points");
        const fade = opt.lineStyle && opt.lineStyle.opacity === 0;
        if (pts && pts.length) {
          for (let i = 0; i + 1 < pts.length; i += 2 * step) {
            const x = pts[i], y = pts[i + 1];
            if (!isFinite(x) || !isFinite(y)) { prev = null; continue; }
            out.push({ x: x - 3, y: y - 3, w: 6, h: 6 });
            if (prev && !fade) out.push({ seg: [prev[0], prev[1], x, y] });
            prev = [x, y];
          }
        }
      } else for (let i = 0; i < n; i += step) {
        let r = null;
        const lay = data.getItemLayout(i);
        if (Array.isArray(lay) && typeof lay[0] === "number") {
          r = { x: lay[0] - 3, y: lay[1] - 3, w: 6, h: 6 };
          if (type === "line" && prev && opt.lineStyle && opt.lineStyle.opacity !== 0) out.push({ seg: [prev[0], prev[1], lay[0], lay[1]] });
          prev = lay;
        } else if (lay && typeof lay.width === "number" && typeof lay.x === "number") {
          r = { x: Math.min(lay.x, lay.x + lay.width), y: Math.min(lay.y, lay.y + lay.height), w: Math.abs(lay.width), h: Math.abs(lay.height) };
        } else if (lay && Array.isArray(lay.ends)) {
          const xs = lay.ends.map((p) => p[0]), ys = lay.ends.map((p) => p[1]);
          r = { x: Math.min(...xs) - 2, y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs) + 4, h: Math.max(...ys) - Math.min(...ys) };
        } else if (lay && typeof lay.cx === "number") {
          r = { x: lay.cx - lay.r, y: lay.cy - lay.r, w: 2 * lay.r, h: 2 * lay.r };
        } else {
          const raw = (opt.data || [])[i];
          let v = raw && raw.value !== undefined ? raw.value : raw;
          if (!Array.isArray(v) && data.getValues) v = data.getValues(i);
          if (!Array.isArray(v)) continue;
          try {
            if (type === "custom" && opt.renderItem === RENDER.flotante) {
              const a = chart.convertToPixel({ seriesIndex: si }, [v[0], v[2]]), b = chart.convertToPixel({ seriesIndex: si }, [v[1], v[3]]);
              r = { x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), w: Math.abs(b[0] - a[0]), h: Math.abs(b[1] - a[1]) };
            } else if (type === "custom" && opt.renderItem === RENDER.bin) {
              const a = chart.convertToPixel({ seriesIndex: si }, [v[0], 0]), b = chart.convertToPixel({ seriesIndex: si }, [v[1], v[2]]);
              r = { x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), w: Math.abs(b[0] - a[0]), h: Math.abs(b[1] - a[1]) };
            } else if (type === "custom") {
              const hz = opt.renderItem === RENDER.intervalo_h;
              const a = chart.convertToPixel({ seriesIndex: si }, hz ? [v[1], v[0]] : [v[0], v[1]]);
              const b = chart.convertToPixel({ seriesIndex: si }, hz ? [v[2], v[0]] : [v[0], v[2]]);
              r = { x: Math.min(a[0], b[0]) - 6, y: Math.min(a[1], b[1]) - 6, w: Math.abs(b[0] - a[0]) + 12, h: Math.abs(b[1] - a[1]) + 12 };
            } else {
              const a = chart.convertToPixel({ seriesIndex: si }, v.slice(0, 2));
              const cw = type === "heatmap" ? area.w / Math.max(1, (opt.data || []).length ** 0.5) : 6;
              r = { x: a[0] - cw / 2, y: a[1] - cw / 2, w: cw, h: cw };
            }
          } catch (e) { continue; }
        }
        if (r && isFinite(r.x) && isFinite(r.y)) out.push(r);
      }
      // líneas de referencia y zonas (media, IC, H0...): nunca se tapan
      const xi = opt.xAxisIndex || 0, yi = opt.yAxisIndex || 0;
      const px = (k, v) => { try { return chart.convertToPixel(k === "xAxis" ? { xAxisIndex: xi } : { yAxisIndex: yi }, v); } catch (e) { return null; } };
      ((opt.markLine && opt.markLine.data) || []).forEach((m) => {
        if (m.xAxis != null) { const x = px("xAxis", m.xAxis); if (x != null) hard.push({ x: x - 2, y: area.y, w: 4, h: area.h }); }
        else if (m.yAxis != null) { const y = px("yAxis", m.yAxis); if (y != null) hard.push({ x: area.x, y: y - (m.label && m.label.show ? 18 : 2), w: area.w, h: m.label && m.label.show ? 20 : 4 }); }
      });
      ((opt.markArea && opt.markArea.data) || []).forEach((m) => {
        const [a, b] = m;
        if (a.xAxis != null) { const x1 = px("xAxis", a.xAxis), x2 = px("xAxis", b.xAxis); if (x1 != null && x2 != null) hard.push({ x: Math.min(x1, x2), y: area.y, w: Math.abs(x2 - x1), h: area.h }); }
        else if (a.yAxis != null) { const y1 = px("yAxis", a.yAxis), y2 = px("yAxis", b.yAxis); if (y1 != null && y2 != null) hard.push({ x: area.x, y: Math.min(y1, y2), w: area.w, h: Math.abs(y2 - y1) }); }
      });
    });
    return { soft, hard };
  }

  function makeCardManager(chart, el, opts) {
    const key = opts.key ? "tarjeta:" + opts.key : null;
    let t = null, ui = null, pinned = false, last = null, timer = 0;
    try { pinned = key ? localStorage.getItem(key) === "1" : false; } catch (e) { /* sin localStorage */ }
    const host = el.parentElement;
    if (host && getComputedStyle(host).position === "static") host.style.position = "relative";

    function set(tarjeta) {
      dropFloat();
      if (ui) { ui.root.remove(); ui = null; }
      t = tarjeta || null;
      last = null;
      if (!t || !host) return;
      ui = buildCard(t);
      ui.root.style.visibility = "hidden";
      host.appendChild(ui.root);
      ui.pill.addEventListener("click", (ev) => { ev.stopPropagation(); setPinned(true); });
      ui.unpin.addEventListener("click", (ev) => { ev.stopPropagation(); setPinned(false); });
      ["pointerdown", "dblclick", "click"].forEach((k) => ui.root.addEventListener(k, (ev) => ev.stopPropagation()));
      ui.pill.addEventListener("pointerenter", openFloat);
      ui.pill.addEventListener("focus", openFloat);
      ui.pill.addEventListener("pointerleave", () => closeFloat(140));
      ui.pill.addEventListener("blur", () => closeFloat(0));
    }
    // El panel desplegado se saca a <body> (position: fixed) para que no lo recorte el gráfico aunque sea pequeño.
    let float = null, closeTimer = 0;
    function openFloat() {
      clearTimeout(closeTimer);
      if (!ui || pinned || float) return;
      const panel = ui.root.querySelector(".tj-panel");
      float = el_("div", "tarjeta full tj-flota");
      float.dataset.punto = ui.root.dataset.punto;
      float.append(panel);
      float.addEventListener("pointerenter", () => clearTimeout(closeTimer));
      float.addEventListener("pointerleave", () => closeFloat(140));
      ["pointerdown", "dblclick", "click"].forEach((k) => float.addEventListener(k, (ev) => ev.stopPropagation()));
      document.body.appendChild(float);
      const d = ui.pill.getBoundingClientRect(), r = float.getBoundingClientRect(), M = 8;
      const left = Math.max(M, Math.min(d.right - r.width, innerWidth - M - r.width));
      const top = Math.max(M, Math.min(d.top, innerHeight - M - r.height));
      float.style.left = left + "px"; float.style.top = top + "px";
      float.classList.add("open");
    }
    function dropFloat() {
      clearTimeout(closeTimer);
      if (!float) return;
      const panel = float.querySelector(".tj-panel");
      if (ui && panel) ui.root.append(panel);
      float.remove(); float = null;
    }
    function closeFloat(ms) { clearTimeout(closeTimer); closeTimer = setTimeout(dropFloat, ms); }
    function setPinned(v) {
      dropFloat();
      pinned = v;
      try { if (key) { if (v) localStorage.setItem(key, "1"); else localStorage.removeItem(key); } } catch (e) { /* nada */ }
      place();
    }
    function measure(state) {
      ui.root.className = "tarjeta " + state + (pinned ? " pinned" : "");
      ui.root.style.left = "0px"; ui.root.style.top = "0px";
      const r = (state === "pill" ? ui.pill : ui.root).getBoundingClientRect();
      return { w: Math.ceil(r.width), h: Math.ceil(r.height) };
    }
    function area() {
      const W = el.clientWidth, H = el.clientHeight;
      let a = { x: 0, y: 0, w: W, h: H };
      try {
        const grids = chart.getModel().queryComponents({ mainType: "grid" });
        if (grids && grids.length === 1 && grids[0].coordinateSystem) {
          const g = grids[0].coordinateSystem.getRect();
          a = { x: g.x, y: g.y, w: g.width, h: g.height };
        }
      } catch (e) { /* sin rejilla (tarta, calor...) */ }
      return a;
    }
    function corners(a, sz) {
      const L = a.x + INSET, R = a.x + a.w - sz.w - INSET, T = a.y + INSET, B = a.y + a.h - sz.h - INSET;
      return [["tr", R, T], ["tl", L, T], ["br", R, B], ["bl", L, B]].map(([k, x, y]) => ({ k, x, y, w: sz.w, h: sz.h }));
    }
    function score(c, marks) {
      let n = 0, hardHit = false;
      for (const m of marks.hard) { if (m.seg ? segHit(c, ...m.seg) : hit(c, m)) { hardHit = true; break; } }
      for (const m of marks.soft) if (m.seg ? segHit(c, ...m.seg) : hit(c, m)) n++;
      const total = marks.soft.length || 1;
      return { frac: n / total, hardHit };
    }
    function put(state, c) {
      ui.root.className = "tarjeta " + state + (pinned ? " pinned" : "");
      ui.root.dataset.corner = c.k;
      const ox = el.offsetLeft, oy = el.offsetTop;
      if (state === "pill") {   // la pastilla se ancla a su esquina y el panel se despliega hacia dentro
        ui.root.style.left = (c.k[1] === "l" ? c.x : c.x + c.w) + ox + "px";
        ui.root.style.top = (c.k[0] === "t" ? c.y : c.y + c.h) + oy + "px";
      } else {
        ui.root.style.left = c.x + ox + "px";
        ui.root.style.top = c.y + oy + "px";
      }
      ui.root.style.visibility = "";
      last = { state, corner: c.k, pinned };
      el.dataset.tarjeta = state;   // para los tests y el CSS
    }
    function place() {
      if (!ui) return;
      const W = el.clientWidth, H = el.clientHeight;
      if (!W || !H) return;
      // Decisiones de jorge (2026-12-11): la tarjeta es siempre un punto, SIEMPRE arriba a la derecha del gráfico,
      // que se despliega al pasar el ratón (y puede salirse del gráfico, ver openFloat); un clic la deja fija.
      const box = { x: 0, y: 0, w: W, h: H };
      const state = pinned ? "full" : "pill";
      put(state, corners(box, measure(state))[0]);
    }
    function schedule(ms) { clearTimeout(timer); timer = setTimeout(place, ms == null ? 160 : ms); }
    function debug() {
      const a = area(), marks = collectMarks(chart, a);
      return { area: a, soft: marks.soft.length, hard: marks.hard.length, last,
               corners: ui ? corners(a, measure((last && last.state) || "full")).map((c) => Object.assign(c, score(c, marks))) : null };
    }
    return { set, place, schedule, debug, state: () => last, hide() { if (ui) ui.root.style.visibility = "hidden"; }, data: () => t,
             node: () => ui && ui.root };
  }

  // Dibuja la tarjeta (tal como se ve) encima de la imagen del gráfico, para «Copiar con cifras».
  function cardToCanvas(canvas, node, el, ratio) {
    if (!node || node.style.visibility === "hidden") return canvas;
    const ctx = canvas.getContext("2d");
    const base = el.getBoundingClientRect();
    const panel = node.classList.contains("pill") ? node.querySelector(".tj-pill") : node;
    const r = panel.getBoundingClientRect();
    const x = (r.left - base.left) * ratio, y = (r.top - base.top) * ratio, w = r.width * ratio, h = r.height * ratio;
    const cs = getComputedStyle(panel);
    ctx.save();
    ctx.fillStyle = cs.backgroundColor || "rgba(25,25,25,.9)";
    ctx.strokeStyle = cs.borderTopColor || "#444";
    ctx.lineWidth = ratio;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x, y, w, h, 8 * ratio); else ctx.rect(x, y, w, h);
    ctx.fill(); ctx.stroke();
    panel.querySelectorAll(".tj-t, .tj-hip > div, .tj-lines:not([hidden]) .tj-l, .tj-s, .tj-aviso, .tj-sym").forEach((n) => {
      const nr = n.getBoundingClientRect();
      if (!nr.width || getComputedStyle(n).display === "none" || getComputedStyle(n.parentElement).display === "none") return;
      const ns = getComputedStyle(n);
      ctx.fillStyle = ns.color;
      ctx.font = `${ns.fontWeight} ${parseFloat(ns.fontSize) * ratio}px ${ns.fontFamily}`;
      ctx.textBaseline = "top";
      ctx.fillText(n.textContent, (nr.left - base.left) * ratio, (nr.top - base.top + 1) * ratio, (r.right - nr.left - 6) * ratio);
    });
    ctx.restore();
    return canvas;
  }

  function makeRenderer(el, opts) {
    opts = opts || {};
    const chart = echarts.init(el, null, { renderer: "canvas" });
    let last = null, table = null, placePending = false;
    const card = makeCardManager(chart, el, Object.assign({}, opts, { isTable: () => !!table }));
    // "finished" llega también al vaciar el lienzo (clear): solo cuenta cuando ya hay series dibujadas.
    chart.on("finished", () => {
      const m = chart.getModel();
      if (placePending && m && m.getSeriesCount() > 0) { placePending = false; card.place(); }
    });

    // Muchas categorías (decisión de jorge, 2026-12-14): Python manda las 30 mayores y, en payload.todas, el resto.
    // Un botón abajo a la izquierda dice cuántas se ven («30 de 52 · Ver todas») y las muestra TODAS en el mismo
    // hueco, sin scroll: barras finas y sin nombres en el eje (se leen al pasar el cursor, en el tooltip).
    let expanded = false, moreBtn = null;
    function expandOption(option, todas) {
      const isCat = (a) => a && !Array.isArray(a) && a.type === "category";
      const k = isCat(option.yAxis) ? "yAxis" : isCat(option.xAxis) ? "xAxis" : null;
      if (!k) return;
      option[k] = Object.assign({}, option[k], { data: todas.cats, axisTick: { show: false }, name: "",   // sin etiquetas, el nombre quedaría cortado
        axisLabel: Object.assign({}, option[k].axisLabel, { show: false }) });
      option.series.forEach((s, i) => {
        if (todas.series[i]) s.data = todas.series[i];
        delete s.barMaxWidth;
        s.barCategoryGap = "18%";
        if (s.label) s.label = Object.assign({}, s.label, { show: false });
        if (s.itemStyle && s.itemStyle.borderRadius) s.itemStyle = Object.assign({}, s.itemStyle, { borderRadius: 1 });
      });
      option.tooltip = Object.assign({}, option.tooltip, { confine: true });
    }
    function moreButton(payload) {
      const t = payload && !payload.error && !payload.tabla && payload.todas;
      const host = el.parentElement;
      if (!t || !host || !opts.embedded) {
        if (moreBtn) { moreBtn.remove(); moreBtn = null; }
        expanded = false;
        return;
      }
      if (!moreBtn) {
        moreBtn = document.createElement("button");
        moreBtn.type = "button";
        moreBtn.className = "mas-cats";
        const th = payload.theme || {};
        Object.assign(moreBtn.style, { position: "absolute", left: "12px", bottom: "6px", zIndex: 3, font: "11px -apple-system, 'Segoe UI', Inter, sans-serif",
          color: th.muted || "#9c9c9c", background: "transparent", border: `1px solid ${th.axis || "#4a4a4a"}`, borderRadius: "10px",
          padding: "2px 9px", cursor: "pointer", lineHeight: "16px" });
        moreBtn.addEventListener("mouseenter", () => { moreBtn.style.color = th.text || "#efefef"; });
        moreBtn.addEventListener("mouseleave", () => { moreBtn.style.color = th.muted || "#9c9c9c"; });
        moreBtn.addEventListener("click", (ev) => { ev.stopPropagation(); expanded = !expanded; if (last) draw(last); });
        moreBtn.addEventListener("dblclick", (ev) => ev.stopPropagation());   // doble clic en la tarjeta = pantalla completa
        host.appendChild(moreBtn);
      }
      moreBtn.textContent = expanded ? t.menos : t.mas;
      el.dataset.todas = expanded ? "1" : "0";   // para los tests
    }

    function draw(payload) {
      if (payload !== last) expanded = false;   // gráfico nuevo: vuelve a las 30
      last = payload;
      try {
        moreButton(payload);
        if (table) { table.remove(); table = null; }
        if (payload.error) { chart.clear(); card.set(null); return opts.onError && opts.onError(payload.error, payload.theme); }
        opts.onOk && opts.onOk(payload.theme);
        card.set(payload.tarjeta);
        if (payload.tabla) {           // gráfico-tabla: HTML encima de un lienzo vacío
          chart.clear();
          if (opts.onLegend) opts.onLegend([]);
          table = drawTable(el.parentElement || el, payload.tabla, payload.theme);
          card.schedule(0);
          return;
        }
        // Copia profunda: applyAnimation muta la opción y queremos poder repetirla.
        const option = JSON.parse(JSON.stringify(payload.option));
        applyRenderers(option);
        applyFormatting(option);
        if (opts.embedded) applyEmbedded(option, opts.onLegend);
        if (moreBtn && option.grid && !Array.isArray(option.grid)) option.grid.bottom = (option.grid.bottom || 0) + 26;   // hueco del botón
        if (expanded && payload.todas) expandOption(option, payload.todas);
        applyAnimation(option, payload.anim);
        placePending = false;
        chart.clear();                 // clear() => la animación de entrada se reproduce SIEMPRE
        placePending = !!payload.tarjeta;   // antes de setOption: sin animación, "finished" llega dentro de él
        chart.setOption(option, true); // true = notMerge
        if (payload.tarjeta) card.schedule(((payload.anim && payload.anim.duration) || 650) * 2 + 400);   // red de seguridad
      } catch (e) {
        opts.onError && opts.onError({ title: "Error en el frontend", detail: String((e && e.stack) || e) });
      }
    }

    // ResizeObserver dispara una vez nada más observar, aunque el tamaño no haya cambiado. Ese resize()
    // "de cortesía" llega a los ~50 ms y CORTA la animación de entrada (los gráficos aparecían ya llenos).
    // Solo redimensionamos si el tamaño cambia de verdad.
    let lw = el.clientWidth, lh = el.clientHeight;
    function fit() {
      const w = el.clientWidth, h = el.clientHeight;
      if (!w || !h || (w === lw && h === lh)) return false;   // 0: hidden with its view, it keeps its size
      lw = w; lh = h;
      chart.resize();
      return true;
    }
    const ro = new ResizeObserver(() => {
      if (!fit()) return;
      card.hide();
      card.schedule();                 // la tarjeta se recoloca al acabar de redimensionar, no en cada fotograma
    });
    ro.observe(el);
    return {
      draw,
      replay() { if (last) { fit(); draw(last); } },   // fit first: a resize after drawing would cut the animation
      image(conCifras) {
        const bg = (last && last.theme && last.theme.bg) || "#191919";
        if (table || (conCifras && card.node())) {
          const cv = chart.getRenderedCanvas({ pixelRatio: 2, backgroundColor: bg });
          if (conCifras) cardToCanvas(cv, card.node(), el, 2);
          return cv.toDataURL("image/png");
        }
        return chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: bg });
      },
      hasCard() { return !!(last && last.tarjeta); },
      cardState() { return card.state(); },
      placeCard() { card.place(); },
      debugCard() { return card.debug(); },
      toggleSeries(name) { chart.dispatchAction({ type: "legendToggleSelect", name }); },
      dispose() { if (moreBtn) moreBtn.remove(); ro.disconnect(); card.set(null); if (table) table.remove(); chart.dispose(); },
    };
  }
  window.makeRenderer = makeRenderer;

  // ---- modo "un solo gráfico" (index.html): ventana del visor de la fase 1
  const el = document.getElementById("chart");
  if (el) {
    const errBox = document.getElementById("error");
    const r = makeRenderer(el, {
      onError(err, theme) {
        errBox.style.display = "flex";
        errBox.querySelector("h2").textContent = err.title;
        errBox.querySelector("pre").textContent = err.detail;
        if (theme) document.body.style.background = theme.bg;
      },
      onOk(theme) { errBox.style.display = "none"; if (theme) document.body.style.background = theme.bg; },
    });
    window.renderChart = r.draw;
    window.addEventListener("keydown", (ev) => { if (ev.key === "r" || ev.key === "R") r.replay(); });
  }
})();

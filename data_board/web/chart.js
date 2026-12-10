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
  const nfCompact = new Intl.NumberFormat("es-ES", { notation: "compact", maximumFractionDigits: 1 });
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
      if (s.label && s.label.show && s.type !== "pie") {
        s.label.formatter = (p) => fmt(Array.isArray(p.value) ? p.value[1] : p.value);
      }
    });
  }

  function applyAnimation(option, anim) {
    if (!anim.enabled) { option.animation = false; return; }
    const { stagger, seriesOffset, duration, type, pieEffect } = anim;

    option.series.forEach((s, si) => {
      const base = si * seriesOffset;
      const n = Array.isArray(s.data) ? s.data.length : 0;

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
    if (option.grid) option.grid = Object.assign({}, option.grid, { top, left: 16, right: 20, bottom: 12 });
    if (onLegend) onLegend(items);
  }

  function makeRenderer(el, opts) {
    opts = opts || {};
    const chart = echarts.init(el, null, { renderer: "canvas" });
    let last = null;

    function draw(payload) {
      last = payload;
      try {
        if (payload.error) { chart.clear(); return opts.onError && opts.onError(payload.error, payload.theme); }
        opts.onOk && opts.onOk(payload.theme);
        // Copia profunda: applyAnimation muta la opción y queremos poder repetirla.
        const option = JSON.parse(JSON.stringify(payload.option));
        applyFormatting(option);
        if (opts.embedded) applyEmbedded(option, opts.onLegend);
        applyAnimation(option, payload.anim);
        chart.clear();                 // clear() => la animación de entrada se reproduce SIEMPRE
        chart.setOption(option, true); // true = notMerge
      } catch (e) {
        opts.onError && opts.onError({ title: "Error en el frontend", detail: String((e && e.stack) || e) });
      }
    }

    // ResizeObserver dispara una vez nada más observar, aunque el tamaño no haya cambiado. Ese resize()
    // "de cortesía" llega a los ~50 ms y CORTA la animación de entrada (los gráficos aparecían ya llenos).
    // Solo redimensionamos si el tamaño cambia de verdad.
    let lw = el.clientWidth, lh = el.clientHeight;
    const ro = new ResizeObserver(() => {
      const w = el.clientWidth, h = el.clientHeight;
      if (w === lw && h === lh) return;
      lw = w; lh = h;
      chart.resize();
    });
    ro.observe(el);
    return {
      draw,
      replay() { if (last) draw(last); },
      image() { return chart.getDataURL({ type: "png", pixelRatio: 2, backgroundColor: (last && last.theme && last.theme.bg) || "#191919" }); },
      toggleSeries(name) { chart.dispatchAction({ type: "legendToggleSelect", name }); },
      dispose() { ro.disconnect(); chart.dispose(); },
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

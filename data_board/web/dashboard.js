// Interfaz del tablero. Toda la lógica "de verdad" (dataset, LLM, estado del
// tablero) está en Python (dashboard.py); aquí solo se pinta y se reenvían
// acciones. Cada llamada a ``api().método()`` devuelve una Promise con el JSON
// que retorna el método de DashboardApi.
(function () {
  "use strict";
  const $ = (s, el) => (el || document).querySelector(s);
  const api = () => window.pywebview.api;
  const ic = (name, cls) => window.Icons.svg(name, cls);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const nfS = new Intl.NumberFormat("es-ES", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const nfI = new Intl.NumberFormat("es-ES");
  const secs = (x) => nfS.format(x) + " s";
  // Long durations in minutes: «2 min 47 s» reads better than «166,7 s».
  const dur = (x) => (x < 60 ? secs(x) : Math.floor(x / 60) + " min " + String(Math.floor(x % 60)).padStart(2, "0") + " s");

  let board = { layout: "grid", active: null, charts: [] };
  const payloads = {};         // id -> payload (se reciben una sola vez)
  const cards = new Map();     // id -> { el, renderer, title, sub }
  const pending = new Set();   // ids ya creados en Python pero aún "en cola" para mostrarse
  let busy = false, dataset = null, PHASES = {};
  // Mismo modelo que board.py (SIZES): [columnas, filas] en la rejilla 6×2. xl = pantalla completa.
  // El tamaño se cambia arrastrando los bordes de la tarjeta (el menú ⋯ ya no lo lleva).
  const SIZES = { s: [2, 1], m: [3, 1], a: [4, 1], w: [6, 1], t: [2, 2], l: [3, 2], g: [4, 2], f: [6, 2], xl: [6, 2] };
  const SIZE_NAME = { s: "Pequeño", m: "Mediano", a: "Amplio", w: "Ancho", t: "Alto", l: "Grande", g: "Muy grande", f: "Completo" };

  // ------------------------------------------------------------------ estado del agente
  // Orbe (thinkingorbs.com) + frase gris con un brillo que la cruza de izquierda a derecha al
  // ritmo del orbe + tres puntos que se escriben uno a uno (. .. ... .) + tiempo trabajando.
  const TARGET_PERIOD = 3200;   // ms por vuelta: se ajusta la velocidad de cada orbe a este ritmo
  const lookKey = (o) => (o.variant && o.variant !== "default" ? o.state + "-" + o.variant : o.state);

  function makeStatus(phase, opts) {
    opts = opts || {};
    const el = document.createElement("div");
    el.className = "status" + (opts.small ? " small" : "");
    el.innerHTML = '<svg class="orb" viewBox="0 0 20 20"></svg><span class="phrase"></span><span class="dots">.</span><span class="elapsed"></span>';
    const svg = $(".orb", el), phrase = $(".phrase", el), dots = $(".dots", el), elapsed = $(".elapsed", el);
    // With `trace`: finished steps on top (✓ and how long they took); below, what the current step is doing
    // (e.g. «Validando con datos no vistos · 3/12»), with a bar when the total is known.
    let box = el, done = null, detail = null, bar = null, nDone = -1;
    if (opts.trace) {
      box = document.createElement("div");
      box.className = "trace";
      done = document.createElement("ol");
      done.className = "steps";
      detail = document.createElement("div");
      detail.className = "detail";
      detail.innerHTML = '<span class="dtext"></span><span class="bar"><i></i></span>';
      bar = $(".bar", detail);
      box.append(done, el, detail);
    }
    const t0 = performance.now();
    let orb = null, current = null, n = 1;

    function setPhase(p) {
      if (!p || !p.orb) return;
      const k = lookKey(p.orb);
      if (k === current) return;
      current = k;
      phrase.textContent = p.label;
      const T = window.ThinkingOrbs;
      const period = T.PERIOD[k] || 6500;
      const speed = Math.min(5, Math.max(0.8, period / TARGET_PERIOD));
      phrase.style.setProperty("--period", Math.round(period / speed) + "ms");   // mismo ritmo que el orbe
      phrase.style.animation = "none"; void phrase.offsetWidth; phrase.style.animation = "";  // reinicia el barrido
      if (orb) orb.destroy();
      svg.textContent = "";
      orb = T.mountOrb(svg, { state: p.orb.state, variant: p.orb.variant, size: opts.small ? 16 : 20, speed, label: p.label });
    }
    const dotTimer = setInterval(() => { n = (n % 3) + 1; dots.textContent = ".".repeat(n); }, 420);
    const clock = setInterval(() => { elapsed.textContent = dur((performance.now() - t0) / 1000); }, 100);
    elapsed.textContent = secs(0);
    setPhase(phase);
    function setPasos(pasos) {
      if (!done || !pasos) return;
      const hechos = pasos.filter((p) => p.done);
      if (hechos.length !== nDone) {
        nDone = hechos.length;
        done.textContent = "";
        hechos.forEach((p) => {
          const li = document.createElement("li");
          li.innerHTML = ic("check") + '<span class="l"></span><span class="s"></span>';
          $(".l", li).textContent = p.label;
          $(".s", li).textContent = dur(p.s);
          done.appendChild(li);
        });
      }
      const cur = pasos.length && !pasos[pasos.length - 1].done ? pasos[pasos.length - 1] : null;
      let txt = "";
      if (cur && cur.detalle) {
        const cuenta = cur.total ? (cur.detalle === cur.label  // reading the prompt: «3.200 de 12.400 tokens»
          ? nfI.format(cur.hecho) + " de " + nfI.format(cur.total) + " tokens"
          : cur.hecho + 1 + "/" + cur.total) : "";
        txt = cur.detalle === cur.label ? cuenta : cur.detalle + (cuenta ? " · " + cuenta : "");
      }
      $(".dtext", detail).textContent = txt;
      detail.classList.toggle("on", !!txt);
      const frac = cur && cur.total ? Math.min(1, Math.max(0, cur.hecho / cur.total)) : null;
      bar.hidden = frac == null;
      if (frac != null) bar.firstChild.style.width = (frac * 100).toFixed(1) + "%";
    }
    return {
      el: box, setPhase, setPasos,
      stop() { clearInterval(dotTimer); clearInterval(clock); if (orb) orb.destroy(); box.remove(); if (this.onstop) this.onstop(); },
    };
  }

  // Pregunta a Python cada 200 ms qué está haciendo el agente.
  function poll(cb) {
    let alive = true, inflight = false;
    const t = setInterval(async () => {
      if (inflight || !alive) return;
      inflight = true;
      try { const p = await api().get_progress(); if (alive) cb(p); } catch (e) { /* ventana cerrándose */ }
      inflight = false;
    }, 200);
    return () => { alive = false; clearInterval(t); };
  }

  // ------------------------------------------------------------------ chat
  const log = $("#log");
  const scrollDown = () => { log.scrollTop = log.scrollHeight; };
  // While the agent works the chat follows what it writes (answer AND progress steps), unless the user has
  // scrolled up to read: then it stays put until they come back down to the end.
  let follow = true;
  log.addEventListener("scroll", () => { follow = log.scrollHeight - log.scrollTop - log.clientHeight < 24; }, { passive: true });
  const followDown = () => { if (follow) scrollDown(); };
  function addMsg(kind, text) {
    const el = document.createElement("div");
    el.className = "msg " + kind;
    if (text != null) el.textContent = text;
    log.appendChild(el);
    scrollDown();
    return el;
  }

  // Mensaje del usuario; si preguntaba por un gráfico, encima va la referencia («Sobre …»).
  function addUser(text, chart) {
    if (chart) {
      const c = document.createElement("div");
      c.className = "ucite";
      c.innerHTML = ic("chart");
      const t = document.createElement("span");
      t.textContent = "Sobre «" + chart.title + "»";
      c.appendChild(t);
      log.appendChild(c);
    }
    return addMsg("user", text);
  }

  // Un turno del asistente = burbuja con la respuesta + (debajo, en pequeño) la información de la petición.
  function addTurn(before) {
    const wrap = document.createElement("div");
    wrap.className = "turn";
    const bubble = document.createElement("div");
    bubble.className = "msg bot";
    wrap.appendChild(bubble);
    log.insertBefore(wrap, before || null);
    return { wrap, bubble };
  }

  // A primera vista: tiempo total · tokens generados. (Las velocidades del modelo quedan para el desarrollador.)
  // Few tokens are written (the answer is short); the time goes into reading the prompt and calculating, which
  // the steps show when expanded.
  function statsLine(st) {
    const parts = [];
    const total = st.pasos && st.pasos.length ? st.pasos.reduce((a, p) => a + p.s, 0) : st.total_s;
    if (total != null) parts.push(dur(total));
    const tok = st.completion_tokens || st.reasoning_tokens || 0;
    if (tok) parts.push(nfI.format(tok) + (tok === 1 ? " token escrito" : " tokens escritos"));
    return parts.join(" · ");
  }
  function pasosText(st) {
    const lines = (st.pasos || []).map((p) => "• " + p.label + " · " + dur(p.s));
    if (st.prompt_tokens) lines.push("• Tokens leídos: " + nfI.format(st.prompt_tokens));
    return lines.join("\n");
  }

  // Markdown mínimo y seguro (se construye con DOM, nunca innerHTML): **negrita**, *cursiva*, `código`, listas.
  function inlineMd(parent, text) {
    const re = /(\*\*[^*\n]+?\*\*|`[^`\n]+?`|(?<![*\w])\*[^*\s][^*\n]*?\*(?![*\w]))/g;
    let last = 0, m;
    while ((m = re.exec(text))) {
      if (m.index > last) parent.appendChild(document.createTextNode(text.slice(last, m.index)));
      const tok = m[0];
      const el = document.createElement(tok.startsWith("**") ? "strong" : tok.startsWith("`") ? "code" : "em");
      el.textContent = tok.startsWith("**") ? tok.slice(2, -2) : tok.slice(1, -1);
      parent.appendChild(el);
      last = m.index + tok.length;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }
  function renderMd(el, text) {
    el.textContent = "";
    text.split("\n").forEach((line, i, arr) => {
      const li = /^\s*(?:[-*•]|\d+[.)])\s+(.*)$/.exec(line);
      if (li) {
        const row = document.createElement("div");
        row.className = "li";
        inlineMd(row, li[1]);
        el.appendChild(row);
        return;
      }
      inlineMd(el, line);
      if (i < arr.length - 1 && !/^\s*(?:[-*•]|\d+[.)])\s+/.test(arr[i + 1])) el.appendChild(document.createElement("br"));
    });
  }

  // Máquina de escribir: el texto que llega de Python (a trozos) se va revelando letra a letra.
  function makeTyper(el) {
    let target = "", shown = 0, raf = 0, last = 0, done = null;
    const step = (now) => {
      raf = 0;
      const dt = Math.min(now - last, 100); last = now;
      const backlog = target.length - shown;
      if (backlog > 0) {
        const speed = Math.max(60, backlog * 6);            // car/s: se acelera si va retrasado
        shown = Math.min(target.length, shown + Math.max(1, Math.round(speed * dt / 1000)));
        renderMd(el, target.slice(0, shown));
        followDown();
      }
      if (shown < target.length) raf = requestAnimationFrame(step);
      else if (done) { done(); done = null; }
    };
    const kick = () => { if (!raf) { last = performance.now(); raf = requestAnimationFrame(step); } };
    return {
      set(t) { if (t.length >= target.length || !t.startsWith(target.slice(0, 20))) { target = t; kick(); } },
      finish(t) { target = t; return new Promise((res) => { if (shown >= target.length) { renderMd(el, target); res(); } else { done = res; kick(); } }); },
    };
  }

  function showLlmError(err, canConfigure) {
    const el = addMsg("err");
    const b = document.createElement("b");
    b.textContent = err.title;
    el.appendChild(b);
    el.appendChild(document.createTextNode(err.detail));
    if (canConfigure) {
      const btn = document.createElement("button");
      btn.className = "btn";
      btn.textContent = "Abrir ajustes del modelo";
      btn.onclick = openSettings;
      el.appendChild(document.createElement("br"));
      el.appendChild(btn);
    }
    scrollDown();
  }

  async function send(text) {
    text = (text || "").trim();
    if (!text || busy) return;
    setBusy(true);
    clearSuggestions();
    const cited = cite;
    setCite(null);
    addUser(text, cited);
    $("#input").value = "";
    autosize();

    const status = makeStatus(PHASES.prefill, { trace: true });
    log.appendChild(status.el);
    scrollDown();
    let turn = null, typer = null;   // la burbuja se crea al llegar el primer texto (streaming)
    // Each new step (✓ line, detail, bar) makes the box taller: keep following it like the typed answer.
    const followRO = new ResizeObserver(followDown);
    followRO.observe(status.el);
    status.onstop = () => followRO.disconnect();
    const stopPoll = poll((p) => {
      if (p.phase) status.setPhase(p);
      status.setPasos(p.pasos);
      followDown();
      if (p.partial) {
        if (!turn) { turn = addTurn(status.el); typer = makeTyper(turn.bubble); }
        typer.set(p.partial);
      }
    });

    let res;
    try { res = cited ? await api().send(text, cited.id) : await api().send(text); }
    catch (e) { res = { ok: false, error: { title: "Error interno", detail: String(e) } }; }
    if (res.cancelled) { stopPoll(); status.stop(); endStopped(turn, typer, res.message); setBusy(false); return; }
    if (!res.ok) { stopPoll(); status.stop(); showLlmError(res.error, res.can_configure); setBusy(false); return; }

    // Los gráficos se muestran YA, en cola, mientras el modelo sigue analizando.
    if (res.dataset) { setDataset(res.dataset); dv.refresh(); }   // hay columnas calculadas nuevas: la tabla también
    board = res.board;
    res.new.forEach((c) => {
      payloads[c.id] = c.payload;
    });
    hv.add(res.historial);               // el histórico recibe también los nuevos (si se está viendo, se apilan arriba)
    renderBoard();                       // un único reparto: los nuevos entran uno tras otro y el resto se recoloca
    if (res.new.length && board.layout !== "grid") $("#layout-seg [data-layout=grid]").classList.add("nuevo");   // aviso: punto azul
    const queue = sleep(res.new.length * 140 + DUR);

    let message = res.message, stats = res.stats, verif = null;
    if (res.analyze) {
      status.setPhase(PHASES.analyze);
      let ans;
      try { ans = await api().answer(); }
      catch (e) { ans = { ok: false, error: { title: "Error interno", detail: String(e) } }; }
      if (ans.cancelled) { stopPoll(); status.stop(); await endStopped(turn, typer, ans.message); await queue; setBusy(false); return; }
      if (ans.ok) { message = ans.message; stats = ans.stats; verif = ans.verificacion; }
      else showLlmError(ans.error, ans.can_configure);
    }
    stopPoll();
    status.stop();

    if (!turn) { turn = addTurn(); typer = makeTyper(turn.bubble); }
    await typer.finish(message || "Hecho.");
    if (res.errors && res.errors.length) turn.bubble.appendChild(warnBox(res.errors));
    if (verif) turn.bubble.appendChild(verifBox(verif));
    const meta = makeMeta(stats, res.notes);
    turn.wrap.appendChild(meta);
    scrollDown();
    await queue;
    setBusy(false);
    nextSuggestions();
  }

  // Debajo del mensaje, en pequeño: tiempo y tokens; si hubo acciones sobre el tablero, al desplegar se ven SOLO ellas.
  function makeMeta(stats, notes) {
    const acts = notes || [];
    const pasos = stats && stats.pasos && stats.pasos.length ? pasosText(stats) : "";
    const meta = document.createElement(acts.length || pasos ? "details" : "div");
    meta.className = "meta";
    const line = stats ? statsLine(stats) : "";
    if (acts.length || pasos) {
      const sum = document.createElement("summary");
      sum.textContent = line || "Acciones";   // the CSS adds the arrow (›); a click shows steps and actions
      meta.appendChild(sum);
      if (pasos) {
        const pl = document.createElement("div");
        pl.className = "acts pasos";
        pl.textContent = pasos;
        meta.appendChild(pl);
      }
      if (acts.length) {
        const list = document.createElement("div");
        list.className = "acts";
        list.textContent = acts.map((x) => "• " + x).join("\n");
        meta.appendChild(list);
      }
      meta.addEventListener("toggle", scrollDown);
    } else meta.textContent = line;
    return meta;
  }
  // Respuesta parada a medias: se queda lo escrito y debajo «Detenido».
  async function endStopped(turn, typer, partial) {
    $("#btn-send").classList.remove("stopping");
    if (!turn) { turn = addTurn(); typer = makeTyper(turn.bubble); }
    await typer.finish(partial || "");
    if (!partial) turn.bubble.remove();
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = "Detenido";
    turn.wrap.appendChild(m);
    scrollDown();
  }
  // Cifras de la respuesta que no salen de lo calculado: o se puso la conclusión del test (sustituida) o el texto
  // del modelo se muestra tal cual, marcado (sin_comprobar).
  function verifBox(v) {
    const w = document.createElement("div");
    w.className = "warn";
    w.innerHTML = ic("warn");
    const wt = document.createElement("span");
    const raras = (v.extrañas || []).slice(0, 6).join(", ");
    wt.textContent = v.modo === "sustituida"
      ? "Algunas cifras de la respuesta no salían del test" + (raras ? " (" + raras + ")" : "") + ": se muestra la conclusión calculada."
      : "Cifras sin comprobar" + (raras ? ": " + raras + " no aparece" + ((v.extrañas || []).length > 1 ? "n" : "") + " en lo calculado." : ".");
    w.appendChild(wt);
    return w;
  }
  function warnBox(errors) {
    const w = document.createElement("div");
    w.className = "warn";
    w.innerHTML = ic("warn");
    const wt = document.createElement("span");
    wt.textContent = "No pude dibujar:\n" + errors.map((e) => "• " + e).join("\n");
    w.appendChild(wt);
    return w;
  }

  // Conversación guardada (al abrir la app o un CSV): se pinta tal cual, sin animación de escritura.
  // Un plan seguido de su análisis se ve como una sola respuesta (como en directo), con las acciones del plan.
  function renderChat(entries) {
    log.textContent = "";
    (entries || []).forEach((e, i) => {
      if (e.role === "user") return addUser(e.text, e.chart);
      if (e.kind === "error") return showLlmError({ title: e.title || "Error", detail: e.text || "" }, false);
      const next = entries[i + 1];
      if (e.kind === "plan" && next && next.kind === "analysis") { next._notes = e.notes; next._errors = e.errors; return; }
      const turn = addTurn();
      if (e.cancelled) {   // respuesta parada: lo escrito (si hubo algo) y «Detenido»
        if (e.text) renderMd(turn.bubble, e.text); else turn.bubble.remove();
        const m = document.createElement("div"); m.className = "meta"; m.textContent = "Detenido"; turn.wrap.appendChild(m);
        return;
      }
      renderMd(turn.bubble, e.text || "Hecho.");
      const errs = e.errors || e._errors;
      if (errs && errs.length) turn.bubble.appendChild(warnBox(errs));
      if (e.verificacion) turn.bubble.appendChild(verifBox(e.verificacion));
      if (e.stats || (e.notes || e._notes || []).length) turn.wrap.appendChild(makeMeta(e.stats, e.notes || e._notes));
    });
    scrollDown();
  }

  function setBusy(b) {
    busy = b;
    $("#input").disabled = b;
    sendState();
    if (!b) $("#input").focus();
  }
  // Botón de enviar: gris mientras no hay nada que enviar (o el modelo está respondiendo), azul cuando sí.
  // Mientras responde, si el backend sabe cancelar (api().cancel), el mismo botón pasa a «parar» (cuadrado).
  const canCancel = () => typeof api().cancel === "function";
  function sendState() {
    const stop = busy && canCancel();
    const on = !busy && !!$("#input").value.trim();
    const b = $("#btn-send");
    if (b.classList.contains("stop") !== stop) b.innerHTML = ic(stop ? "stop" : "send", stop ? "stop" : "send");
    b.classList.toggle("stop", stop);
    b.classList.toggle("on", on);
    b.title = stop ? "Parar la respuesta" : "Enviar (↩)";
    b.setAttribute("aria-label", stop ? "Parar" : "Enviar");
    b.setAttribute("aria-disabled", on || stop ? "false" : "true");
  }
  async function stopReply() {
    if (!busy || !canCancel()) return;
    $("#btn-send").classList.add("stopping");
    try { await api().cancel(); } catch (e) { /* ya había terminado */ }
  }

  function autosize() {
    const t = $("#input");
    const empty = !t.value && t.placeholder;       // vacía: se mide el placeholder, que también puede ocupar varias líneas
    if (empty) t.value = t.placeholder;
    t.classList.remove("multi");
    t.style.height = "32px";                      // una línea: mide lo mismo que el botón
    if (t.scrollHeight > 34) {                    // varias líneas: la caja crece y el botón sigue centrado
      t.classList.add("multi");
      t.style.height = "auto";
      t.style.height = Math.min(t.scrollHeight, 140) + "px";
    }
    if (empty) t.value = "";
    sendState();
  }

  // --------------------------------------------------------------- tablero
  function visibleIds() {
    const shown = board.charts.map((c) => c.id).filter((id) => !pending.has(id));
    if (board.layout === "data") return [];
    return board.layout === "tabs" ? [] : shown;   // «tabs» = histórico: el tablero se esconde
  }

  // Cabecera: título (con chincheta si está fijado) y subtítulo apilados, leyenda de las series y dos controles:
  // pantalla completa y «⋯» (repetir animación, fijar, tamaño y quitar, con su nombre escrito).
  function makeCard(meta) {
    const el = document.createElement("div");
    el.className = "card";
    el.innerHTML = `<div class="card-h"><div class="tt"><div class="t">${ic("pin", "pinmark")}<span></span></div><div class="s"></div></div>
      <div class="lg"></div>
      <div class="ctl"><button class="icon" type="button" data-a="max" title="Pantalla completa (doble clic)" aria-label="Pantalla completa">${ic("max")}</button>
      <button class="icon" type="button" data-a="more" title="Más acciones" aria-label="Más acciones" aria-haspopup="menu" aria-expanded="false">${ic("more")}</button></div></div>
      <div class="card-b"><div class="plot"></div></div>
      ${["n", "e", "s", "w", "ne", "nw", "se", "sw"].map((d) => `<div class="rz ${d}" data-rz="${d}"></div>`).join("")}`;
    $(".t span", el).textContent = meta.title;
    $(".s", el).textContent = meta.subtitle;
    el.addEventListener("click", (ev) => {
      const a = ev.target.closest("[data-a]");
      if (a) {
        const act = a.dataset.a;
        if (act === "max") toggleMax(meta.id);
        else if (act === "more") toggleCardMenu(meta.id, a);
        return;
      }
      const lg = ev.target.closest(".lg button");
      if (lg) { lg.classList.toggle("off"); cards.get(meta.id).renderer.toggleSeries(lg.dataset.name); }
    });
    el.addEventListener("pointerdown", (ev) => { const h = ev.target.closest("[data-rz]"); if (h) startResize(ev, meta.id, h.dataset.rz); });
    el.addEventListener("dblclick", (ev) => { if (ev.target.closest(".card-h") && !ev.target.closest("button")) toggleMax(meta.id); });
    return { el, renderer: null };
  }

  function renderLegend(c, items) {
    const box = $(".lg", c.el);
    box.textContent = "";
    c.el.classList.toggle("lg-below", items.length > 3);   // muchas series: la leyenda baja a su propia línea
    items.forEach((it) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.name = it.name;
      b.title = "Mostrar u ocultar «" + it.name + "»";
      const sw = document.createElement("i");
      sw.style.background = it.color;
      b.append(sw, document.createTextNode(it.name));
      box.appendChild(b);
    });
  }

  // ---------------------------------------------------------------- menús desplegables
  let openMenu = null;   // { el, btn, card }
  function closeMenu() {
    if (!openMenu) return;
    if (openMenu.temp) openMenu.el.remove(); else openMenu.el.hidden = true;
    openMenu.btn.setAttribute("aria-expanded", "false");
    if (openMenu.card) openMenu.card.classList.remove("menu-open");
    openMenu = null;
  }
  function showMenu(el, btn, card, temp) {
    closeMenu();
    el.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    if (card) card.classList.add("menu-open");
    openMenu = { el, btn, card, temp };
    const first = el.querySelector("button");
    if (first) first.focus({ preventScroll: true });
  }
  function toggleCardMenu(id, btn) {
    const c = cards.get(id);
    if (openMenu && openMenu.card === c.el) return closeMenu();
    const m = board.charts.find((x) => x.id === id) || {};
    const menu = document.createElement("div");
    menu.className = "menu";
    menu.setAttribute("role", "menu");
    const item = (a, icon, label, note, cls) =>
      `<button type="button" role="menuitem" data-m="${a}"${cls ? ` class="${cls}"` : ""}>${ic(icon)}${label}${note ? `<span class="note">${note}</span>` : ""}</button>`;
    menu.innerHTML = item("ask", "ask", "Preguntar sobre este gráfico") + "<hr>" +
      item("replay", "replay", "Repetir animación") +
      item("pin", "pin", m.pinned ? "Desfijar" : "Fijar") + "<hr>" +
      item("copy", "img", "Copiar como imagen") +
      (c.renderer && c.renderer.hasCard() ? item("copycard", "img", "Copiar con las cifras") : "") +
      item("save", "download", "Guardar imagen…") +
      item("data", "table", "Ver datos") + item("spec", "code", "Ver especificación") +
      "<hr>" + item("close", "x", "Quitar", "", "danger");
    menu.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-m]");
      if (!b) return;
      ev.stopPropagation();
      const act = b.dataset.m;
      closeMenu();
      if (act === "ask") setCite({ id, title: m.title });
      else if (act === "replay") c.renderer && c.renderer.replay();
      else if (act === "pin") togglePin(id);
      else if (act === "copy") copyImage(id);
      else if (act === "copycard") copyImage(id, true);
      else if (act === "save") saveImage(id, m.title);
      else if (act === "data") showChartData(id);
      else if (act === "spec") showChartSpec(id);
      else if (act === "close") removeChart(id);
    });
    c.el.appendChild(menu);
    showMenu(menu, btn, c.el, true);
  }

  function ensureRenderer(id) {
    const c = cards.get(id);
    if (c.renderer) return;
    const plot = $(".plot", c.el);
    c.renderer = makeRenderer(plot, {
      embedded: true,
      key: ((workspaces.find((w) => w.active) || {}).id || "") + ":" + id,   // la tarjeta fijada se recuerda por gráfico
      onError(err) {
        let box = $(".card-err", c.el);
        if (!box) { box = document.createElement("div"); box.className = "card-err"; $(".card-b", c.el).appendChild(box); }
        box.textContent = err.title + "\n" + err.detail;
      },
      onOk() { const box = $(".card-err", c.el); if (box) box.remove(); },
      onLegend(items) { renderLegend(c, items); },
    });
    c.renderer.draw(payloads[id]);
  }

  // ---------------------------------------------------------------- animación de paneles (FLIP)
  // Al cambiar el reparto, cada panel se desliza/redimensiona desde donde estaba (transform, 60 fps) con su
  // contenido oculto; al llegar, el gráfico vuelve a hacer su animación de llenado. Los nuevos aparecen vacíos
  // (fundido + escala) y SOLO entonces se dibujan; los que se quitan se desvanecen fuera de la rejilla.
  const DUR = 360, EASE = "cubic-bezier(.2,.8,.2,1)";
  const moved = (a, b) => Math.abs(a.left - b.left) > 1 || Math.abs(a.top - b.top) > 1 ||
                          Math.abs(a.width - b.width) > 1 || Math.abs(a.height - b.height) > 1;

  function flip(c, id, from, to) {
    const el = c.el, token = (c.anim = (c.anim || 0) + 1);
    el.classList.remove("entering");                         // si estaba entrando, este movimiento lo sustituye
    el.classList.add("moving");                              // el contenido se oculta mientras se mueve
    el.style.transition = "none";
    el.style.transformOrigin = "0 0";
    el.style.transform = `translate(${from.left - to.left}px, ${from.top - to.top}px) scale(${from.width / to.width}, ${from.height / to.height})`;
    el.getBoundingClientRect();                              // fuerza el estilo inicial antes de animar
    el.style.transition = `transform ${DUR}ms ${EASE}`;
    el.style.transform = "";
    setTimeout(() => {
      if (c.anim !== token) return;                          // otro cambio en marcha: ese se encarga
      el.style.transition = "";
      el.classList.remove("moving");
      if (c.renderer) c.renderer.replay(); else ensureRenderer(id);
    }, DUR + 20);
  }

  function enter(c, id, i) {
    const el = c.el, token = (c.anim = (c.anim || 0) + 1);
    el.classList.add("entering");
    setTimeout(() => {
      if (c.anim !== token) return;
      el.style.transition = `opacity ${DUR}ms ease, transform ${DUR}ms ${EASE}`;
      el.classList.remove("entering");
      setTimeout(() => { if (c.anim === token) { el.style.transition = ""; ensureRenderer(id); } }, DUR);
    }, 60 + i * 140);                                        // si llegan varios, uno detrás de otro
  }

  function leave(c, rect, stageRect) {
    const el = c.el;
    c.anim = (c.anim || 0) + 1;
    if (!rect) { c.renderer && c.renderer.dispose(); el.remove(); return; }
    // Sale de la rejilla (posición absoluta donde estaba) para no empujar a los demás mientras se desvanece.
    Object.assign(el.style, { position: "absolute", left: rect.left - stageRect.left + "px", top: rect.top - stageRect.top + "px",
                              width: rect.width + "px", height: rect.height + "px", gridColumn: "", gridRow: "", zIndex: 1 });
    el.classList.add("leaving");
    el.getBoundingClientRect();
    el.style.transition = `opacity 240ms ease, transform 240ms ease`;
    el.style.opacity = "0";
    el.style.transform = "scale(.94)";
    setTimeout(() => { c.renderer && c.renderer.dispose(); el.remove(); }, 260);
  }

  function renderBoard() {
    const stage = $("#stage");
    const stageRect = stage.getBoundingClientRect();
    const first = new Map();                                 // FIRST: dónde está cada panel ahora mismo
    cards.forEach((c, id) => { if (!c.el.hidden) first.set(id, c.el.getBoundingClientRect()); });

    const ids = new Set(board.charts.map((c) => c.id));
    for (const [id, c] of cards) {                           // los que ya no están: se desvanecen
      if (!ids.has(id)) { leave(c, first.get(id), stageRect); cards.delete(id); }
    }
    const vis = new Set(visibleIds());
    board.charts.forEach((meta) => {
      if (pending.has(meta.id)) return;
      if (!cards.has(meta.id)) { const c = makeCard(meta); c.fresh = true; cards.set(meta.id, c); stage.appendChild(c.el); }
      const c = cards.get(meta.id);
      c.el.hidden = !vis.has(meta.id);
      const isMax = board.focus === meta.id && board.layout === "grid";
      if (c.el.classList.contains("max") !== isMax || c.fresh) {
        const mb = $("[data-a=max]", c.el);
        mb.innerHTML = ic(isMax ? "min" : "max");
        mb.title = isMax ? "Salir de pantalla completa (Esc)" : "Pantalla completa (doble clic)";
      }
      c.el.classList.toggle("max", isMax);
      c.el.classList.toggle("pinned", !!meta.pinned);
    });
    // orden del DOM = orden del tablero (solo si cambió)
    const want = board.charts.map((m) => cards.get(m.id)).filter(Boolean).map((c) => c.el);
    const inGrid = [...stage.children].filter((el) => !el.classList.contains("leaving"));
    if (want.some((el, i) => inGrid[i] !== el)) want.forEach((el) => stage.appendChild(el));

    // Rejilla FIJA 6×2 (sin scroll, máximo 6 gráficos): Python calcula dónde va cada uno (board.places()).
    const hist = board.layout === "tabs";   // histórico: pila de gráficos aparte (hv), el tablero no se toca
    stage.style.setProperty("--cols", 6);
    stage.style.setProperty("--rows", 2);
    board.charts.forEach((m) => {
      const c = cards.get(m.id);
      if (!c) return;
      const p = m.place;
      // En pantalla completa ocupa la rejilla entera: un hijo absoluto de un grid usa su área como caja,
      // así que con su sitio de siempre solo «llenaba» su hueco.
      const full = board.focus === m.id;
      c.el.style.gridColumn = full ? "1 / -1" : p ? `${p[0] + 1} / span ${p[2]}` : "";
      c.el.style.gridRow = full ? "1 / -1" : p ? `${p[1] + 1} / span ${p[3]}` : "";
    });

    // Huecos que deja un tamaño pedido (Python los da en board.free): espacio libre punteado.
    stage.querySelectorAll(".free").forEach((el) => el.remove());
    if (!board.focus && Array.isArray(board.free)) board.free.forEach((f) => {
      const el = document.createElement("div");
      el.className = "free";
      el.style.gridColumn = `${f[0] + 1} / span ${f[2]}`;
      el.style.gridRow = `${f[1] + 1} / span ${f[3]}`;
      stage.appendChild(el);
    });

    // LAST + animación: nuevos -> entran; movidos/redimensionados -> FLIP; el resto, tal cual.
    let k = 0;
    board.charts.forEach((m) => {
      const c = cards.get(m.id);
      if (!c || c.el.hidden) return;
      if (c.fresh) { c.fresh = false; enter(c, m.id, k++); return; }
      const from = first.get(m.id), to = c.el.getBoundingClientRect();
      if (from && moved(from, to)) flip(c, m.id, from, to);
      else if (!c.el.classList.contains("entering")) ensureRenderer(m.id);   // (si está entrando, se dibuja al terminar)
    });
    const dataView = board.layout === "data";
    const back = stage.hidden && !dataView && !hist;
    stage.hidden = dataView || hist;
    // Con 1 gráfico (ocupa todo) o 6 (todos pequeños) no hay otro reparto posible: sin asas de tamaño.
    stage.classList.toggle("no-rz", !Object.values(board.fits || {}).some((f) => f.length > 1));
    $("#datav").hidden = !dataView;
    if (dataView) dv.show(); else dv.hide();
    $("#histv").hidden = !hist;
    if (hist) hv.show(); else hv.hide();
    // Back from another view: the charts fill in again (once the other view is hidden and the sizes are final).
    if (back) cards.forEach((c) => {
      if (c.renderer && !c.el.hidden && !c.el.classList.contains("moving")) c.renderer.replay();
    });
    $("#empty").classList.toggle("show", board.charts.length === 0 && !dataView && !hist);
    document.querySelectorAll("#layout-seg button").forEach((b) => b.classList.toggle("on", b.dataset.layout === board.layout));
    if (board.layout === "grid") $("#layout-seg [data-layout=grid]").classList.remove("nuevo");   // abrir el tablero quita el aviso
    moveSegPill();
  }

  function moveSegPill() {
    const seg = $("#layout-seg"), on = seg.querySelector("button.on");
    if (!on) return;
    seg.style.setProperty("--px", on.offsetLeft + "px");
    seg.style.setProperty("--pw", on.offsetWidth + "px");
    if (!seg.classList.contains("ready")) requestAnimationFrame(() => requestAnimationFrame(() => seg.classList.add("ready")));
  }
  window.addEventListener("resize", moveSegPill);

  async function toggleMax(id) {
    board = (await api().set_focus(board.focus === id ? null : id)).board;
    renderBoard();
  }
  async function setSize(id, size, at) {
    const res = at ? await api().set_size(id, size, at) : await api().set_size(id, size);
    if (res && res.board) { board = res.board; renderBoard(); }
  }
  async function togglePin(id) {
    const m = board.charts.find((c) => c.id === id);
    board = (await api().set_pinned(id, !(m && m.pinned))).board;
    renderBoard();
  }

  async function removeChart(id) {
    board = (await api().remove_chart(id)).board;
    delete payloads[id];
    renderBoard();
  }

  // Changing view slides the page sideways (the old one leaves, the new one comes in from the other side),
  // in the order of the buttons: going right (next view) the page moves to the left.
  const VIEW_EL = { grid: "#stage", tabs: "#histv", data: "#datav" };
  const SLIDE_MS = 380, SLIDE_EASE = "cubic-bezier(.22,.8,.24,1)";
  let slideDone = null;                                      // ends the slide in progress (a new change cuts it short)
  async function setLayout(layout) {
    const from = board.layout;
    const res = await api().set_layout(layout);
    board = res.board;
    if (slideDone) slideDone();
    const order = [...document.querySelectorAll("#layout-seg button")].map((b) => b.dataset.layout);
    const dir = Math.sign(order.indexOf(board.layout) - order.indexOf(from));
    const out = $(VIEW_EL[from] || "#stage"), inc = $(VIEW_EL[board.layout] || "#stage");
    const main = $("#main"), mr = main.getBoundingClientRect(), r = out.getBoundingClientRect();
    renderBoard();
    if (!dir || out === inc || !r.width || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    // The old view stays on screen (absolute, where it was) only while it leaves.
    out.classList.add("slide-out");
    Object.assign(out.style, { left: r.left - mr.left + "px", top: r.top - mr.top + "px", width: r.width + "px", height: r.height + "px" });
    const shift = (r.width + 24) * dir;
    const opts = { duration: SLIDE_MS, easing: SLIDE_EASE };
    const a1 = out.animate([{ transform: "translateX(0)" }, { transform: `translateX(${-shift}px)` }], opts);
    const a2 = inc.animate([{ transform: `translateX(${shift}px)` }, { transform: "translateX(0)" }], opts);
    const emptyEl = $("#empty");
    const a3 = emptyEl.classList.contains("show") ? emptyEl.animate([{ transform: `translateX(${shift}px)` }, { transform: "translateX(0)" }], opts) : null;
    const done = () => {
      if (slideDone !== done) return;
      slideDone = null;
      [a1, a2, a3].forEach((a) => a && a.cancel());
      out.classList.remove("slide-out");
      ["left", "top", "width", "height"].forEach((k) => out.style.removeProperty(k));
    };
    slideDone = done;
    a2.onfinish = done;
  }

  // ------------------------------------------------- preguntar sobre un gráfico / imagen / datos
  let cite = null;
  function setCite(c) {
    cite = c;
    $("#cite").hidden = !c;
    $("#cite-t").textContent = c ? c.title : "";
    if (c) $("#input").focus();
  }
  async function copyImage(id, conCifras) {
    const c = cards.get(id);
    if (!c || !c.renderer) return;
    const res = await api().copy_image(c.renderer.image(!!conCifras));
    if (res && !res.ok) showLlmError(res.error, false);
    else addMsg("sys", "Imagen copiada al portapapeles.");
  }
  async function saveImage(id, title) {
    const c = cards.get(id);
    if (!c || !c.renderer) return;
    const res = await api().save_image(c.renderer.image(), (title || "grafico") + ".png");
    if (res && !res.ok && !res.cancelled) showLlmError(res.error, false);
  }
  function openViewer(title, body, foot) {
    $("#viewer-title").textContent = title;
    const b = $("#viewer-body");
    b.textContent = "";
    b.appendChild(body);
    $("#viewer-foot").textContent = foot || "";
    $("#viewer").showModal();
  }
  async function showChartData(id) {
    const res = await api().get_chart_data(id);
    if (!res.ok) return showLlmError(res.error, false);
    const t = document.createElement("table");
    t.className = "dt";
    const num = res.columns.map((_, j) => res.rows.length > 0 && res.rows.every((r) => r[j] == null || typeof r[j] === "number"));
    const fmt = (v) => (v == null ? "" : typeof v === "number" ? new Intl.NumberFormat("es-ES", { maximumFractionDigits: 4 }).format(v) : String(v));
    const head = t.createTHead().insertRow();
    head.appendChild(document.createElement("th"));
    res.columns.forEach((name, j) => { const th = document.createElement("th"); th.textContent = name; if (num[j]) th.className = "n"; head.appendChild(th); });
    const tb = t.createTBody();
    res.rows.forEach((r, i) => {
      const tr = tb.insertRow();
      const rn = tr.insertCell(); rn.className = "rn"; rn.textContent = i + 1;
      r.forEach((v, j) => { const td = tr.insertCell(); td.textContent = fmt(v); if (num[j]) td.className = "n"; });
    });
    openViewer(res.title, t, res.truncated ? `${nfI.format(res.rows.length)} de ${nfI.format(res.total)} filas` : `${nfI.format(res.total)} filas`);
  }
  async function showChartSpec(id) {
    const res = await api().get_chart_spec(id);
    if (!res.ok) return showLlmError(res.error, false);
    const pre = document.createElement("pre");
    pre.className = "spec";
    pre.textContent = res.json;
    openViewer(res.title, pre, "Especificación del gráfico (JSON)");
  }

  // --------------------------------------------------------------- dataset
  const sug = $("#suggestions");
  // Las propuestas flotan sobre el final del chat: el chat reserva debajo el alto que ocupan, para que el último
  // mensaje siga viéndose entero al bajar del todo.
  function syncSuggestions() {
    const kids = [...sug.children];
    const top = kids.length ? Math.min(...kids.map((k) => k.getBoundingClientRect().top)) : 0;
    const h = kids.length ? Math.max(0, sug.getBoundingClientRect().bottom - top) : 0;
    const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 8;
    log.style.paddingBottom = (h ? 24 + h : 14) + "px";
    if (atEnd) scrollDown();
  }
  new MutationObserver(syncSuggestions).observe(sug, { childList: true });
  new ResizeObserver(syncSuggestions).observe(log);
  const input = $("#input");
  let sugSeq = 0;
  const DEFAULT_PH = "Ask data board …";
  input.placeholder = DEFAULT_PH;
  // Al enviar: fuera propuestas (ya no son del contexto actual) y placeholder neutro hasta que acabe el turno.
  function clearSuggestions() {
    sugSeq++;                       // cancela las que estén en preparación
    sug.textContent = "";
    input.placeholder = DEFAULT_PH;
    input.dataset.hint = "";
  }

  // Es el placeholder de la caja; Tab lo escribe. Sin propuestas (o mientras se responde) vale el texto neutro.
  function fillFromChips() {
    const first = sug.querySelector("button");
    input.placeholder = first ? first.textContent : DEFAULT_PH;
    input.dataset.hint = first ? "1" : "";
    if (first) first.remove();
    autosize();
  }
  function renderChips(list) {
    sug.textContent = "";
    list.forEach((s) => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = s;
      b.onclick = () => { b.remove(); send(s); };
      sug.appendChild(b);
    });
    fillFromChips();
  }

  // Barra superior: el nombre del fichero es el botón (abre el menú de ficheros); a su lado filas y columnas.
  function setDataset(info) {
    dataset = info;
    sug.textContent = "";
    const btn = $("#btn-ds");
    btn.classList.toggle("none", !info);
    const ws = workspaces.find((w) => w.active);
    $("#ds-name").textContent = info ? (ws && ws.name) || info.name : "Abrir CSV";
    btn.title = info ? "Ficheros" : "Abrir CSV (⌘O)";
    $("#ds-meta").textContent = info ? `${nfI.format(info.rows)} filas · ${info.columns.length} col.` : "";
    $("#empty-title").textContent = info ? "Tu tablero está vacío" : "Abre un CSV para empezar";
    $("#empty-hint").textContent = info ? "Pídele un gráfico al modelo en el chat, o prueba una de las propuestas."
                                        : "Arrástralo aquí o elige uno.";
    $("#btn-open").hidden = !!info;
    $("#empty .ic.big").outerHTML = ic(info ? "chart" : "filein", "big");   // sin fichero: hoja con flecha; con fichero: gráfico
    $("#layout-seg [data-layout=data]").disabled = !info;
  }

  // Las propuestas las crea el modelo a partir del perfil del CSV (y de paso lee el prompt: la
  // siguiente petición ya lo tiene en caché). Mientras tanto, orbe de "preparando propuestas".
  // La petición al modelo empieza leyendo el prompt (orbe de leer el CSV) y pasa a "preparando propuestas"
  // en cuanto llega el primer token: las fases las marca Python (get_progress).
  async function showSuggestions(fetch, fallback, isCurrent, first) {
    const my = ++sugSeq;
    const prev = [input.dataset.hint ? input.placeholder : "", ...[...sug.querySelectorAll("button")].map((b) => b.textContent)].filter(Boolean);
    const st = makeStatus(first || PHASES.read, { small: true });
    sug.textContent = "";
    sug.appendChild(st.el);
    const t0 = performance.now();
    const stop = poll((p) => {   // la lectura (prefill) se ve al menos 0,8 s aunque la caché la haga casi instantánea
      if (p.phase && my === sugSeq && (first || p.phase === "read" || performance.now() - t0 > 800)) st.setPhase(p);
    });
    let res;
    try { res = await fetch(); } catch (e) { res = { ok: false }; }
    stop();
    st.stop();
    if (my !== sugSeq || !isCurrent()) return;   // mientras tanto se abrió otro CSV o se pidieron otras propuestas
    renderChips(res.ok ? res.suggestions : fallback.length ? fallback : prev);   // si falla, se quedan las anteriores
  }
  const loadSuggestions = (info) => showSuggestions(() => api().get_suggestions(), info.suggestions, () => dataset === info);
  // Tras cada turno: la siguiente pregunta razonable en el contexto de la conversación.
  const nextSuggestions = () => dataset && !busy && showSuggestions(() => api().next_suggestions(), [], () => !busy, PHASES.suggest);   // tras cada turno: «preparando propuestas»

  // Limpieza: el código propone arreglos, el modelo aprueba y se trabaja con una copia limpia (el original no se toca).
  // Al usuario solo le llega la explicación del modelo, en lenguaje natural.
  async function cleanDataset(info) {
    if (!api().clean_dataset) return info;
    const st = makeStatus(PHASES.clean || PHASES.read, { small: true });   // sobre la caja, como las propuestas
    sug.textContent = "";
    sug.appendChild(st.el);
    let res;
    try { res = await api().clean_dataset(); } catch (e) { res = { ok: false }; }
    st.stop();
    sug.textContent = "";
    if (dataset !== info || !res.ok || !res.changed) return info;
    if (res.message) addMsg("bot", res.message);
    setDataset(res.dataset);
    dv.refresh();   // si la vista «Datos» ya estaba abierta, enseñaba el fichero sin limpiar
    return res.dataset;
  }

  // Estado completo de un CSV (al arrancar, al abrir otro o al volver a uno): tablero, gráficos y conversación.
  // Título del chat = el modelo elegido en Ajustes (vacío = autodetectar).
  function setModelTitle(model, baseUrl) {
    const auto = !model || model === "(autodetectar)";
    const t = $("#chat-title");
    t.textContent = "Chat";   // el modelo queda en el tooltip
    t.title = (auto ? "Se elige el modelo del servidor" : model) + (baseUrl ? "\n" + baseUrl : "") + "\nCámbialo en Ajustes (⌘,)";
  }
  function applyState(st) {
    if (st.phases) PHASES = st.phases;
    if ("model" in st) setModelTitle(st.model, st.base_url);
    workspaces = st.workspaces || [];
    dv.reset();
    hv.reset();
    cards.forEach((c) => { if (c.renderer) c.renderer.dispose(); c.el.remove(); });
    cards.clear();
    pending.clear();
    Object.keys(payloads).forEach((k) => delete payloads[k]);
    Object.assign(payloads, st.payloads || {});
    board = st.board;
    setCite(null);
    renderBoard();
    setDataset(st.dataset);
    renderChat(st.chat);
    if (st.lost && st.lost.length) addMsg("sys", "No se pudieron reconstruir: " + st.lost.map((t) => "«" + t + "»").join(", ") + ".");
  }

  async function openDataset() {
    const pick = await api().pick_file();
    if (pick.ok) await openPath(pick.path);
  }
  async function openPath(path) {
    if (busy) return;
    const t0 = performance.now();
    const st = makeStatus(PHASES.read);
    log.appendChild(st.el);
    scrollDown();
    let res;
    try { res = await api().open_dataset(path); } catch (e) { res = { ok: false, error: { title: "Error interno", detail: String(e) } }; }
    await sleep(Math.max(0, 700 - (performance.now() - t0)));   // que se llegue a ver el orbe
    st.stop();
    if (!res.ok) return showLlmError(res.error, false);
    applyState(res);
    if (res.reopened) loadSuggestions(res.dataset);
    else loadSuggestions(await cleanDataset(res.dataset));
  }

  // ------------------------------------------------- varios CSV: lista en el menú del fichero
  let workspaces = [];
  function fillFileMenu() {
    const menu = $("#ds-menu");
    menu.textContent = "";
    if (workspaces.length) {
      const lab = document.createElement("div");
      lab.className = "label";
      lab.textContent = "Abiertos";
      menu.appendChild(lab);
    }
    workspaces.forEach((w) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "ws";
      b.setAttribute("role", "menuitemradio");
      b.setAttribute("aria-checked", w.active ? "true" : "false");
      b.dataset.a = "ws";
      b.dataset.id = w.id;
      b.title = (w.original || w.name) + "\n" + nfI.format(w.rows || 0) + " filas · " + (w.charts || 0) + (w.charts === 1 ? " gráfico" : " gráficos");
      b.innerHTML = ic("check", "ok" + (w.active ? "" : " no")) + '<span class="nm"></span><span class="cx" title="Cerrar (sigue guardado)">' + ic("x") + "</span>";
      $(".nm", b).textContent = w.name;
      menu.appendChild(b);
    });
    if (workspaces.length) menu.appendChild(document.createElement("hr"));
    const o = document.createElement("button");
    o.type = "button";
    o.dataset.a = "open";
    o.innerHTML = ic("plus") + "Abrir otro CSV…<kbd>⌘O</kbd>";
    menu.appendChild(o);
  }
  async function switchWorkspace(id) {
    if (busy) return;
    const w = workspaces.find((x) => x.id === id);
    if (w && w.active) return;
    const res = await api().switch_workspace(id);
    if (!res.ok) return showLlmError(res.error, false);
    applyState(res);
    if (res.dataset) loadSuggestions(res.dataset);
  }
  // Cerrar sin preguntar: el fichero sigue guardado (con su chat y sus gráficos) y se puede volver a abrir.
  async function closeWorkspace(id) {
    if (busy) return;
    const wasActive = (workspaces.find((x) => x.id === id) || {}).active;
    const res = await api().close_workspace(id);
    if (!res.ok) { closeMenu(); return showLlmError(res.error, false); }
    if (wasActive) {
      closeMenu();
      applyState(res);
      if (res.dataset) loadSuggestions(res.dataset);
    } else {
      workspaces = res.workspaces || [];
      if (workspaces.length) fillFileMenu(); else closeMenu();
    }
  }

  // Guardar la copia limpia donde diga el usuario (⌘S o Archivo > Guardar en el menú de la ventana).
  async function saveDataset() {
    if (!dataset || typeof api().save_dataset !== "function") return;
    let res;
    try { res = await api().save_dataset(); } catch (e) { res = { ok: false, error: { title: "Error interno", detail: String(e) } }; }
    if (res.cancelled) return;
    if (!res.ok) return showLlmError(res.error, false);
    addMsg("sys", "Guardado en " + res.path + ".");
  }


  // ------------------------------------------------- histórico (layout «tabs»): pila de gráficos, el más nuevo primero
  // Python lo guarda con el chat de cada CSV y lo reconstruye sin recalcular. Aquí solo se dibuja; el agente no lo organiza.
  const hv = (() => {
    const list = $("#hv-list"), scroller = $("#hv-scroll"), empty = $("#hv-empty");
    const items = new Map();   // id -> { el, renderer, payload }
    let loaded = false, dirty = true, shown = false, seq = 0, total = 0;
    const fmt = new Intl.DateTimeFormat("es-ES", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) draw(e.target.dataset.id); }),
                                        { root: scroller, rootMargin: "200px" });

    function draw(id) {   // el gráfico se dibuja al acercarse a la vista (el histórico puede tener cientos)
      const it = items.get(id);
      if (it && it.again) {   // already drawn, and the view was opened again: it repeats its animation
        it.again = false;
        return [it.renderer, ...(it.renderers || [])].forEach((r) => r && r.replay());
      }
      if (it && it.vista) return drawVista(it, id);
      if (!it || it.renderer || !it.payload) return;
      const wsId = (workspaces.find((w) => w.active) || {}).id || "";
      it.renderer = makeRenderer($(".plot", it.el), {
        embedded: true, key: wsId + ":h:" + id,
        onError(err) { it.el.classList.add("hv-bad"); $(".hv-err", it.el).textContent = err.title + "\n" + err.detail; },
        onOk() { it.el.classList.remove("hv-bad"); },
        onLegend(its) { renderLegend({ el: it.el }, its); },
      });
      it.renderer.draw(it.payload);
    }
    // Vista de modelo: todos sus gráficos en rejilla (sin descarte). Comparación: candidatos en columnas.
    function drawVista(it, id) {
      if (it.renderers) return;
      const wsId = (workspaces.find((w) => w.active) || {}).id || "";
      it.renderers = [];
      it.el.querySelectorAll(".hv-sub").forEach((sub, j) => {
        const p = it.subs[j];
        if (!p) return;
        const r = makeRenderer($(".plot", sub), {
          embedded: true, key: wsId + ":h:" + id + ":" + j,
          onError(err) { sub.classList.add("hv-bad"); $(".hv-err", sub).textContent = err.title + "\n" + err.detail; },
          onOk() { sub.classList.remove("hv-bad"); },
          onLegend(its) { renderLegend({ el: sub }, its); },
        });
        r.draw(p);
        it.renderers.push(r);
      });
    }
    function subCard(p, extra) {
      const sub = document.createElement("div");
      sub.className = "hv-sub" + (extra ? " " + extra : "") + (p && p.tabla ? " hv-tabla" : "");
      sub.innerHTML = `<div class="card-h"><div class="tt"><div class="t"><span></span></div></div><div class="lg"></div></div>
        <div class="card-b"><div class="plot"></div><div class="hv-err card-err"></div></div>`;
      $(".t span", sub).textContent = p ? p.titulo : "no aplica";
      if (!p) sub.classList.add("hv-empty-sub");
      return sub;
    }
    function makeVista(e) {
      const v = e.vista, el = document.createElement("div");
      el.className = "card hv-card hv-modelo" + (e.stale ? " stale" : "");
      el.dataset.id = e.id;
      el.innerHTML = `<div class="card-h"><div class="tt"><div class="t"><span></span><em class="hv-stale" hidden>desactualizado</em></div><div class="s"></div></div>
        <time class="hv-time"></time></div><p class="hv-frase"></p><div class="hv-grid"></div>`;
      $(".t span", el).textContent = e.title;
      $(".s", el).textContent = e.subtitle || "";
      $(".hv-stale", el).hidden = !e.stale;
      $(".hv-frase", el).textContent = v.estado === "ok" ? (v.frase || "") : ("No se pudo reconstruir: " + (v.motivo || ""));
      if (e.ts) $(".hv-time", el).textContent = fmt.format(new Date(e.ts * 1000));
      const grid = $(".hv-grid", el), subs = [];
      if (v.tipo === "comparacion") {
        const n = (v.columnas || []).length || 1;
        grid.classList.add("hv-cmp"); grid.style.setProperty("--n", n);
        (v.cabecera || []).forEach((p) => { grid.appendChild(subCard(p, "hv-ancho")); subs.push(p); });
        const cab = document.createElement("div"); cab.className = "hv-cols";
        (v.columnas || []).forEach((c) => { const d = document.createElement("div"); d.textContent = c.nombre + " (" + c.id + ")" + (c.id === v.mejor ? " ★" : ""); d.title = c.formula || ""; cab.appendChild(d); });
        grid.appendChild(cab);
        (v.filas || []).forEach((f) => f.celdas.forEach((p) => { grid.appendChild(subCard(p)); subs.push(p); }));
      } else {
        (v.graficos || []).forEach((p) => { grid.appendChild(subCard(p)); subs.push(p); });
      }
      el.addEventListener("click", (ev) => {
        const lg = ev.target.closest(".lg button"), sub = ev.target.closest(".hv-sub");
        const it = items.get(e.id);
        if (!lg || !sub || !it || !it.renderers) return;
        const j = Array.from(el.querySelectorAll(".hv-sub")).indexOf(sub);
        const r = it.renderers[j];
        if (r) { lg.classList.toggle("off"); r.toggleSeries(lg.dataset.name); }
      });
      items.set(e.id, { el, renderers: null, vista: v, subs });
      io.observe(el);
      return el;
    }
    function makeItem(e) {
      if (e.vista) return makeVista(e);
      const el = document.createElement("div");
      el.className = "card hv-card" + (e.stale ? " stale" : "");
      el.dataset.id = e.id;
      el.innerHTML = `<div class="card-h"><div class="tt"><div class="t"><span></span><em class="hv-stale" title="El CSV cambió desde que se hizo este gráfico (p. ej. se limpió). Se ve tal como era." hidden>desactualizado</em></div><div class="s"></div></div>
        <div class="lg"></div><time class="hv-time"></time></div>
        <div class="card-b"><div class="plot"></div><div class="hv-err card-err"></div></div>`;
      $(".t span", el).textContent = e.title;
      $(".s", el).textContent = e.subtitle || "";
      $(".hv-stale", el).hidden = !e.stale;
      if (e.ts) $(".hv-time", el).textContent = fmt.format(new Date(e.ts * 1000));
      el.addEventListener("click", (ev) => {
        const lg = ev.target.closest(".lg button");
        const it = items.get(e.id);
        if (lg && it && it.renderer) { lg.classList.toggle("off"); it.renderer.toggleSeries(lg.dataset.name); }
      });
      const it = { el, renderer: null, payload: e.payload };
      if (!e.payload) { el.classList.add("hv-bad"); $(".hv-err", el).textContent = "No se pudo reconstruir este gráfico."; }
      items.set(e.id, it);
      io.observe(el);
      return el;
    }
    function sync() { total = items.size; empty.hidden = total > 0; }
    function clear() {
      items.forEach((it) => { io.unobserve(it.el); if (it.renderer) it.renderer.dispose(); (it.renderers || []).forEach((r) => r.dispose()); it.el.remove(); });
      items.clear();
      sync();
    }
    async function load() {
      const my = ++seq;
      let res;
      try { res = await api().get_historial(); } catch (e) { return; }
      if (my !== seq || !res || !res.ok) return;
      clear();
      (res.items || []).forEach((e) => list.appendChild(makeItem(e)));   // ya viene del más nuevo al más viejo
      loaded = true; dirty = false;
      sync();
      if (shown) renderBoard();
    }
    return {
      count: () => total,
      show() {
        const back = !shown;
        shown = true;
        if (dirty || !loaded) return load();
        if (!back) return;
        // The ones on screen repeat their animation now; the rest, when scrolling brings them near (io).
        const view = scroller.getBoundingClientRect();
        items.forEach((it, id) => {
          it.again = !!(it.renderer || it.renderers);
          const r = it.el.getBoundingClientRect();
          if (it.again && r.bottom > view.top && r.top < view.bottom) draw(id);
        });
      },
      hide() { shown = false; },
      reset() { seq++; loaded = false; dirty = true; clear(); },
      // gráficos nuevos de un turno (del más viejo al más nuevo en la lista del turno): se apilan arriba
      add(news) {
        if (!news || !news.length) return;
        if (!loaded) { dirty = true; return; }
        news.slice().reverse().forEach((e) => { if (!items.has(e.id)) list.prepend(makeItem(e)); });
        sync();
        if (shown) scroller.scrollTo({ top: 0, behavior: "smooth" });
      },
    };
  })();
  // ------------------------------------------------- vista «Datos»: la tabla del CSV, a páginas de 200 filas
  // Sobre la copia limpia marca qué cambió: cabecera azul = columna editada, verde = nueva (fórmula), naranja =
  // columna quitada (al final, con sus valores); celdas azules = valor cambiado (el de antes al pasar el ratón);
  // «Filas quitadas» las intercala en naranja en su sitio (solo sin orden ni búsqueda).
  const dv = (() => {
    const PAGE = 200;
    const fresh = () => ({ sort: null, desc: false, search: "", original: false, quitadas: false });
    let st = fresh(), loaded = 0, total = 0, loading = false, seq = 0, cols = null, chg = null, active = false;
    const tbl = $("#dv-table"), scroller = $("#dv-scroll");
    const nf = new Intl.NumberFormat("es-ES", { maximumFractionDigits: 6 });
    const isNum = (k) => /^(int|float|num|number|decimal|integer)/i.test(k || "");
    const KIND = { int: "entero", integer: "entero", float: "decimal", number: "número", numeric: "número", date: "fecha", datetime: "fecha y hora",
                   bool: "sí/no", boolean: "sí/no", text: "texto", str: "texto", string: "texto", category: "categoría", categorical: "categoría" };
    const TIPO = { editada: "Columna editada", nueva: "Columna nueva" };
    const fmt = (v) => typeof v === "number" ? nf.format(v) : String(v);
    function th(name, kindText, cls, tip) {
      const h = document.createElement("th");
      if (cls) h.className = cls;
      const nm = document.createElement("span"); nm.textContent = name;
      h.appendChild(nm);
      h.title = tip;
      return [h, () => { const k = document.createElement("span"); k.className = "k"; k.textContent = kindText; h.appendChild(k); }];
    }
    function head() {
      const h = tbl.createTHead();
      h.textContent = "";
      const tr = h.insertRow();
      const rn = document.createElement("th"); rn.className = "rn"; tr.appendChild(rn);
      const mk = (chg && chg.columnas) || {};
      cols.forEach((c) => {
        const m = mk[c.name];
        const cls = [isNum(c.kind) ? "n" : "", m ? "ch-" + m.tipo : ""].filter(Boolean).join(" ");
        const tip = (m ? TIPO[m.tipo] + ":\n· " + m.detalle.join("\n· ") + "\n\n" : "") + "Ordenar por «" + c.name + "»";
        const [cell, kind] = th(c.name, "", cls, tip);
        cell.dataset.col = c.name;
        if (st.sort === c.name) cell.insertAdjacentHTML("beforeend", ic(st.desc ? "chevd" : "chevu", "so"));
        kind();
        cell.lastChild.textContent = (m && m.formato ? "→ " : "") + (KIND[(c.kind || "").toLowerCase()] || c.kind || "");
        tr.appendChild(cell);
      });
      ((chg && chg.eliminadas) || []).forEach((g) => {
        const [cell, kind] = th(g.name, "", "ch-quitada", "Columna quitada:\n· " + g.detalle.join("\n· "));
        kind();
        cell.lastChild.textContent = "quitada";
        tr.appendChild(cell);
      });
      legend();
    }
    function legend() {
      const lg = $("#dv-legend");
      const kinds = new Set(Object.values((chg && chg.columnas) || {}).map((m) => m.tipo));
      if ((chg && chg.celdas && chg.celdas.length) || Object.values((chg && chg.columnas) || {}).some((m) => m.celdas)) kinds.add("editada");
      if (chg && chg.eliminadas && chg.eliminadas.length) kinds.add("quitada");
      if (chg && chg.n_quitadas) kinds.add("quitada");
      const LBL = { editada: "Editada", quitada: "Quitada" };
      lg.textContent = "";
      ["editada", "quitada"].filter((k) => kinds.has(k)).forEach((k) => {
        const s = document.createElement("span"); s.className = "lg ch-" + k; s.textContent = LBL[k]; lg.appendChild(s);
      });
      lg.hidden = !kinds.size || st.original;
      const b = $("#dv-gone");
      const n = (chg && chg.n_quitadas) || 0;
      b.hidden = !n || st.original;
      b.classList.toggle("on", st.quitadas);
      b.textContent = "Filas quitadas · " + nfI.format(n);
      const blocked = !!(st.sort || st.search);
      b.disabled = blocked;
      b.title = blocked ? "Quita el orden y la búsqueda para ver las filas quitadas en su sitio"
                        : (st.quitadas ? "Ocultar" : "Mostrar") + " las filas que quitó la limpieza, en su sitio del fichero";
    }
    function rows(res) {
      const tb = tbl.tBodies[0] || tbl.createTBody();
      const num = cols.map((c) => isNum(c.kind));
      const ch = res.cambios || {};
      const fresh = cols.map((c) => ((ch.columnas || {})[c.name] || {}).tipo === "nueva");   // columna nueva: entera en verde
      const marks = new Map((ch.celdas || []).map(([i, j, a]) => [i + ":" + j, a]));
      const gone = new Map((ch.filas || []).map((f) => [f.i, f.motivo]));
      const ghosts = ch.eliminadas || [];
      const frag = document.createDocumentFragment();
      res.rows.forEach((r, i) => {
        const tr = document.createElement("tr");
        const why = gone.get(i);
        if (why) { tr.className = "ch-quitada"; tr.title = "Fila quitada: " + why; }
        const rn = tr.insertCell(); rn.className = "rn"; rn.textContent = nfI.format(res.row_numbers[i]);
        r.forEach((v, j) => {
          const td = tr.insertCell();
          const before = marks.get(i + ":" + j);
          const cls = [];
          if (v == null || v === "") { cls.push("nul"); td.textContent = "—"; } else td.textContent = fmt(v);
          if (num[j] || typeof v === "number") cls.push("n");
          if (fresh[j]) cls.push("ch-nueva");
          if (before !== undefined) { cls.push("ch-cel"); td.title = "Antes: " + (before == null || before === "" ? "(vacío)" : "«" + before + "»"); }
          td.className = cls.join(" ");
        });
        ghosts.forEach((g) => {
          const td = tr.insertCell(); const v = (g.values || [])[i];
          td.className = "ch-quitada" + (v == null || v === "" ? " nul" : "");
          td.textContent = v == null || v === "" ? "—" : String(v);
        });
        frag.appendChild(tr);
      });
      tb.appendChild(frag);
    }
    function foot(res) {
      const shown = Math.min(loaded, total);
      $("#dv-foot").textContent = (st.search ? `${nfI.format(total)} de ${nfI.format(res.n_rows)} filas coinciden` : `${nfI.format(total)} filas`) +
        ` · ${cols.length} columnas` + (shown < total ? ` · ${nfI.format(shown)} cargadas` : "") +
        (res.original ? " · fichero original" : res.cleaned ? " · copia limpia" : "") +
        (res.cambios && res.cambios.intercaladas ? ` · ${nfI.format(res.cambios.n_quitadas)} quitadas a la vista` : "");
    }
    async function load(reset) {
      if (loading && !reset) return;
      const my = ++seq;
      loading = true;
      const off = reset ? 0 : loaded;
      let res;
      try { res = await api().get_rows(off, PAGE, st.sort, st.desc, st.search || null, st.original, st.quitadas); }
      catch (e) { res = { ok: false, error: { title: "Error interno", detail: String(e) } }; }
      if (my !== seq) return;
      loading = false;
      if (!res.ok) { $("#dv-foot").textContent = res.error.title + ": " + res.error.detail; return; }
      if (reset) { tbl.textContent = ""; cols = res.columns; chg = res.cambios || null; head(); loaded = 0; scroller.scrollTop = 0; }
      $("#dv-src").hidden = !res.cleaned;
      document.querySelectorAll("#dv-src button").forEach((b) => b.classList.toggle("on", (b.dataset.src === "orig") === !!res.original));
      total = res.total;
      rows(res);
      loaded += res.rows.length;
      foot(res);
      if (loaded < total && scroller.scrollHeight <= scroller.clientHeight + 40) load(false);   // ventana alta: se llena
    }
    scroller.addEventListener("scroll", () => {
      if (active && !loading && loaded < total && scroller.scrollTop + scroller.clientHeight > scroller.scrollHeight - 400) load(false);
    });
    // Clic en la cabecera: ascendente → descendente → sin orden.
    tbl.addEventListener("click", (ev) => {
      const th = ev.target.closest("th[data-col]");
      if (!th) return;
      const c = th.dataset.col;
      if (st.sort !== c) { st.sort = c; st.desc = false; } else if (!st.desc) st.desc = true; else { st.sort = null; st.desc = false; }
      load(true);
    });
    let qT = 0;
    $("#dv-q").addEventListener("input", (ev) => { clearTimeout(qT); qT = setTimeout(() => { st.search = ev.target.value.trim(); load(true); }, 220); });
    $("#dv-src").addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-src]");
      if (!b) return;
      const orig = b.dataset.src === "orig";
      if (orig !== st.original) { st.original = orig; load(true); }
    });
    $("#dv-gone").addEventListener("click", () => { st.quitadas = !st.quitadas; load(true); });
    function reset() {
      st = fresh(); cols = chg = null; loaded = total = 0; seq++; loading = false;
      tbl.textContent = ""; $("#dv-q").value = ""; $("#dv-foot").textContent = "";
      $("#dv-legend").hidden = $("#dv-gone").hidden = true;
    }
    return {
      show() { if (!active) { active = true; if (!cols) load(true); } },
      hide() { active = false; },
      reset() { reset(); active = false; },
      // El dataset cambió (limpieza terminada, columnas nuevas): se vuelve a pedir, conservando orden y búsqueda.
      refresh() {
        const keep = { sort: st.sort, desc: st.desc, search: st.search, quitadas: st.quitadas };
        cols = null; seq++; loading = false;
        st = Object.assign(fresh(), keep, { sort: null });   // la columna del orden puede haber cambiado de nombre
        if (active) load(true);
      },
    };
  })();

  // ------------------------------------------------- tamaño arrastrando los bordes de la tarjeta
  // Asas en los cuatro bordes y las cuatro esquinas. Se agarra un borde y el opuesto se queda quieto: el de arriba
  // hace crecer hacia arriba, el izquierdo hacia la izquierda. La silueta salta a los tamaños de board.py (anchos
  // 2, 3, 4 o 6 columnas × 1 o 2 filas) que caben de verdad con los demás gráficos (board.fits, calculado en
  // Python) y enseña su nombre; al soltar se pide ese tamaño y el sitio de la silueta (at = [columna, fila]).
  // Tamaño más cercano a lo que marca el puntero (en columnas/filas, con decimales), entre los permitidos.
  // by: "cols" (borde lateral: manda el ancho; el alto se mantiene si se puede), "rows" (borde superior o inferior:
  // manda el alto) o "both" (esquina: lo más cercano en las dos medidas, proporcional a la rejilla).
  function nearestSize(cols, rows, allowed, by) {
    let best = null, bd = Infinity;
    allowed.forEach((k) => {
      const [w, h] = SIZES[k];
      const dc = Math.abs(w - cols) / 6, dr = Math.abs(h - rows) / 2;
      const d = by === "cols" ? Math.round(dc * 6) * 100 + dr : by === "rows" ? Math.round(dr * 2) * 100 + dc : dc + dr;
      if (d < bd - 1e-9) { bd = d; best = k; }
    });
    return best;
  }
  function startResize(ev, id, edge) {
    if (ev.button !== 0 || board.layout !== "grid" || board.focus) return;
    ev.preventDefault();
    ev.stopPropagation();
    const c = cards.get(id), stage = $("#stage");
    const sr = stage.getBoundingClientRect(), r = c.el.getBoundingClientRect();
    const gap = parseFloat(getComputedStyle(stage).columnGap) || 12;
    const colW = (sr.width - gap * 5) / 6, rowH = (sr.height - gap) / 2;
    const cur = board.charts.find((m) => m.id === id) || {};
    const p = cur.place || [0, 0, 3, 1];
    const fits = board.fits && board.fits[id];
    const allowed = fits && fits.length ? fits : Object.keys(SIZE_NAME);
    const right = p[0] + p[2], bottom = p[1] + p[3];          // bordes (en celdas) que se quedan quietos
    const hasE = edge.includes("e"), hasW = edge.includes("w"), hasN = edge.includes("n"), hasS = edge.includes("s");
    let size = null, at = null, movedPx = false;
    const x0 = ev.clientX, y0 = ev.clientY;
    const ghost = document.createElement("div");
    ghost.id = "rz-ghost";
    ghost.innerHTML = "<span></span>";
    stage.appendChild(ghost);
    c.el.classList.add("resizing");
    document.body.style.cursor = getComputedStyle(ev.target).cursor;
    document.body.classList.add("rz-drag");
    const draw = () => {
      let col, row, w, h, label;
      if (size) {
        [w, h] = SIZES[size];
        // Si se arrastra arriba/abajo y el ancho tiene que cambiar (no cabe igual), se queda centrado donde estaba.
        col = hasW ? right - w : hasE ? p[0] : Math.round(p[0] + (p[2] - w) / 2);
        row = hasN ? bottom - h : p[1];
        col = Math.max(0, Math.min(6 - w, col));
        row = Math.max(0, Math.min(2 - h, row));
        at = [col, row];
        label = SIZE_NAME[size];
      } else {
        [col, row, w, h] = p;
        label = cur.size ? SIZE_NAME[cur.size] || "" : "Auto";
      }
      box(ghost, [col, row, w, h]);
      $("span", ghost).textContent = label;
      if (size) preview();
    };
    // El tablero está siempre lleno: al cambiar un tamaño se recolocan también los demás. Python calcula cómo
    // quedaría (preview_size, sin cambiar nada) y se dibuja la silueta de cada uno.
    const box = (el, q) => Object.assign(el.style, { left: q[0] * (colW + gap) + "px", top: q[1] * (rowH + gap) + "px",
      width: q[2] * colW + (q[2] - 1) * gap + "px", height: q[3] * rowH + (q[3] - 1) * gap + "px" });
    const others = new Map();
    let ticket = 0;
    const preview = async () => {
      if (!api().preview_size) return;
      const mine = ++ticket;
      const res = await api().preview_size(id, size, at);
      if (mine !== ticket || !res || !res.places || !ghost.isConnected) return;
      Object.entries(res.places).forEach(([cid, q]) => {
        if (cid === id) { box(ghost, q); return; }
        let o = others.get(cid);
        if (!o) { o = document.createElement("div"); o.className = "rz-other"; stage.appendChild(o); others.set(cid, o); }
        box(o, q);
      });
    };
    draw();
    const move = (e) => {
      if (!movedPx && Math.abs(e.clientX - x0) + Math.abs(e.clientY - y0) < 4) return;
      movedPx = true;
      // Ancho/alto que marca el puntero, medido desde el borde que NO se mueve (en celdas, con decimales).
      let cols = p[2], rows = p[3];
      if (hasE) cols = (e.clientX - r.left + gap) / (colW + gap);
      if (hasW) cols = (r.right - e.clientX + gap) / (colW + gap);
      if (hasS) rows = (e.clientY - r.top + gap) / (rowH + gap);
      if (hasN) rows = (r.bottom - e.clientY + gap) / (rowH + gap);
      // Llegar al borde del tablero = «todo lo que se pueda»: si por ese lado no queda sitio para el siguiente
      // tamaño (p. ej. un 4×2 en el centro, con 1 columna libre a cada lado), la silueta crece también hacia el
      // otro lado; el sitio lo corrige draw() desplazándola.
      if (hasW && p[0] > 0 && e.clientX <= sr.left + colW / 2) cols = 6;
      if (hasE && right < 6 && e.clientX >= sr.right - colW / 2) cols = 6;
      if (hasN && p[1] > 0 && e.clientY <= sr.top + rowH / 3) rows = 2;
      if (hasS && bottom < 2 && e.clientY >= sr.bottom - rowH / 3) rows = 2;
      // Un borde lateral cambia el ancho y uno horizontal el alto: la otra medida solo cambia si con ella
      // tal cual no cabe (p. ej. con 4 gráficos, 3×2 no cabe pero 2×2 sí; 6×2 sería pantalla completa).
      const n = nearestSize(cols, rows, allowed, (hasE || hasW) && (hasN || hasS) ? "both" : hasE || hasW ? "cols" : "rows");
      if (n !== size) { size = n; draw(); }
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      document.body.style.cursor = "";
      document.body.classList.remove("rz-drag");
      ghost.remove();
      ticket++;
      others.forEach((o) => o.remove());
      c.el.classList.remove("resizing");
      if (!movedPx || !size) return;
      const same = size === cur.size && at && at[0] === p[0] && at[1] === p[1] && SIZES[size][0] === p[2] && SIZES[size][1] === p[3];
      if (!same) setSize(id, size, at);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  }

  // ------------------------------------------------- chat: ancho (300–600 px) y plegar
  let chatOpen = true;
  function setChatWidth(w) {
    w = Math.round(Math.max(300, Math.min(600, w, window.innerWidth - 420)));
    document.documentElement.style.setProperty("--chat-w", w + "px");
    try { localStorage.setItem("chatW", String(w)); } catch (e) { /* sin almacenamiento */ }
  }
  function setChatOpen(open) {
    chatOpen = open;
    $("#app").classList.toggle("chat-off", !open);
    $("#btn-chat-open").hidden = open;
    try { localStorage.setItem("chatOff", open ? "0" : "1"); } catch (e) { /* idem */ }
    if (open) setTimeout(() => $("#input").focus(), 240);
  }
  function restoreChat() {
    let w = 400, off = false;
    try { w = Number(localStorage.getItem("chatW")) || 400; off = localStorage.getItem("chatOff") === "1"; } catch (e) { /* idem */ }
    $("#app").classList.add("resizing");
    setChatWidth(w);
    if (off) setChatOpen(false);
    requestAnimationFrame(() => requestAnimationFrame(() => $("#app").classList.remove("resizing")));
  }

  // --------------------------------------------------------------- ajustes
  const dlg = $("#settings");
  async function openSettings() {
    const s = await api().get_settings();
    const f = $("#settings-form");
    for (const k of Object.keys(s)) {
      const input = f.elements[k];
      if (!input) continue;
      if (input.type === "checkbox") input.checked = !!s[k]; else input.value = s[k];
    }
    $("#test-result").textContent = "";
    $("#test-result").className = "small";
    dlg.showModal();
  }
  function formData() {
    const f = $("#settings-form"), out = {};
    for (const el of f.elements) {
      if (!el.name) continue;
      out[el.name] = el.type === "checkbox" ? el.checked : el.type === "number" ? Number(el.value) : el.value;
    }
    return out;
  }
  async function testConnection() {
    const box = $("#test-result");
    box.className = "small";
    box.textContent = "Probando…";
    const res = await api().test_connection(formData());
    if (!res.ok) { box.className = "small bad"; box.textContent = "✗ " + res.error.title + "\n" + res.error.detail; return; }
    box.className = "small ok";
    box.textContent = `✓ Conectado en ${secs(res.seconds)} · ${res.models.length} modelo(s): ${res.models.slice(0, 8).join(", ")}`;
    $("#model-list").innerHTML = res.models.map((m) => `<option value="${m.replace(/"/g, "&quot;")}">`).join("");
  }

  // ------------------------------------------------------------------ init
  function wire() {
    $("#btn-open").onclick = openDataset;
    $("#btn-ds").onclick = (ev) => {
      const menu = $("#ds-menu"), btn = ev.currentTarget;
      if (!dataset && !workspaces.length) return openDataset();
      if (openMenu && openMenu.el === menu) return closeMenu();
      fillFileMenu();
      showMenu(menu, btn, null, false);
      api().list_workspaces().then((r) => { if (r && r.open && openMenu && openMenu.el === menu) { workspaces = r.open; fillFileMenu(); } }).catch(() => {});
    };
    $("#ds-menu").addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-a]");
      if (!b) return;
      ev.stopPropagation();
      const x = ev.target.closest(".cx");
      if (b.dataset.a === "ws" && x) return closeWorkspace(b.dataset.id);
      closeMenu();
      if (b.dataset.a === "open") openDataset();
      else if (b.dataset.a === "ws") switchWorkspace(b.dataset.id);
    });
    document.addEventListener("pointerdown", (ev) => {
      if (openMenu && !openMenu.el.contains(ev.target) && !openMenu.btn.contains(ev.target)) closeMenu();
    });
    $("#btn-settings").onclick = openSettings;
    $("#btn-new").onclick = async () => {
      if (busy || !dataset) return;
      const res = await api().new_conversation();
      if (!res.ok) return showLlmError(res.error, false);
      setCite(null);
      renderChat(res.chat);
      if (res.board) { board = res.board; renderBoard(); }
      addMsg("sys", res.kept ? "Conversación nueva. Tablero limpio (los gráficos fijados se quedan)."
                             : "Conversación nueva. Tablero limpio.");
      loadSuggestions(dataset);
    };
    $("#cite-x").onclick = () => setCite(null);
    $("#viewer-x").onclick = () => $("#viewer").close();
    // Arrastrar un CSV: el aviso se ve mientras se arrastra; Python recoge la ruta y avisa con «databoard:drop».
    let dragDepth = 0;
    const hasFiles = (ev) => ev.dataTransfer && [...(ev.dataTransfer.types || [])].includes("Files");
    window.addEventListener("dragenter", (ev) => { if (hasFiles(ev)) { dragDepth++; $("#drop").hidden = false; } });
    window.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $("#drop").hidden = true; });
    window.addEventListener("dragover", (ev) => { if (hasFiles(ev)) ev.preventDefault(); });
    window.addEventListener("drop", (ev) => { ev.preventDefault(); dragDepth = 0; $("#drop").hidden = true; });
    // Menú nativo de la ventana (Archivo > Abrir… / Guardar…): Python avisa con «databoard:menu».
    window.addEventListener("databoard:menu", (ev) => {
      const a = (ev.detail || {}).action;
      if (a === "open") openDataset(); else if (a === "save") saveDataset();
    });
    window.addEventListener("databoard:drop", (ev) => {
      dragDepth = 0;
      $("#drop").hidden = true;
      const d = ev.detail || {};
      const warn = () => { if (d.rejected && d.rejected.length) addMsg("sys", "No es un fichero de datos: " + d.rejected.join(", ") + "."); };
      if (d.paths && d.paths.length) openPath(d.paths[0]).then(warn); else warn();
    });
    $("#btn-test").onclick = testConnection;
    $("#btn-settings-cancel").onclick = () => dlg.close();
    $("#settings-form").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const res = await api().save_settings(formData());
      dlg.close();
      if (res.ok) { const st = await api().get_state(); setModelTitle(st.model, st.base_url); }
    });
    document.querySelectorAll("#layout-seg button").forEach((b) => (b.onclick = () => setLayout(b.dataset.layout)));
    $("#composer").addEventListener("submit", (ev) => { ev.preventDefault(); if (busy) stopReply(); else send($("#input").value); });
    $("#input").addEventListener("keydown", (ev) => {
      if (ev.key === "Tab" && !ev.shiftKey && !$("#input").value && $("#input").dataset.hint) {
        ev.preventDefault();
        $("#input").value = $("#input").placeholder; $("#input").placeholder = DEFAULT_PH; $("#input").dataset.hint = ""; autosize();
        return;
      }
      if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); send($("#input").value); }
    });
    $("#input").addEventListener("input", autosize);
    $("#composer .box").addEventListener("mousedown", (ev) => { if (ev.target === ev.currentTarget) { ev.preventDefault(); $("#input").focus(); } });
    $("#btn-chat-close").onclick = () => setChatOpen(false);
    $("#btn-chat-open").onclick = () => setChatOpen(true);
    // Atajos: Esc cierra menús y sale de pantalla completa; ⌘O abrir, ⌘K escribir, ⌘1…6 pantalla completa, ⌘, ajustes.
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (openMenu) { const b = openMenu.btn; closeMenu(); b.focus(); return; }
        if (board.focus && !document.querySelector("dialog[open]")) toggleMax(board.focus);
        return;
      }
      const mod = ev.metaKey || ev.ctrlKey;
      if (!mod || ev.altKey || document.querySelector("dialog[open]")) return;
      const k = ev.key.toLowerCase();
      if (k === "o") { ev.preventDefault(); openDataset(); }
      else if (k === "s") { ev.preventDefault(); saveDataset(); }
      else if (k === "\\") { ev.preventDefault(); setChatOpen(!chatOpen); }
      else if (k === "k") { ev.preventDefault(); const t = $("#input"); if (!t.disabled) t.focus(); }
      else if (k === ",") { ev.preventDefault(); openSettings(); }
      else if (/^[1-6]$/.test(k)) {
        const ids = board.charts.map((c) => c.id).filter((id) => !pending.has(id));
        const id = ids[Number(k) - 1];
        if (id) { ev.preventDefault(); toggleMax(id); }
      }
    });

    // separador arrastrable entre tablero y chat
    // Ancho del chat: 400 px de partida, entre 300 y 600 (y siempre dejando sitio al tablero). Se recuerda.
    const sp = $("#splitter");
    sp.addEventListener("pointerdown", (ev) => {
      sp.setPointerCapture(ev.pointerId);
      sp.classList.add("drag");
      $("#app").classList.add("resizing");
      const move = (e) => setChatWidth(window.innerWidth - e.clientX);
      const up = () => {
        sp.classList.remove("drag"); $("#app").classList.remove("resizing");
        sp.removeEventListener("pointermove", move); sp.removeEventListener("pointerup", up);
      };
      sp.addEventListener("pointermove", move);
      sp.addEventListener("pointerup", up);
    });
  }

  async function init() {
    wire();
    restoreChat();
    const st = await api().get_state();
    applyState(st);
    if (st.mock) addMsg("sys", "Modo demo: las respuestas son simuladas (sin modelo). Sirve para probar la interfaz.");
    if (st.dataset) {
      if (st.chat && st.chat.length) loadSuggestions(st.dataset);
      else cleanDataset(st.dataset).then(loadSuggestions);
    }
    $("#input").focus();
  }

  if (window.pywebview && window.pywebview.api) init();
  else window.addEventListener("pywebviewready", init);
})();

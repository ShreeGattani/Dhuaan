/* Dhuaan front end: plain JavaScript, Leaflet for the map, Chart.js for charts. */
(() => {
  "use strict";

  const API = (window.DHUAAN_CONFIG && window.DHUAAN_CONFIG.API_BASE || "").replace(/\/$/, "");
  const dataUrl = (p) => (API ? `${API}/data/${p}` : `data/${p}`);
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  const BANDS = [
    [30, "Good", "--aqi-good", false], [60, "Satisfactory", "--aqi-sat", true],
    [90, "Moderate", "--aqi-mod", true], [120, "Poor", "--aqi-poor", true],
    [250, "Very poor", "--aqi-vpoor", false], [Infinity, "Severe", "--aqi-severe", false],
  ];
  const band = (v) => BANDS.find((b) => v <= b[0]);
  const chip = (v) => {
    if (v == null) return "";
    const b = band(v);
    return `<span class="chip${b[3] ? " light" : ""}" style="background:${css(b[2])}">${b[1]}</span>`;
  };
  // India's AQI (CPCB) for a 24 h mean PM2.5: straight lines between these points, 500 at most.
  const AQI_POINTS = [[0, 0], [30, 50], [60, 100], [90, 200], [120, 300], [250, 400], [380, 500]];
  const aqi = (v) => {
    if (v >= 380) return 500;
    const i = AQI_POINTS.findIndex(([pm]) => v <= pm) || 1;
    const [[p0, a0], [p1, a1]] = [AQI_POINTS[i - 1], AQI_POINTS[i]];
    const x = Math.round(a0 + ((v - p0) * (a1 - a0)) / (p1 - p0));
    return v > p0 && a0 ? Math.max(x, a0 + 1) : x; // keep it in the same category as the PM2.5 label
  };
  const fmt = (v, d = 0) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
  const niceDate = (iso, opts = { day: "numeric", month: "long", year: "numeric" }) =>
    new Date(iso + "T00:00:00").toLocaleDateString("en-IN", opts);

  async function getJSON(path) {
    const r = await fetch(dataUrl(path));
    if (!r.ok) throw new Error(`${path}: ${r.status}`);
    return r.json();
  }

  const state = { view: "forecast", city: "delhi", meta: null, series: null, validation: null,
                  latest: null, dayIndex: 0, day: null, playing: null, charts: {} };

  // ---------------- map ----------------
  const map = L.map("map", { zoomControl: true, preferCanvas: true, attributionControl: true })
    .setView([29.6, 76.6], 6);
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 10, minZoom: 5, className: "basemap",
  }).addTo(map);
  const layers = {
    trails: L.layerGroup().addTo(map),
    fires: L.layerGroup().addTo(map),
    path: L.layerGroup().addTo(map),
    cities: L.layerGroup().addTo(map),
  };

  function drawFires(fires, highlight = null) {
    layers.fires.clearLayers();
    const ember = css("--ember");
    for (const [lat, lon, frp] of fires || []) {
      L.circleMarker([lat, lon], {
        radius: Math.min(2 + Math.sqrt(frp) * 0.45, 6), stroke: false,
        fillColor: ember, fillOpacity: highlight ? 0.25 : 0.65, interactive: false,
      }).addTo(layers.fires);
    }
    for (const f of highlight || []) {
      L.circleMarker([f.lat, f.lon], { radius: 6, color: "#fff", weight: 1.5, fillColor: ember, fillOpacity: 1 })
        .bindTooltip(`Fire, ${fmt(f.frp)} MW. The air passed about ${f.hours_back} h before reaching the city.`)
        .addTo(layers.fires);
    }
  }

  function drawTrails(trails) {
    layers.trails.clearLayers();
    for (const t of trails || []) {
      L.polyline(t, { color: css("--sepia"), weight: 3, opacity: 0.45, lineCap: "round", interactive: false })
        .addTo(layers.trails);
      const end = t[t.length - 1];
      L.circleMarker(end, { radius: 2.5, stroke: false, fillColor: css("--sepia"), fillOpacity: 0.7, interactive: false })
        .addTo(layers.trails);
    }
  }

  function drawPath(trace) {
    layers.path.clearLayers();
    if (!trace || !trace.path || trace.path.length < 2) return;
    const indigo = css("--indigo");
    L.polyline(trace.path, { color: indigo, weight: 3, dashArray: "6 6" }).addTo(layers.path);
    [24, 48, 72].forEach((h) => {
      const p = trace.path[h];
      if (!p) return;
      L.circleMarker(p, { radius: 4, color: indigo, weight: 2, fillColor: "#fff", fillOpacity: 1 })
        .bindTooltip(`${h} h earlier`, { permanent: true, direction: "right", className: "city-label" })
        .addTo(layers.path);
    });
  }

  // Delhi NCR cities sit close together: spread their labels so all stay readable.
  const LABEL_SIDE = { delhi: ["left", [-8, 0]], ghaziabad: ["top", [0, -8]], gurugram: ["bottom", [0, 8]] };

  function drawCities(values) {
    layers.cities.clearLayers();
    for (const [key, c] of Object.entries(state.meta.cities)) {
      const v = values ? values[key] : null;
      const b = v != null ? band(v) : null;
      const m = L.circleMarker([c.lat, c.lon], {
        radius: key === state.city ? 10 : 7, color: key === state.city ? css("--indigo") : "#fff",
        weight: key === state.city ? 3 : 2, fillColor: b ? css(b[2]) : "#999", fillOpacity: 1,
      }).addTo(layers.cities);
      m.bindTooltip(`${c.name}${v != null ? ` ${fmt(v)}` : ""}`, { permanent: true,
        direction: (LABEL_SIDE[key] || ["right"])[0], offset: (LABEL_SIDE[key] || [0, [8, 0]])[1], className: "city-label" });
      m.on("click", () => setCity(key));
    }
  }

  function legend(items) {
    $("legend").innerHTML = items.map(([cls, text]) => `<div><i class="${cls}"></i>${text}</div>`).join("");
  }

  // ---------------- charts ----------------
  Chart.defaults.font.family = css("--body");
  Chart.defaults.color = css("--muted");
  Chart.defaults.plugins.legend.labels.boxWidth = 12;

  const cursorPlugin = {
    id: "cursor",
    afterDraw(chart, _args, opts) {
      if (opts.index == null) return;
      const x = chart.scales.x.getPixelForValue(opts.index);
      const { top, bottom } = chart.chartArea;
      const ctx = chart.ctx;
      ctx.save();
      ctx.strokeStyle = css("--indigo");
      ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
      ctx.restore();
    },
  };
  Chart.register(cursorPlugin);

  function chart(id, config) {
    if (state.charts[id]) state.charts[id].destroy();
    state.charts[id] = new Chart($(id), config);
    return state.charts[id];
  }

  function waterfall(id, expl, opts = {}) {
    if (!expl) { chart(id, { type: "bar", data: { labels: [], datasets: [] } }); return; }
    const groups = expl.groups.filter((g) => Math.abs(g.contribution) >= 0.5).slice(0, opts.max || 7);
    const labels = ["Today's level", ...groups.map((g) => g.group), "Forecast"];
    const bars = [];
    let run = expl.base_value;
    bars.push([0, run]);
    for (const g of groups) { bars.push([run, run + g.contribution]); run += g.contribution; }
    bars.push([0, expl.prediction]);
    const colors = bars.map((_, i) => (i === 0 || i === bars.length - 1) ? css("--indigo")
      : groups[i - 1].contribution > 0 ? css("--worse") : css("--better"));
    chart(id, {
      type: "bar",
      data: { labels, datasets: [{ data: bars, backgroundColor: colors, borderRadius: 3, barPercentage: 0.8 }] },
      options: {
        indexAxis: "y", maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false }, cursor: { index: null },
          tooltip: { callbacks: { label: (c) => {
            const i = c.dataIndex;
            if (i === 0) return `Starting from about today's level: ${fmt(expl.base_value)} µg/m³`;
            if (i === bars.length - 1) return `Forecast: ${fmt(expl.prediction)} µg/m³`;
            const v = groups[i - 1].contribution;
            return `${v > 0 ? "+" : ""}${fmt(v)} µg/m³`;
          } } } },
        scales: { x: { title: { display: true, text: "PM2.5 (µg/m³)" }, grid: { color: css("--rule") } },
                  y: { grid: { display: false } } },
      },
    });
  }

  // ---------------- views ----------------
  function setView(view) {
    state.view = view;
    document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.view === view)));
    document.querySelectorAll(".view").forEach((v) => { v.hidden = v.dataset.view !== view; });
    $("timeline").hidden = view !== "replay";
    if (view === "replay" || view === "forecast") map.setView([29.6, 76.6], 6);
    stopPlay();
    render();
    setTimeout(() => map.invalidateSize(), 0);
  }

  function setCity(key) {
    state.city = key;
    $("city").value = key;
    document.querySelectorAll(".cityname").forEach((e) => { e.textContent = state.meta.cities[key].name; });
    render();
  }

  function render() {
    if (!state.meta) return;
    ({ replay: renderReplay, trace: renderTrace, forecast: renderForecast,
       accuracy: renderAccuracy, ask: renderAsk })[state.view]();
  }

  // ----- Time machine -----
  async function loadDay(i) {
    const dates = state.meta.replay.dates;
    state.dayIndex = Math.max(0, Math.min(i, dates.length - 1));
    $("slider").value = state.dayIndex;
    try {
      state.day = await getJSON(`replay/${dates[state.dayIndex]}.json`);
    } catch (e) {
      state.day = null;
    }
    if (state.view === "replay" || state.view === "trace") render();
  }

  function renderReplay() {
    const d = state.day;
    legend([["dot", "Fire detected that day"], ["smoke", "Where smoke from the biggest fire clusters drifted (36 h)"],
            ["path", `Air reaching ${state.meta.cities[state.city].name} at 5:30 am, traced back 72 h`]]);
    if (!d) { $("r-date").textContent = "No replay data yet"; return; }
    drawFires(d.fires);
    drawTrails(d.trails);
    const cityDay = d.cities[state.city] || {};
    drawPath(cityDay.trace);
    drawCities(Object.fromEntries(Object.entries(d.cities).map(([k, v]) => [k, v.pm25])));
    $("r-date").textContent = niceDate(d.date);
    const h = cityDay.hindcast;
    $("r-readings").innerHTML = `
      <div class="reading"><div class="k">Measured PM2.5</div>
        <div class="v">${fmt(cityDay.pm25)}</div><div class="s">µg/m³ ${chip(cityDay.pm25)}</div></div>
      <div class="reading"><div class="k">Forecast made the day before</div>
        <div class="v">${h ? fmt(h.pm25) : "–"}</div>
        <div class="s">${h ? `range ${fmt(h.low)}–${fmt(h.high)}` : "model not trained yet"}</div></div>
      <div class="reading"><div class="k">Fires the air passed</div>
        <div class="v">${fmt(cityDay.trace && cityDay.trace.fires_touched)}</div>
        <div class="s">${d.fires.length.toLocaleString("en-IN")} fires detected in the region</div></div>
      <div class="reading"><div class="k">Push from farm fires</div>
        <div class="v">${h ? fmt(100 * h.explanation.fire_share) + "%" : "–"}</div>
        <div class="s">of the forecast (SHAP estimate)</div></div>`;
    $("r-why-note").textContent = h
      ? "The model never saw this winter. Bars show how each factor moved its forecast for this day."
      : "Train the model to see explanations here.";
    waterfall("r-why", h && h.explanation, { max: 5 });
    renderSeasonChart();
  }

  function renderSeasonChart() {
    const s = state.series && state.series.cities[state.city];
    if (!s) return;
    chart("r-season", {
      data: {
        labels: s.dates.map((x) => niceDate(x, { day: "numeric", month: "short" })),
        datasets: [
          { type: "line", label: "PM2.5 (µg/m³)", data: s.pm25, borderColor: css("--slate"), borderWidth: 2,
            pointRadius: 0, yAxisID: "y", spanGaps: true, tension: 0.25 },
          { type: "bar", label: "Fires in the region", data: state.series.region_fires,
            backgroundColor: css("--ember") + "66", yAxisID: "y2", barPercentage: 1, categoryPercentage: 1 },
        ],
      },
      options: {
        maintainAspectRatio: false, animation: false, interaction: { mode: "index", intersect: false },
        onClick: (_e, els) => { if (els.length) loadDay(els[0].index); },
        plugins: { cursor: { index: state.dayIndex }, legend: { position: "bottom" } },
        scales: {
          x: { ticks: { maxTicksLimit: 6, autoSkip: true }, grid: { display: false } },
          y: { position: "left", grid: { color: css("--rule") }, beginAtZero: true },
          y2: { position: "right", grid: { display: false }, beginAtZero: true },
        },
      },
    });
  }

  // ----- Trace -----
  function currentTrace() {
    if (state.latest && state.latest.traces && state.latest.traces[state.city]) {
      return { trace: state.latest.traces[state.city], fires: state.latest.fires_24h,
               trails: state.latest.trails, label: "now", when: state.latest.issued_at };
    }
    if (state.day && state.day.cities[state.city]) {
      return { trace: state.day.cities[state.city].trace, fires: state.day.fires, trails: state.day.trails,
               label: "replay", when: state.day.date };
    }
    return null;
  }

  function renderTrace() {
    const t = currentTrace();
    const name = state.meta.cities[state.city].name;
    legend([["path", `Air arriving in ${name}, traced back 72 h`], ["dot", "Fires (highlighted: the ones the air passed)"]]);
    if (!t) { $("t-lede").textContent = "No trace available yet."; return; }
    const tr = t.trace;
    drawTrails([]);
    drawFires(t.fires, tr.fires);
    drawPath(tr);
    drawCities(state.latest && t.label === "now" ? state.latest.current_pm25_24h : null);
    if (tr.path && tr.path.length) map.fitBounds(L.latLngBounds(tr.path).pad(0.2), { maxZoom: 7 });
    const when = t.label === "now"
      ? `right now (forecast run ${new Date(t.when).toLocaleString("en-IN", { hour: "numeric", minute: "2-digit", day: "numeric", month: "short" })})`
      : `at 5:30 am on ${niceDate(t.when)} (replay)`;
    $("t-lede").innerHTML = tr.fires_touched
      ? `The air over ${name} ${when} passed <strong>${tr.fires_touched}</strong> fires on its way here.`
      : `The air over ${name} ${when} did not pass any detected fires in the last 72 hours.`;
    $("t-facts").innerHTML = `
      <div><dt>Distance travelled</dt><dd>${fmt(tr.path_km)} km</dd></div>
      <div><dt>Hours traced</dt><dd>${tr.hours_traced} h</dd></div>
      <div><dt>Time over Punjab and Haryana</dt><dd>${fmt(100 * tr.frac_over_punjab_haryana)}%</dd></div>
      <div><dt>Typical travel time from the fires</dt><dd>${tr.transport_hours != null ? tr.transport_hours + " h" : "–"}</dd></div>`;
    $("t-fires").innerHTML = (tr.fires || []).slice(0, 8).map((f) =>
      `<li>${fmt(f.lat, 2)}° N, ${fmt(f.lon, 2)}° E, ${fmt(f.frp)} MW, passed ${f.hours_back} h before arrival</li>`).join("")
      || "<li>None</li>";
  }

  // Below 0.5% the share would read "0%", which looks like missing data.
  function firePush(f) {
    const share = 100 * f.explanation.fire_share;
    if (share >= 0.5) return `${fmt(share)}% of this is a push from farm fires`;
    const few = f.inputs.region_fires_48h < 100;
    return `No extra push from farm fires${few ? " (few fires in Punjab and Haryana now)" : ""}`;
  }

  // ----- Forecast -----
  function renderForecast() {
    legend([["dot", "Fires in the last 24 h"], ["smoke", "Where that smoke is heading"]]);
    const L0 = state.latest;
    if (!L0) {
      $("f-issued").textContent = "No live forecast yet. Run `python -m dhuaan.cli forecast-local`, or deploy to AWS.";
      $("f-days").innerHTML = "";
      waterfall("f-why", null);
      return;
    }
    drawFires(L0.fires_24h);
    drawTrails(L0.trails);
    layers.path.clearLayers();
    const tomorrowVals = Object.fromEntries(Object.entries(L0.forecasts).map(([k, fs]) =>
      [k, (fs.find((f) => f.horizon === 1) || {}).pm25]));
    drawCities(tomorrowVals);
    const fs = L0.forecasts[state.city] || [];
    const now = L0.current_pm25_24h[state.city];
    $("f-issued").textContent = `Updated ${new Date(L0.issued_at).toLocaleString("en-IN", { hour: "numeric", minute: "2-digit", day: "numeric", month: "short" })}. `
      + (now != null ? `Last 24 hours: ${fmt(now)} µg/m³.` : "No recent station readings.");
    $("f-days").innerHTML = fs.map((f) => {
      const b = band(f.pm25);
      return `<div class="day" style="border-top-color:${css(b[2])}">
        <div class="when">${f.horizon === 1 ? "Tomorrow" : "Day after"}, ${niceDate(f.target_date, { weekday: "short", day: "numeric", month: "short" })}</div>
        <div class="num">${aqi(f.pm25)}</div><div class="unit">AQI (PM2.5) ${chip(f.pm25)}</div>
        <div class="range">PM2.5: ${fmt(f.pm25)} µg/m³<br>Likely ${fmt(f.low)}–${fmt(f.high)} µg/m³</div>
        <div class="fire">${firePush(f)}</div></div>`;
    }).join("") || "<p>No forecast for this city (no recent station data).</p>";
    const t1 = fs.find((f) => f.horizon === 1);
    waterfall("f-why", t1 && t1.explanation);
  }

  // ----- Accuracy -----
  function renderAccuracy() {
    legend([]);
    const v = state.validation;
    if (!v) { $("a-lede").textContent = "Train the model to see how accurate it is."; return; }
    const m = v.metrics["1"];
    const vs = (p) => `${fmt(Math.abs(p), 1)}% ${p >= 0 ? "better" : "worse"}`;
    $("a-lede").innerHTML = `On the ${v.test_season} winter, which the model never saw, tomorrow's PM2.5 was off by
      <strong>${fmt(m.dhuaan.mae)} µg/m³</strong> on average: ${vs(m.improvement_vs_weather_only_pct)} than the
      same model without fire data and ${vs(m.improvement_vs_persistence_pct)} than assuming tomorrow equals today.`;
    const rows = [["Dhuaan (fires + weather)", "dhuaan", true], ["Weather only", "weather_only"], ["Tomorrow = today", "persistence"]];
    const cell = (x, d = 0) => (x == null ? "–" : fmt(x, d));
    $("a-table").innerHTML = `<thead><tr><th>Next-day forecast</th><th>Avg error</th><th>RMSE</th><th>R²</th><th>Smog days caught</th></tr></thead><tbody>`
      + rows.map(([label, k, ours]) => `<tr class="${ours ? "ours" : ""}"><td>${label}</td><td>${cell(m[k].mae, 1)}</td>
        <td>${cell(m[k].rmse)}</td><td>${cell(m[k].r2, 2)}</td><td>${m[k].spike_recall == null ? "–" : fmt(100 * m[k].spike_recall) + "%"}</td></tr>`).join("")
      + "</tbody>";
    const s = v.series["1"][state.city];
    if (s) {
      chart("a-series", {
        type: "line",
        data: { labels: s.dates.map((x) => niceDate(x, { day: "numeric", month: "short" })), datasets: [
          { label: "Measured", data: s.actual, borderColor: css("--slate"), borderWidth: 2, pointRadius: 0 },
          { label: "Dhuaan", data: s.dhuaan, borderColor: css("--indigo"), borderWidth: 2, pointRadius: 0 },
          { label: "Weather only", data: s.weather_only, borderColor: css("--muted"), borderWidth: 1.5, borderDash: [4, 4], pointRadius: 0 },
        ] },
        options: { maintainAspectRatio: false, animation: false, interaction: { mode: "index", intersect: false },
          plugins: { legend: { position: "bottom" }, cursor: { index: null } },
          scales: { x: { ticks: { maxTicksLimit: 6 }, grid: { display: false } }, y: { grid: { color: css("--rule") } } } },
      });
    }
    const g = (v.shap_global["1"] || []).slice(0, 10);
    chart("a-shap", {
      type: "bar",
      data: { labels: g.map((x) => x.label), datasets: [{ data: g.map((x) => x.mean_abs_shap),
        backgroundColor: g.map((x) => (x.feature.startsWith("traj_") || x.feature.startsWith("region_")) ? css("--ember") : css("--indigo")),
        borderRadius: 3 }] },
      options: { indexAxis: "y", maintainAspectRatio: false, animation: false,
        plugins: { legend: { display: false }, cursor: { index: null } },
        scales: { x: { title: { display: true, text: "Average effect on the forecast (µg/m³)" }, grid: { color: css("--rule") } },
                  y: { grid: { display: false } } } },
    });
  }

  // ----- Ask -----
  function renderAsk() {
    legend([]);
    if (!API) {
      $("q").disabled = true;
      $("q").placeholder = "Ask works once the API is deployed (set API_BASE in config.js)";
    }
  }

  async function ask(question) {
    if (!API || !question.trim()) return;
    const chat = $("chat");
    chat.insertAdjacentHTML("beforeend", `<p class="bubble me"></p>`);
    chat.lastElementChild.textContent = question;
    chat.insertAdjacentHTML("beforeend", `<p class="bubble bot">Checking the forecast…</p>`);
    const bubble = chat.lastElementChild;
    const btn = document.querySelector("#ask button");
    btn.disabled = true;
    try {
      const r = await fetch(`${API}/ask`, { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ question, city: state.meta.cities[state.city].name }) });
      const j = await r.json();
      bubble.textContent = r.ok ? j.answer : (j.error || "The assistant could not answer. Try again in a minute.");
    } catch (e) {
      bubble.textContent = "Could not reach the assistant. Check your connection and try again.";
    } finally {
      btn.disabled = false;
      bubble.scrollIntoView({ block: "nearest" });
    }
  }

  // ---------------- playback ----------------
  function stopPlay() {
    if (state.playing) { clearInterval(state.playing); state.playing = null; $("play").textContent = "▶"; $("play").setAttribute("aria-label", "Play"); }
  }
  function togglePlay() {
    if (state.playing) return stopPlay();
    const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
    $("play").textContent = "❚❚";
    $("play").setAttribute("aria-label", "Pause");
    state.playing = setInterval(() => {
      const next = state.dayIndex + 1;
      if (next >= state.meta.replay.dates.length) return stopPlay();
      loadDay(next);
    }, reduce ? 1500 : 800);
  }

  // ---------------- wiring ----------------
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("city").addEventListener("change", (e) => setCity(e.target.value));
  $("slider").addEventListener("input", (e) => { stopPlay(); loadDay(Number(e.target.value)); });
  $("play").addEventListener("click", togglePlay);
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); const q = $("q").value; $("q").value = ""; ask(q); });
  $("suggest").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") ask(e.target.textContent); });
  $("sub").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("sub-msg");
    if (!API) { msg.textContent = "Alerts work once the API is deployed."; return; }
    const fd = new FormData(e.target);
    try {
      const r = await fetch(`${API}/subscribe`, { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ email: fd.get("email"), threshold: Number(fd.get("threshold")), city: state.city }) });
      const j = await r.json();
      msg.textContent = r.ok ? j.message : j.error;
    } catch (_) { msg.textContent = "Could not subscribe. Check your connection and try again."; }
  });

  async function init() {
    try {
      state.meta = await getJSON("meta.json");
    } catch (e) {
      setView("replay");
      $("r-date").textContent = "No data yet";
      $("r-readings").innerHTML = `<p class="note">Run <code>python -m dhuaan.cli export</code> to create the website data, then reload.</p>`;
      return;
    }
    const sel = $("city");
    sel.innerHTML = Object.entries(state.meta.cities).map(([k, c]) => `<option value="${k}">${c.name}</option>`).join("");
    const [series, validation, latest] = await Promise.allSettled([
      getJSON("series.json"), getJSON("validation.json"), getJSON("forecast/latest.json")]);
    state.series = series.value || null;
    state.validation = validation.value || null;
    state.latest = latest.value || null;
    // End the replay on the last day with station readings (the archive lags a few days).
    if (state.series) {
      const has = (i) => Object.values(state.series.cities).some((c) => c.pm25[i] != null);
      let last = state.meta.replay.dates.length - 1;
      while (last > 0 && !has(last)) last--;
      const cut = (a) => (Array.isArray(a) ? a.slice(0, last + 1) : a);
      state.meta.replay.dates = cut(state.meta.replay.dates);
      state.series.region_fires = cut(state.series.region_fires);
      for (const c of Object.values(state.series.cities)) for (const k in c) c[k] = cut(c[k]);
    }
    const dates = state.meta.replay.dates;
    $("slider").max = Math.max(dates.length - 1, 0);
    $("tl-range").textContent = dates.length ? `${niceDate(dates[0], { day: "numeric", month: "short" })} – ${niceDate(dates[dates.length - 1], { day: "numeric", month: "short", year: "numeric" })}` : "";
    // open on the smoggiest day of the replay for the selected city
    let start = 0;
    const s = state.series && state.series.cities[state.city];
    if (s) s.pm25.forEach((v, i) => { if (v != null && v > (s.pm25[start] || 0)) start = i; });
    setCity(state.city);
    await loadDay(start);
  }

  init();
})();

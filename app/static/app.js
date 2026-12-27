/* GlycoBridge Clinical UI Controller v9
   Two-Layer Decoupled Architecture: Single Global Time Bar + Pure ECharts Views */
const state = {
  datasetId: "person_baba",
  compareDays: 7,
  compareAStart: "",
  compareBStart: "",
  compareData: null,
  overlayCompareOnAgp: false,
  targetProfile: "adult_standard",
  useQcFiltered: false,

  // Layer 1: Single Global Time Source
  windowSize: "7",      // "1" | "3" | "7" | "14" | "all" | "custom"
  windowStart: "",      // YYYY-MM-DD (empty when windowSize === "all")
  windowEnd: "",        // YYYY-MM-DD (empty when windowSize === "all")
  pageIndex: 0,         // 0 = latest page, >=1 = historical pages
  fullDateRange: null,  // { min_date, max_date, all_days, segments, daily_overview, baseline_agp_p50, baseline_agp_p50_qc }

  // Layer 2: Pure Chart View & Pure Magnifier
  chartMode: "series",  // "series" | "agp" | "daily"
  isChartZoomed: false,
  seriesBounds: null,   // { startMs, endMs } of currently plotted series window
  echartsInstance: null,
  echartsResizeObserver: null,
  isProgrammaticZoom: false,
  zoomDebounceTimer: null,
  lastSeriesNocturnalKey: "",

  briefView: "doctor",
  briefPrefetchMode: "active_only", // "all" | "active_only" | "on_demand"
  activeTab: "qc",
  datasets: [],
  personNotes: [],
  loadedNotesPersonId: "",
  data: null,
  lastBrief: null,
  lastBriefKey: "",
  pendingClarQuery: null,
  resolvedScope: null,
  proactiveRoundsUsed: 0,
  qaStartersData: null,
  chatHistory: [],
  previewTimer: null,
};

const SHORT_CATEGORY = {
  likely_compression_artifact: "疑似压迫",
  confirmed_clinical_hypo_l2: "严重低血糖",
  confirmed_clinical_hypo_l1: "临床低血糖",
  transient_borderline_low: "短暂偏低",
  warmup_artifact: "首日抖动",
  confirmed_hyper_l2: "显著高血糖",
  confirmed_hyper_l1: "稳态高血糖",
  transient_hyper: "短暂偏高",
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmt1(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(1) : "—";
}

function fmt2(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(2) : "—";
}

function fmtShortTs(ts) {
  return String(ts || "").replace(/^\d{4}-/, "");
}

function shortZone(zoneStr) {
  return String(zoneStr || "").replace(/（.*）/, "");
}

function statusDot(dotCls, text, emphCls = "") {
  return `<span class="status-cell ${emphCls}"><span class="dot ${dotCls}"></span>${escapeHtml(text)}</span>`;
}

function sendTelemetry(eventName, props = {}) {
  fetch("/api/telemetry", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ event: eventName, props }),
  }).catch(() => {});
}

function parseTsToDate(tsStr) {
  const parts = String(tsStr || "").trim().split(/[- :T]/).map(Number);
  if (parts.length >= 3 && parts.every((n) => Number.isFinite(n))) {
    return new Date(parts[0], parts[1] - 1, parts[2], parts[3] || 0, parts[4] || 0, parts[5] || 0);
  }
  return new Date(String(tsStr).replace(" ", "T"));
}

function parseTsMs(tsStr) {
  const d = parseTsToDate(tsStr);
  return Number.isNaN(d.getTime()) ? 0 : d.getTime();
}

function fmtMsToShort(ms) {
  const d = new Date(ms);
  const pad = (n) => String(n).padStart(2, "0");
  return `${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function fmtDateOnly(d) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
}

function syncTargetButtons() {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    const act = b.dataset.profile === state.targetProfile;
    b.classList.toggle("active", act);
    b.setAttribute("aria-checked", String(act));
  });
}

function getWeekdayZh(ymd) {
  if (!ymd) return "";
  const dt = new Date(`${ymd}T00:00:00`);
  if (Number.isNaN(dt.getTime())) return "";
  return ["周日", "周一", "周二", "周三", "周四", "周五", "周六"][dt.getDay()];
}

function closeTimePopover() {
  const pop = document.getElementById("timePickerPopover");
  const trig = document.getElementById("timePickerTrigger");
  if (pop) pop.classList.add("hidden");
  if (trig) trig.setAttribute("aria-expanded", "false");
}

function syncResetChartViewBtn() {
  const btn = document.getElementById("resetChartViewBtn");
  if (!btn) return;
  const show = state.chartMode === "series" && state.isChartZoomed;
  btn.classList.toggle("hidden", !show);
}

function syncChartModeButtons() {
  document.querySelectorAll("[data-chart-mode]").forEach((btn) => {
    const active = btn.dataset.chartMode === state.chartMode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });
  syncResetChartViewBtn();
}

function syncTimeBar() {
  const fr = state.fullDateRange;
  const allDays = (fr && fr.all_days) || [];
  const totalDays = allDays.length;

  document.querySelectorAll("[data-window-size]").forEach((btn) => {
    const sz = btn.dataset.windowSize;
    const hide =
      (sz === "14" && totalDays < 10) ||
      (sz === "7" && totalDays < 4) ||
      (sz === "3" && totalDays < 2);
    btn.classList.toggle("hidden", hide);
    const active = sz === state.windowSize;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  });

  const lbl = document.getElementById("timeRangeLabel");
  const prevBtn = document.getElementById("timePrevBtn");
  const nextBtn = document.getElementById("timeNextBtn");
  const jumpBtn = document.getElementById("jumpLatestBtn");

  if (!fr || !allDays.length) {
    if (lbl) lbl.textContent = "加载中…";
    if (prevBtn) prevBtn.disabled = true;
    if (nextBtn) nextBtn.disabled = true;
    if (jumpBtn) jumpBtn.classList.add("hidden");
    return;
  }

  const firstDay = allDays[0].date;
  const lastDay = allDays[allDays.length - 1].date;
  const effS = state.windowSize === "all" || !state.windowStart ? fr.min_date : state.windowStart;
  const effE = state.windowSize === "all" || !state.windowEnd ? fr.max_date : state.windowEnd;

  if (lbl) {
    if (effS === effE) {
      lbl.textContent = `${effS.slice(5)} ${getWeekdayZh(effS)}`;
    } else {
      lbl.textContent = `${effS.slice(5)} 至 ${effE.slice(5)}`;
    }
  }

  const canStep = state.windowSize !== "all" && allDays.length > 1;
  if (prevBtn) prevBtn.disabled = !canStep || effS <= firstDay;
  if (nextBtn) nextBtn.disabled = !canStep || effE >= lastDay;
  if (jumpBtn) {
    jumpBtn.classList.toggle("hidden", state.windowSize === "all" || effE >= lastDay);
  }

  const daySel = document.getElementById("timeDaySelect");
  if (daySel) daySel.value = state.windowSize === "1" ? effS : "";
  const sInp = document.getElementById("timeStartInput");
  const eInp = document.getElementById("timeEndInput");
  if (sInp) sInp.value = effS;
  if (eInp) eInp.value = effE;

  document.querySelectorAll(".segment-pill-btn").forEach((pill) => {
    const match = state.windowSize !== "all" && effS === pill.dataset.segStart && effE === pill.dataset.segEnd;
    pill.classList.toggle("active", match);
  });
}

function pageBoundsForSize(pageIdx, n) {
  const fr = state.fullDateRange;
  const days = (fr && fr.all_days) || [];
  const minD = fr.min_date;
  const maxD = fr.max_date;
  let e = addDaysYmd(maxD, -pageIdx * n);
  let s = addDaysYmd(e, -(n - 1));
  if (s < minD) {
    s = minD;
    const candE = addDaysYmd(minD, n - 1);
    e = candE > maxD ? maxD : candE;
  }
  const hasData = days.some((d) => d.date >= s && d.date <= e);
  return { s, e, hasData };
}

async function selectWindowSize(size) {
  const fr = state.fullDateRange;
  if (!fr || !fr.all_days || !fr.all_days.length) return;
  closeTimePopover();

  state.windowSize = size;
  state.pageIndex = 0;

  if (size === "all") {
    state.windowStart = "";
    state.windowEnd = "";
  } else if (size === "1") {
    const anchor = state.windowEnd || fr.max_date;
    const avail = fr.all_days.map((d) => d.date);
    const hit = avail.filter((d) => d <= anchor).pop() || avail[avail.length - 1];
    state.windowStart = hit;
    state.windowEnd = hit;
  } else {
    const n = parseInt(size, 10) || 7;
    const { s, e } = pageBoundsForSize(0, n);
    state.windowStart = s;
    state.windowEnd = e;
  }

  syncTimeBar();
  await fetchAndRenderAnalysis(false);
}

async function stepGlobalTime(direction) {
  const fr = state.fullDateRange;
  if (!fr || !fr.all_days || !fr.all_days.length) return;
  const days = fr.all_days.map((d) => d.date);
  closeTimePopover();

  if (state.windowSize === "1") {
    const cur = state.windowStart || days[days.length - 1];
    let idx = days.indexOf(cur);
    if (idx < 0) {
      idx = direction < 0 ? days.length - 1 : 0;
    } else {
      idx += direction;
    }
    if (idx >= 0 && idx < days.length) {
      state.windowStart = days[idx];
      state.windowEnd = days[idx];
      syncTimeBar();
      await fetchAndRenderAnalysis(false);
    }
    return;
  }

  if (state.windowSize === "3" || state.windowSize === "7" || state.windowSize === "14") {
    const n = parseInt(state.windowSize, 10);
    let p = state.pageIndex - direction;
    while (p >= 0) {
      const { s, e, hasData } = pageBoundsForSize(p, n);
      if (hasData) {
        state.pageIndex = p;
        state.windowStart = s;
        state.windowEnd = e;
        syncTimeBar();
        await fetchAndRenderAnalysis(false);
        return;
      }
      if (direction < 0 && s <= fr.min_date) break;
      if (direction > 0 && p === 0) break;
      p -= direction;
    }
    return;
  }

  // Custom arbitrary span shift
  const s = state.windowStart || fr.min_date;
  const e = state.windowEnd || fr.max_date;
  const spanDays = Math.max(
    1,
    Math.round((new Date(`${e}T00:00:00`) - new Date(`${s}T00:00:00`)) / 86400000) + 1
  );
  let nextS = addDaysYmd(s, direction * spanDays);
  let nextE = addDaysYmd(e, direction * spanDays);
  if (!days.some((d) => d >= nextS && d <= nextE)) {
    if (direction < 0) {
      const prevDays = days.filter((d) => d < s);
      if (!prevDays.length) return;
      nextE = prevDays[prevDays.length - 1];
      nextS = addDaysYmd(nextE, -(spanDays - 1));
    } else {
      const fwdDays = days.filter((d) => d > e);
      if (!fwdDays.length) return;
      nextS = fwdDays[0];
      nextE = addDaysYmd(nextS, spanDays - 1);
    }
  }
  if (nextS < fr.min_date) {
    nextS = fr.min_date;
    nextE = addDaysYmd(nextS, spanDays - 1);
    if (nextE > fr.max_date) nextE = fr.max_date;
  }
  if (nextE > fr.max_date) {
    nextE = fr.max_date;
    nextS = addDaysYmd(nextE, -(spanDays - 1));
    if (nextS < fr.min_date) nextS = fr.min_date;
  }
  state.windowStart = nextS;
  state.windowEnd = nextE;
  syncTimeBar();
  await fetchAndRenderAnalysis(false);
}

async function selectSingleDay(dateStr) {
  if (!dateStr) return;
  closeTimePopover();
  state.windowSize = "1";
  state.pageIndex = 0;
  state.windowStart = dateStr;
  state.windowEnd = dateStr;
  syncTimeBar();
  await fetchAndRenderAnalysis(false);
}

async function selectCustomSpan(startStr, endStr) {
  if (!startStr || !endStr || !state.fullDateRange) return;
  const s = startStr <= endStr ? startStr : endStr;
  const e = startStr <= endStr ? endStr : startStr;
  closeTimePopover();

  if (s <= state.fullDateRange.min_date && e >= state.fullDateRange.max_date) {
    await selectWindowSize("all");
    return;
  }
  if (s === e) {
    await selectSingleDay(s);
    return;
  }
  state.windowSize = "custom";
  state.pageIndex = 0;
  state.windowStart = s;
  state.windowEnd = e;
  syncTimeBar();
  await fetchAndRenderAnalysis(false);
}

function resetChartView() {
  if (!state.echartsInstance || state.chartMode !== "series" || !state.seriesBounds) return;
  state.isChartZoomed = false;
  syncResetChartViewBtn();
  state.isProgrammaticZoom = true;
  state.echartsInstance.dispatchAction({
    type: "dataZoom",
    dataZoomIndex: 0,
    start: 0,
    end: 100,
  });
  updateSeriesNocturnalAndAxis(state.seriesBounds.startMs, state.seriesBounds.endMs);
  setTimeout(() => { state.isProgrammaticZoom = false; }, 90);
}

function zoomChartToEvent(startTs, endTs, sourceKind) {
  const sMs = parseTsMs(startTs);
  const eMs = parseTsMs(endTs || startTs) || sMs;
  if (!sMs) return;

  const needSwitchMode = state.chartMode !== "series";
  state.chartMode = "series";
  syncChartModeButtons();
  switchTab("qc");
  if (needSwitchMode) renderSeriesChart();

  const b = state.seriesBounds;
  if (!b || !state.echartsInstance) return;
  const padMs = 90 * 60 * 1000;
  const zStart = Math.max(b.startMs, sMs - padMs);
  const zEnd = Math.min(b.endMs, eMs + padMs);

  state.isChartZoomed = true;
  syncResetChartViewBtn();
  state.isProgrammaticZoom = true;
  state.echartsInstance.dispatchAction({
    type: "dataZoom",
    dataZoomIndex: 0,
    startValue: zStart,
    endValue: zEnd,
  });
  updateSeriesNocturnalAndAxis(zStart, zEnd);
  setTimeout(() => { state.isProgrammaticZoom = false; }, 90);

  document.getElementById("cgmChart").scrollIntoView({ behavior: "smooth", block: "nearest" });
  sendTelemetry("waveform_zoom_clicked", { dataset_id: state.datasetId, source: sourceKind, start: startTs });
}

function renderClinicalMarkdown(md) {
  const lines = String(md || "").split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };

  const inlineFmt = (s) =>
    escapeHtml(s)
      .replace(/`([^`]+)`/g, '<span class="num-inline">$1</span>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");

  const splitRow = (row) =>
    row
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((c) => c.trim());

  const isSepRow = (row) => /^\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?$/.test(row);

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) {
      closeLists();
      continue;
    }
    if (
      line.startsWith("|") &&
      i + 1 < lines.length &&
      isSepRow(lines[i + 1].trim())
    ) {
      closeLists();
      const headers = splitRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(splitRow(lines[i].trim()));
        i++;
      }
      i--;
      html += `<table class="sheet-table"><thead><tr>${headers
        .map((h) => `<th>${inlineFmt(h)}</th>`)
        .join("")}</tr></thead><tbody>${bodyRows
        .map((r) => `<tr>${r.map((c) => `<td>${inlineFmt(c)}</td>`).join("")}</tr>`)
        .join("")}</tbody></table>`;
      continue;
    }
    if (line.startsWith("### ")) {
      closeLists();
      html += `<h3>${inlineFmt(line.slice(4))}</h3>`;
    } else if (line.startsWith("> ")) {
      closeLists();
      html += `<blockquote>${inlineFmt(line.slice(2))}</blockquote>`;
    } else if (/^[-*]\s+/.test(line)) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${inlineFmt(line.replace(/^[-*]\s+/, ""))}</li>`;
    } else if (/^\d+\.\s+/.test(line)) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${inlineFmt(line.replace(/^\d+\.\s+/, ""))}</li>`;
    } else {
      closeLists();
      html += `<p>${inlineFmt(line)}</p>`;
    }
  }
  closeLists();
  return html;
}

function getVisitNotesStorageKey(personId) {
  return `gb_visit_notes_${personId || "default"}`;
}

function getSavedVisitNotes(personId) {
  try {
    const raw = localStorage.getItem(getVisitNotesStorageKey(personId)) || "";
    return raw
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 3);
  } catch {
    return [];
  }
}

function syncVisitNotesUi() {
  const ta = document.getElementById("visitNotesInput");
  const meta = document.getElementById("visitNotesMeta");
  if (!ta || !meta) return;
  const notes = getSavedVisitNotes(state.datasetId);
  ta.value = notes.join("\n");
  meta.textContent = notes.length ? `已记 ${notes.length} 条` : "未填写";
}

const LLM_STORAGE_KEY = "gb_llm_settings_v1";

function loadSavedLlmConfig() {
  try {
    const raw = localStorage.getItem(LLM_STORAGE_KEY);
    if (!raw) {
      updateLlmPill();
      return;
    }
    const cfg = JSON.parse(raw);
    const keyEl = document.getElementById("apiKeyInput");
    const urlEl = document.getElementById("baseUrlInput");
    const modelEl = document.getElementById("modelInput");
    if (keyEl && typeof cfg.api_key === "string") keyEl.value = cfg.api_key;
    if (urlEl && typeof cfg.base_url === "string" && cfg.base_url.trim()) urlEl.value = cfg.base_url;
    if (modelEl && typeof cfg.model === "string" && cfg.model.trim()) modelEl.value = cfg.model;
  } catch {}
  updateLlmPill();
}

function saveLlmConfig() {
  try {
    localStorage.setItem(
      LLM_STORAGE_KEY,
      JSON.stringify({
        api_key: document.getElementById("apiKeyInput").value.trim(),
        base_url: document.getElementById("baseUrlInput").value.trim(),
        model: document.getElementById("modelInput").value.trim(),
      })
    );
  } catch {}
  updateLlmPill();
}

function getLlmPayload() {
  return {
    api_key: document.getElementById("apiKeyInput").value.trim(),
    base_url: document.getElementById("baseUrlInput").value.trim(),
    model: document.getElementById("modelInput").value.trim(),
  };
}

function updateLlmPill() {
  const key = document.getElementById("apiKeyInput").value.trim();
  const model = document.getElementById("modelInput").value.trim() || "deepseek-flash";
  const pill = document.getElementById("llmModePill");
  if (key) {
    pill.textContent = model;
    pill.className = "mode-tag live";
  } else {
    pill.textContent = "未配置";
    pill.className = "mode-tag warn";
  }
}

const BRIEF_VIEWS = ["doctor", "family"];
const BRIEF_CACHE_STORAGE_KEY = "gb_brief_cache_v2";
try { localStorage.removeItem("gb_brief_cache_v1"); } catch {}
const briefMemoryCache = new Map();
const briefInFlight = new Map();
let briefPrefetchToken = 0;

function buildBriefCacheKey(viewMode = state.briefView) {
  const llm = getLlmPayload();
  const llmTag = `live:${llm.model || "deepseek-flash"}`;
  const notes = getSavedVisitNotes(state.datasetId).join("\n");
  const pNotes = (state.personNotes || []).map((n) => n.note_id).join(",");
  return [
    state.datasetId || "",
    viewMode || "doctor",
    state.targetProfile || "adult_standard",
    state.windowStart || "",
    state.windowEnd || "",
    state.useQcFiltered ? "1" : "0",
    llmTag,
    notes,
    pNotes,
  ].join("|");
}

function renderPersonNotes() {
  const listEl = document.getElementById("personNotesList");
  const countEl = document.getElementById("personNotesCount");
  if (!listEl || !countEl) return;
  const items = state.personNotes || [];
  const activeCnt = items.filter((n) => (n.status || "active") !== "archived").length;
  countEl.textContent = items.length ? `${activeCnt} 条有效` : "";
  if (!items.length) {
    listEl.innerHTML = "";
    return;
  }
  listEl.innerHTML = items
    .map((n) => {
      const st = n.status || "active";
      const cat = n.category || "其他";
      const stLabel = st === "archived" ? "已归档" : st === "temporary" ? "临时" : "";
      const toggleLabel = st === "archived" ? "恢复" : "归档";
      const nextSt = st === "archived" ? "active" : "archived";
      const srcLabel = n.source === "doctor" ? "医生反馈" : "";
      return `
      <div class="person-note-item ${st === "archived" ? "note-archived" : ""}">
        <div class="person-note-main">
          <span class="note-tag">${escapeHtml(cat)}</span>
          ${stLabel ? `<span class="note-tag note-tag-${st}">${stLabel}</span>` : ""}
          ${srcLabel ? `<span class="note-tag note-tag-doctor">${srcLabel}</span>` : ""}
          <span class="person-note-text">${escapeHtml(n.content)}</span>
        </div>
        <div class="person-note-actions">
          <button type="button" class="btn-link-accent person-note-toggle" data-note-id="${escapeHtml(n.note_id)}" data-next-status="${nextSt}">${toggleLabel}</button>
          <button type="button" class="btn-link-danger person-note-del" data-note-id="${escapeHtml(n.note_id)}">删除</button>
        </div>
      </div>`;
    })
    .join("");
  listEl.querySelectorAll(".person-note-toggle").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const res = await fetch("/api/person_notes/status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_id: state.datasetId, note_id: btn.dataset.noteId, status: btn.dataset.nextStatus }),
      });
      const json = await res.json();
      if (json.ok) {
        state.personNotes = json.notes || [];
        renderPersonNotes();
        invalidatePersonBriefCache(state.datasetId);
        if (state.activeTab === "brief") loadBrief(false);
      }
    });
  });
  listEl.querySelectorAll(".person-note-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const noteId = btn.dataset.noteId;
      const res = await fetch("/api/person_notes/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dataset_id: state.datasetId, note_id: noteId }),
      });
      const json = await res.json();
      if (json.ok) {
        state.personNotes = json.notes || [];
        renderPersonNotes();
        invalidatePersonBriefCache(state.datasetId);
        if (state.activeTab === "brief") loadBrief(false);
        prefetchAllBriefs(false);
      }
    });
  });
}

async function loadObservations() {
  const strip = document.getElementById("observationStrip");
  if (!strip || !state.datasetId) return;
  try {
    const q = new URLSearchParams({
      dataset_id: state.datasetId,
      target_profile: state.targetProfile || "",
      start_date: state.windowStart || "",
      end_date: state.windowEnd || "",
    });
    const res = await fetch(`/api/observations?${q.toString()}`);
    const json = await res.json();
    const activeTasks = (json.tasks || []).filter((t) => t.status === "active");
    const firstCand = (json.candidates || [])[0] || null;
    if (!activeTasks.length && !firstCand) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    const taskHtml = activeTasks
      .map(
        (t) => `
        <div class="obs-row obs-active">
          <span class="obs-badge">观察中</span>
          <span class="obs-text"><strong>${escapeHtml(t.title)}</strong>：${escapeHtml(t.description)}</span>
          <div class="obs-actions">
            <button type="button" class="btn-link-accent obs-status-btn" data-id="${escapeHtml(t.task_id)}" data-status="done">完成</button>
            <button type="button" class="btn-link-danger obs-status-btn" data-id="${escapeHtml(t.task_id)}" data-status="dismissed">移除</button>
          </div>
        </div>`
      )
      .join("");
    const candHtml = firstCand
      ? `
        <div class="obs-row obs-cand">
          <span class="obs-badge obs-badge-cand">待观察</span>
          <span class="obs-text"><strong>${escapeHtml(firstCand.title)}</strong>：${escapeHtml(firstCand.description)}</span>
          <div class="obs-actions">
            <button type="button" class="btn btn-secondary btn-sm obs-add-cand">加入观察</button>
            <button type="button" class="btn-link-accent obs-skip-cand">忽略</button>
          </div>
        </div>`
      : "";
    strip.innerHTML = taskHtml + candHtml;
    strip.classList.remove("hidden");

    strip.querySelectorAll(".obs-status-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        await fetch("/api/observations/status", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, task_id: b.dataset.id, status: b.dataset.status }),
        });
        loadObservations();
      });
    });
    const addBtn = strip.querySelector(".obs-add-cand");
    if (addBtn && firstCand) {
      addBtn.addEventListener("click", async () => {
        await fetch("/api/observations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, ...firstCand, status: "active" }),
        });
        loadObservations();
      });
    }
    const skipBtn = strip.querySelector(".obs-skip-cand");
    if (skipBtn && firstCand) {
      skipBtn.addEventListener("click", async () => {
        await fetch("/api/observations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, ...firstCand, status: "dismissed" }),
        });
        loadObservations();
      });
    }
  } catch {
    strip.classList.add("hidden");
  }
}

async function loadVisitsAndCandidates() {
  const chipsEl = document.getElementById("visitCandidateChips");
  const listEl = document.getElementById("doctorVisitsList");
  const cntEl = document.getElementById("doctorVisitsCount");
  if (!state.datasetId) return;
  try {
    const q = new URLSearchParams({
      dataset_id: state.datasetId,
      target_profile: state.targetProfile || "",
      start_date: state.windowStart || "",
      end_date: state.windowEnd || "",
    });
    const res = await fetch(`/api/visits?${q.toString()}`);
    const json = await res.json();
    const cands = json.candidate_questions || [];
    if (chipsEl) {
      if (cands.length) {
        chipsEl.classList.remove("hidden");
        chipsEl.innerHTML = cands
          .map(
            (qtxt, idx) =>
              `<button type="button" class="chip-btn visit-cand-chip" data-idx="${idx}" title="点击加入下方拟讨论事项">+ ${escapeHtml(qtxt)}</button>`
          )
          .join("");
        chipsEl.querySelectorAll(".visit-cand-chip").forEach((b) => {
          b.addEventListener("click", () => {
            const ta = document.getElementById("visitNotesInput");
            if (!ta) return;
            const curLines = ta.value.split("\n").map((s) => s.trim()).filter(Boolean);
            const txt = cands[Number(b.dataset.idx)];
            if (curLines.includes(txt) || curLines.length >= 3) return;
            curLines.push(txt);
            ta.value = curLines.join("\n");
          });
        });
      } else {
        chipsEl.classList.add("hidden");
        chipsEl.innerHTML = "";
      }
    }
    const visits = json.visits || [];
    if (cntEl) cntEl.textContent = visits.length ? `${visits.length}` : "";
    if (listEl) {
      listEl.innerHTML = visits
        .map(
          (v) => `
          <div class="visit-item">
            <div class="visit-item-head">
              <strong>${escapeHtml(v.visit_date)}</strong>
              <span class="note-tag note-tag-doctor">来源：医生反馈</span>
              <button type="button" class="btn-link-danger visit-del-btn" data-id="${escapeHtml(v.visit_id)}">删除</button>
            </div>
            <div class="visit-item-body">${escapeHtml(v.doctor_feedback)}</div>
            ${v.next_focus ? `<div class="field-hint">下周期关注：${escapeHtml(v.next_focus)}</div>` : ""}
          </div>`
        )
        .join("");
      listEl.querySelectorAll(".visit-del-btn").forEach((b) => {
        b.addEventListener("click", async () => {
          await fetch("/api/visits/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dataset_id: state.datasetId, visit_id: b.dataset.id }),
          });
          loadVisitsAndCandidates();
        });
      });
    }
  } catch {}
}

async function loadPersonNotes(personId) {
  if (!personId) {
    state.personNotes = [];
    state.loadedNotesPersonId = "";
    renderPersonNotes();
    return;
  }
  try {
    const res = await fetch(`/api/person_notes?dataset_id=${encodeURIComponent(personId)}`);
    const json = await res.json();
    state.personNotes = Array.isArray(json.notes) ? json.notes : [];
    state.loadedNotesPersonId = personId;
    renderPersonNotes();
  } catch {
    state.personNotes = [];
    renderPersonNotes();
  }
  loadObservations();
}

function getCachedBrief(key) {
  if (briefMemoryCache.has(key)) return briefMemoryCache.get(key);
  try {
    const raw = localStorage.getItem(BRIEF_CACHE_STORAGE_KEY);
    if (!raw) return null;
    const obj = JSON.parse(raw);
    if (obj && obj[key]) {
      briefMemoryCache.set(key, obj[key]);
      return obj[key];
    }
  } catch {}
  return null;
}

function setCachedBrief(key, json) {
  briefMemoryCache.set(key, json);
  try {
    const raw = localStorage.getItem(BRIEF_CACHE_STORAGE_KEY);
    const obj = raw ? JSON.parse(raw) : {};
    obj[key] = json;
    const keys = Object.keys(obj);
    if (keys.length > 36) {
      for (const oldKey of keys.slice(0, keys.length - 36)) {
        delete obj[oldKey];
      }
    }
    localStorage.setItem(BRIEF_CACHE_STORAGE_KEY, JSON.stringify(obj));
  } catch {}
}

function invalidatePersonBriefCache(personId) {
  const prefix = `${personId || ""}|`;
  for (const k of Array.from(briefMemoryCache.keys())) {
    if (k.startsWith(prefix)) briefMemoryCache.delete(k);
  }
  try {
    const raw = localStorage.getItem(BRIEF_CACHE_STORAGE_KEY);
    if (raw) {
      const obj = JSON.parse(raw);
      for (const k of Object.keys(obj)) {
        if (k.startsWith(prefix)) delete obj[k];
      }
      localStorage.setItem(BRIEF_CACHE_STORAGE_KEY, JSON.stringify(obj));
    }
  } catch {}
  if (state.lastBriefKey.startsWith(prefix)) {
    state.lastBrief = null;
    state.lastBriefKey = "";
  }
}

function switchTab(target) {
  state.activeTab = target;
  document.querySelectorAll(".nav-tab").forEach((t) => {
    const isAct = t.dataset.tab === target;
    t.classList.toggle("active", isAct);
    t.setAttribute("aria-selected", String(isAct));
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `panel-${target}`);
  });
  if (target === "qc" && state.data && state.data.analysis) {
    renderChartView();
    if (state.echartsInstance && state.chartMode !== "daily") {
      setTimeout(() => state.echartsInstance && state.echartsInstance.resize(), 0);
    }
  }
  if (target === "brief") {
    loadVisitsAndCandidates();
    loadBrief(false);
  }
}

function syncUploadPersonDefault() {
  const inp = document.getElementById("uploadPersonInput");
  if (!inp) return;
  const cur = state.datasets.find((d) => d.id === state.datasetId);
  if (cur && cur.display_name) {
    inp.value = cur.display_name;
  }
}

async function loadDatasets() {
  const res = await fetch("/api/profiles");
  const json = await res.json();
  state.datasets = json.datasets || [];
  if (!state.datasets.some((d) => d.id === state.datasetId)) {
    state.datasetId = json.default_dataset_id || "";
  }
  const sel = document.getElementById("datasetSelect");
  const dl = document.getElementById("personNameList");
  sel.innerHTML = "";
  dl.innerHTML = "";
  for (const ds of state.datasets) {
    const opt = document.createElement("option");
    opt.value = ds.id;
    opt.textContent = ds.label;
    sel.appendChild(opt);

    if (ds.display_name) {
      const dopt = document.createElement("option");
      dopt.value = ds.display_name;
      dl.appendChild(dopt);
    }
  }
  sel.value = state.datasetId;
  const cur = state.datasets.find((d) => d.id === state.datasetId);
  if (cur && cur.target_profile) {
    state.targetProfile = cur.target_profile;
    syncTargetButtons();
  }
  syncUploadPersonDefault();
  syncVisitNotesUi();
}

function addDaysYmd(ymd, deltaDays) {
  if (!ymd) return "";
  const [y, m, d] = ymd.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + deltaDays));
  const yy = dt.getUTCFullYear();
  const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(dt.getUTCDate()).padStart(2, "0");
  return `${yy}-${mm}-${dd}`;
}

function getCompareDurationDays() {
  const sel = document.getElementById("compareDaysSelect");
  const custom = document.getElementById("compareCustomDays");
  if (!sel) return 7;
  if (sel.value === "custom") {
    const n = parseInt(custom ? custom.value : "7", 10);
    return Number.isFinite(n) && n >= 1 ? Math.min(90, n) : 7;
  }
  return parseInt(sel.value, 10) || 7;
}

function initCompareDefaultsForRange(fullRange, forceReset = false) {
  const drawer = document.getElementById("compareDrawer");
  const aInput = document.getElementById("compareAStart");
  const bInput = document.getElementById("compareBStart");
  const daysSel = document.getElementById("compareDaysSelect");
  const customInput = document.getElementById("compareCustomDays");
  if (!drawer || !aInput || !bInput || !fullRange) return;

  const days = (fullRange.all_days || []).map((d) => d.date);
  if (days.length < 2) {
    drawer.classList.add("hidden");
    return;
  }
  drawer.classList.remove("hidden");

  const minD = fullRange.min_date;
  const maxD = fullRange.max_date;
  aInput.min = minD;
  aInput.max = maxD;
  bInput.min = minD;
  bInput.max = maxD;

  if (forceReset || !state.compareAStart || !state.compareBStart || state.compareAStart < minD || state.compareAStart > maxD) {
    let defaultN = 7;
    if (days.length < 10 && days.length >= 5) defaultN = 3;
    else if (days.length < 5) defaultN = 1;
    state.compareDays = defaultN;
    daysSel.value = [1, 3, 7, 14].includes(defaultN) ? String(defaultN) : "custom";
    customInput.value = String(defaultN);
    customInput.classList.toggle("hidden", daysSel.value !== "custom");

    const aStart = addDaysYmd(maxD, -(defaultN - 1));
    state.compareAStart = aStart < minD ? minD : aStart;
    const bStart = addDaysYmd(state.compareAStart, -defaultN);
    state.compareBStart = bStart < minD ? minD : bStart;
  }

  aInput.value = state.compareAStart;
  bInput.value = state.compareBStart;
  updateCompareEndLabels();
}

function clampCompareStartsForDuration() {
  if (!state.fullDateRange) return;
  const minD = state.fullDateRange.min_date;
  const maxD = state.fullDateRange.max_date;
  const n = getCompareDurationDays();
  const aInput = document.getElementById("compareAStart");
  const bInput = document.getElementById("compareBStart");

  const maxAllowedAStart = addDaysYmd(maxD, -(n - 1));
  const clampedA = maxAllowedAStart < minD ? minD : maxAllowedAStart;
  if (!state.compareAStart || addDaysYmd(state.compareAStart, n - 1) > maxD) {
    state.compareAStart = clampedA;
  }
  if (!state.compareBStart || addDaysYmd(state.compareBStart, n - 1) > maxD || state.compareBStart >= state.compareAStart) {
    const bCand = addDaysYmd(state.compareAStart, -n);
    state.compareBStart = bCand < minD ? minD : bCand;
  }
  if (aInput) aInput.value = state.compareAStart;
  if (bInput) bInput.value = state.compareBStart;
}

function updateCompareEndLabels() {
  const n = getCompareDurationDays();
  state.compareDays = n;
  const aEnd = addDaysYmd(state.compareAStart, n - 1);
  const bEnd = addDaysYmd(state.compareBStart, n - 1);
  const aLbl = document.getElementById("compareAEndLabel");
  const bLbl = document.getElementById("compareBEndLabel");
  if (aLbl) aLbl.textContent = aEnd ? `~ ${aEnd.slice(5)}` : "";
  if (bLbl) bLbl.textContent = bEnd ? `~ ${bEnd.slice(5)}` : "";
  return { n, aEnd, bEnd };
}

async function fetchAndRenderComparison() {
  const drawer = document.getElementById("compareDrawer");
  const deltaWrap = document.getElementById("compareDeltaWrap");
  const summaryMeta = document.getElementById("compareSummaryMeta");
  if (!drawer || !deltaWrap) return;
  if (!drawer.open) {
    if (summaryMeta) summaryMeta.textContent = "";
    return;
  }
  const { n, aEnd, bEnd } = updateCompareEndLabels();
  if (!state.compareAStart || !state.compareBStart || !aEnd || !bEnd) {
    deltaWrap.innerHTML = "";
    return;
  }

  const params = new URLSearchParams({
    person_id: state.datasetId || "",
    a_start: state.compareAStart,
    a_end: aEnd,
    b_start: state.compareBStart,
    b_end: bEnd,
    target_profile: state.targetProfile,
    use_qc_filtered: state.useQcFiltered ? "1" : "0",
  });
  const res = await fetch(`/api/compare?${params.toString()}`);
  const c = await res.json();
  state.compareData = c.compared ? c : null;
  if (!c.compared) {
    if (summaryMeta) summaryMeta.textContent = "";
    deltaWrap.innerHTML = c.message
      ? `<span class="compare-delta warn">${escapeHtml(c.message)}</span>`
      : "";
    if (state.chartMode === "agp") {
    renderChartView();
    return;
  }
  }
  if (state.chartMode === "agp" && state.overlayCompareOnAgp) {
    renderChartView();
  }
  if (summaryMeta) {
    summaryMeta.textContent = `${c.a_period} 较 ${c.b_period}（各 ${n} 天）`;
  }
  const signed = (v, unit = "") => `${v >= 0 ? "+" : ""}${fmt1(v)}${unit}`;
  const signed2 = (v) => `${v >= 0 ? "+" : ""}${fmt2(v)}`;
  const tirCls = c.delta_tir_pct >= 0 ? "ok" : "danger";
  const tbrCls = c.delta_tbr_pct <= 0 ? "ok" : "danger";
  const mgCls = Math.abs(c.delta_mg_mmol) < 0.3 ? "" : c.delta_mg_mmol < 0 ? "ok" : "warn";
  const cvCls = c.delta_cv_pct <= 0 ? "ok" : "warn";
  const griCls = c.delta_gri <= 0 ? "ok" : "warn";
  const am = c.a_metrics || {};
  const bm = c.b_metrics || {};
  deltaWrap.innerHTML = `
    <span class="inline-meta">A 较 B</span>
    <span title="时段A ${fmt1(am.tir_pct)}% vs 时段B ${fmt1(bm.tir_pct)}%">达标率 <span class="compare-delta ${tirCls}">${signed(c.delta_tir_pct, "%")}</span></span>
    <span title="时段A ${fmt1(am.tbr_total_pct)}% vs 时段B ${fmt1(bm.tbr_total_pct)}%">偏低占比 <span class="compare-delta ${tbrCls}">${signed(c.delta_tbr_pct, "%")}</span></span>
    <span title="时段A ${fmt1(am.mg_mmol)} vs 时段B ${fmt1(bm.mg_mmol)} mmol/L">平均血糖 <span class="compare-delta ${mgCls}">${signed(c.delta_mg_mmol)}</span></span>
    <span title="时段A ${fmt1(am.cv_pct)}% vs 时段B ${fmt1(bm.cv_pct)}%">波动幅度 <span class="compare-delta ${cvCls}">${signed(c.delta_cv_pct, "%")}</span></span>
    <span title="时段A ${fmt2(am.gri)} vs 时段B ${fmt2(bm.gri)}">风险分 <span class="compare-delta ${griCls}">${signed2(c.delta_gri)}</span></span>
    ${c.sensor_bias_note ? `<span class="inline-meta">${escapeHtml(c.sensor_bias_note)}</span>` : ""}
  `;
  const reviewWrap = document.getElementById("compareReviewWrap");
  if (reviewWrap) {
    const rev = c.cross_period_review;
    if (rev) {
      const blocks = [];
      const warns = (rev.comparability && rev.comparability.warnings) || [];
      if (warns.length) {
        blocks.push(`<div class="rev-block rev-warn"><strong>可比性提示：</strong>${warns.map(escapeHtml).join("；")}</div>`);
      }
      if ((rev.improved || []).length) {
        blocks.push(`<div class="rev-block rev-ok"><strong>有所改善：</strong>${rev.improved.map(escapeHtml).join(" ")}</div>`);
      }
      if ((rev.watch || []).length) {
        blocks.push(`<div class="rev-block rev-attention"><strong>仍需关注：</strong>${rev.watch.map(escapeHtml).join(" ")}</div>`);
      }
      if ((rev.tracked_items || []).length) {
        blocks.push(`<div class="rev-block"><strong>上次关注：</strong>${rev.tracked_items.map(escapeHtml).join(" ")}</div>`);
      }
      if ((rev.lifestyle_clues || []).length) {
        blocks.push(`<div class="rev-block"><strong>生活变化线索：</strong>${rev.lifestyle_clues.map(escapeHtml).join(" ")}</div>`);
      }
      if ((rev.next_observations || []).length) {
        blocks.push(`<div class="rev-block"><strong>下次可观察：</strong>${rev.next_observations.map(escapeHtml).join(" ")}</div>`);
      }
      reviewWrap.innerHTML = blocks.join("");
      reviewWrap.classList.toggle("hidden", blocks.length === 0);
    } else {
      reviewWrap.innerHTML = "";
      reviewWrap.classList.add("hidden");
    }
  }
}

function populateTimeBarControls(fullRange) {
  if (!fullRange) return;
  state.fullDateRange = fullRange;
  const segs = fullRange.segments || [];
  const days = fullRange.all_days || [];

  const segSec = document.getElementById("timeSegmentsSection");
  const segList = document.getElementById("timeSegmentsList");
  if (segSec && segList) {
    if (segs.length >= 2) {
      segSec.classList.remove("hidden");
      segList.innerHTML = segs
        .map(
          (s) =>
            `<button type="button" class="segment-pill-btn" data-seg-start="${s.start_date}" data-seg-end="${s.end_date}">${escapeHtml(s.label)}</button>`
        )
        .join("");
      segList.querySelectorAll(".segment-pill-btn").forEach((pill) => {
        pill.addEventListener("click", () => selectCustomSpan(pill.dataset.segStart, pill.dataset.segEnd));
      });
    } else {
      segSec.classList.add("hidden");
      segList.innerHTML = "";
    }
  }

  const daySel = document.getElementById("timeDaySelect");
  if (daySel) {
    daySel.innerHTML =
      `<option value="">选某天</option>` +
      days
        .map((d) => `<option value="${d.date}">${d.date.slice(5)} ${getWeekdayZh(d.date)} (均 ${fmt1(d.mg_mmol)})</option>`)
        .join("");
  }

  const sInp = document.getElementById("timeStartInput");
  const eInp = document.getElementById("timeEndInput");
  if (sInp) { sInp.min = fullRange.min_date; sInp.max = fullRange.max_date; }
  if (eInp) { eInp.min = fullRange.min_date; eInp.max = fullRange.max_date; }

  syncTimeBar();
}

async function fetchAndRenderAnalysis(resetWindow = true) {
  if (resetWindow) {
    state.windowStart = "";
    state.windowEnd = "";
    state.pageIndex = 0;
    state.compareData = null;
  }
  state.isChartZoomed = false;
  syncResetChartViewBtn();

  if (resetWindow || state.loadedNotesPersonId !== state.datasetId) {
    await loadPersonNotes(state.datasetId);
  }
  const params = new URLSearchParams({
    dataset_id: state.datasetId || "",
    target_profile: state.targetProfile,
  });
  if (resetWindow) {
    params.set("default_window", "auto");
  } else {
    if (state.windowStart) params.set("start_date", state.windowStart);
    if (state.windowEnd) params.set("end_date", state.windowEnd);
  }

  const res = await fetch(`/api/analyze?${params.toString()}`);
  const bundle = await res.json();
  if (bundle.error) {
    alert("加载失败：" + bundle.error);
    return;
  }
  state.data = bundle;
  if (bundle.target_profile) {
    state.targetProfile = bundle.target_profile;
    syncTargetButtons();
  }
  if (resetWindow && bundle.active_window) {
    const aw = bundle.active_window;
    state.windowStart = aw.start_date || "";
    state.windowEnd = aw.end_date || "";
    state.pageIndex = 0;
    if (aw.preset === "7d") state.windowSize = "7";
    else if (aw.preset === "all") state.windowSize = "all";
    else state.windowSize = "custom";
  }

  const emptyCard = document.getElementById("emptyProfileState");
  const qcWrap = document.getElementById("qcContentWrap");

  if (bundle.empty || bundle.no_persons || !bundle.analysis) {
    emptyCard.classList.remove("hidden");
    qcWrap.classList.add("hidden");
    const emptyBox = emptyCard.querySelector(".empty-table");
    if (bundle.empty_window) {
      emptyBox.innerHTML = `所选时段内暂无血糖数据 <button type="button" id="emptyResetRangeBtn" class="btn-link-accent">查看全部日期</button>`;
      const rb = document.getElementById("emptyResetRangeBtn");
      if (rb) rb.addEventListener("click", () => selectWindowSize("all"));
    } else {
      emptyBox.textContent = "暂无数据，请在左侧「导入」选择文件并输入人名。";
    }
    document.getElementById("datasetMetaStrip").textContent = "暂无数据";
    document.getElementById("criticalBanner").classList.add("hidden");
    renderArchiveBatches(bundle.batches || []);
    if (bundle.full_date_range) populateTimeBarControls(bundle.full_date_range);
    state.lastBrief = null;
    return;
  }

  emptyCard.classList.add("hidden");
  qcWrap.classList.remove("hidden");
  populateTimeBarControls(bundle.full_date_range);
  initCompareDefaultsForRange(bundle.full_date_range, resetWindow);
  renderHeaderAndAlerts();
  renderQcTab();
  renderMealsTab();
  loadQaStarters();
  fetchAndRenderComparison();
  if (state.activeTab === "brief") {
    loadBrief(false);
  }
  prefetchAllBriefs(false);
}

function renderHeaderAndAlerts() {
  const ana = state.data.analysis;
  const rm = ana.raw_metrics;
  const isFiltered = ana.active_window && ana.active_window.is_filtered;
  const prefix = isFiltered ? "当前时段：" : "";
  const daysNum = Math.max(1, (ana.daily_table || []).length || Math.round(rm.span_days));
  document.getElementById("datasetMetaStrip").textContent =
    `${prefix}${rm.start.slice(5, 10)} 至 ${rm.end.slice(5, 10)} · ${daysNum} 天`;

  const banner = document.getElementById("criticalBanner");
  if (ana.critical_alerts && ana.critical_alerts.length > 0) {
    banner.innerHTML =
      `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;margin-top:2px;"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>` +
      `<div>${ana.critical_alerts.map((a) => escapeHtml(a.message)).join(" ")}</div>`;
    banner.classList.remove("hidden");
  } else {
    banner.classList.add("hidden");
  }
}

function renderArchiveBatches(batches) {
  const box = document.getElementById("railBatchesBox");
  const listEl = document.getElementById("railBatchesList");
  const countEl = document.getElementById("railBatchesCount");

  const items = batches || [];
  if (items.length === 0) {
    box.classList.add("hidden");
    listEl.innerHTML = "";
    return;
  }

  box.classList.remove("hidden");
  countEl.textContent = `${items.length} 份`;
  listEl.innerHTML = items
    .map(
      (b) => `
      <div class="rail-batch-item">
        <div class="rail-batch-top">
          <span class="rail-batch-dates">${escapeHtml(b.start_ts.slice(5, 10))} 至 ${escapeHtml(b.end_ts.slice(5, 10))}</span>
          <span class="rail-batch-actions">
            <button type="button" class="btn-link-accent batch-view-btn" data-s="${escapeHtml(b.start_ts.slice(0, 10))}" data-e="${escapeHtml(b.end_ts.slice(0, 10))}">定位</button>
            <button type="button" class="btn-link-danger batch-del-btn" data-id="${escapeHtml(b.batch_id)}" data-name="${escapeHtml(b.filename)}">删除</button>
          </span>
        </div>
        <div class="rail-batch-name" title="${escapeHtml(b.filename)}">${escapeHtml(b.filename)}</div>
      </div>`
    )
    .join("");

  listEl.querySelectorAll(".batch-view-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      switchTab("qc");
      await selectCustomSpan(btn.dataset.s, btn.dataset.e);
    });
  });

  listEl.querySelectorAll(".batch-del-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`确定删除已导入文件「${btn.dataset.name}」吗？（不会影响其他文件中重合日期的数据）`)) {
        return;
      }
      const res = await fetch("/api/archive/delete_batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ person_id: state.datasetId, batch_id: btn.dataset.id }),
      });
      const json = await res.json();
      if (json.ok) {
        invalidatePersonBriefCache(state.datasetId);
        await loadDatasets();
        await fetchAndRenderAnalysis(true);
      } else if (json.error) {
        alert(json.error);
      }
    });
  });
}

function renderInvestigationCard(f) {
  const dotCls =
    f.confidence_code === "strong"
      ? "dot-ok"
      : f.confidence_code === "medium"
      ? "dot-warn"
      : "dot-neutral";
  const emphCls =
    f.confidence_code === "strong"
      ? "emph-ok"
      : f.confidence_code === "medium"
      ? "emph-warn"
      : "";
  return `
    <article class="inv-card">
      <div class="inv-card-head">
        <span class="inv-title">${escapeHtml(f.title.replace("调查", ""))}</span>
        ${statusDot(dotCls, f.confidence, emphCls)}
      </div>
      <div class="inv-row"><span class="inv-label">结论</span>${escapeHtml(f.conclusion)}</div>
      <div class="inv-row"><span class="inv-label">证据</span>${escapeHtml(f.supporting_evidence)}</div>
      <div class="inv-row inv-counter"><span class="inv-label">反证</span>${escapeHtml(String(f.counter_evidence || "").replace(/^反例：/, ""))}</div>
    </article>`;
}

function renderInvestigations(invData) {
  const findings = (invData && invData.findings) || [];
  const confirmed = findings.filter((f) => f.confidence_code === "strong" || f.confidence_code === "medium");

  const confirmedBlock = document.getElementById("confirmedPatternsBlock");
  if (confirmed.length > 0) {
    confirmedBlock.classList.remove("hidden");
    document.getElementById("confirmedPatternsGrid").innerHTML = confirmed.map(renderInvestigationCard).join("");
  } else {
    confirmedBlock.classList.add("hidden");
  }

  document.getElementById("investigationsGrid").innerHTML = findings.length
    ? findings.map(renderInvestigationCard).join("")
    : `<div class="empty-table">无</div>`;

  const w24 = state.data.analysis.qc_report.warmup_24h;
  const rm = state.data.analysis.raw_metrics;
  document.getElementById("qcExtraSummary").textContent =
    confirmed.length ? `${confirmed.length} 项确认` : `${findings.length} 项待观察`;

  document.getElementById("qcExtraMetaBar").innerHTML = [
    `<span>标准差 ${fmt2(rm.sd_mmol)}</span>`,
    `<span>最大波幅 ${fmt1(rm.lage_mmol)}</span>`,
    `<span>平均波幅 ${fmt2(rm.mage_mmol)}</span>`,
    rm.modd_mmol !== null ? `<span>日间差 ${fmt2(rm.modd_mmol)}</span>` : "",
    `<span>首日跳变 ${w24.jump_density_ratio}×</span>`,
    `<span>佩戴覆盖 ${fmt1(rm.wear_coverage_pct)}%</span>`,
  ]
    .filter(Boolean)
    .join("");
}

function renderQcTab() {
  const ana = state.data.analysis;
  const rm = ana.raw_metrics;
  const qm = ana.qc_filtered_metrics;
  const m = state.useQcFiltered ? qm : rm;
  const ep = ana.episodes;
  const qc = ana.qc_report;

  const tirDelta = qm.tir_pct - rm.tir_pct;
  const tbrDelta = qm.tbr_total_pct - rm.tbr_total_pct;
  const th = m.target_thresholds || {
    tir_min_pct: 70,
    tbr_max_pct: 4,
    tar_max_pct: 25,
    gmi_max_pct: 7.0,
  };

  const artCount = Number(qc.artifact_points_flagged || 0);
  const artBtn = document.getElementById("qcArtifactBtn");
  if (artBtn) {
    artBtn.textContent = artCount > 0 ? `剔除伪影 (${artCount})` : "剔除伪影 (0)";
    artBtn.disabled = artCount === 0;
    if (artCount === 0 && state.useQcFiltered) {
      state.useQcFiltered = false;
    }
    artBtn.setAttribute("aria-pressed", String(state.useQcFiltered && artCount > 0));
  }

  const plainCard = document.getElementById("overviewPlainCard");
  if (plainCard) {
    const ov = state.useQcFiltered ? ana.overview_summary_qc : ana.overview_summary_raw;
    if (ov && ov.headline) {
      const items = Array.isArray(ov.attention_items) ? ov.attention_items : [];
      const itemsHtml = items.length
        ? `<div class="plain-attention-list">${items
            .map((it) => {
              const dotCls = it.severity === "danger" ? "dot-danger" : it.severity === "warn" ? "dot-warn" : "dot-info";
              const clickable = it.zoom_start && it.zoom_end;
              return `<div class="plain-attention-item ${clickable ? "is-clickable" : ""}" ${clickable ? `data-zoom-start="${escapeHtml(it.zoom_start)}" data-zoom-end="${escapeHtml(it.zoom_end)}" data-zoom-kind="${escapeHtml(it.zoom_kind || "low_episode")}"` : ""}><span class="status-dot ${dotCls}"></span><span>${escapeHtml(it.text)}</span></div>`;
            })
            .join("")}</div>`
        : `<div class="plain-stable-note">当前时段未发现需要重点处理的异常。</div>`;
      plainCard.innerHTML = `<div class="plain-headline">${escapeHtml(ov.headline)}</div>${itemsHtml}`;
      plainCard.querySelectorAll(".plain-attention-item.is-clickable").forEach((el) => {
        el.addEventListener("click", () => {
          zoomChartToEvent(el.dataset.zoomStart, el.dataset.zoomEnd, el.dataset.zoomKind);
        });
      });
      plainCard.classList.remove("hidden");
    } else {
      plainCard.innerHTML = "";
      plainCard.classList.add("hidden");
    }
  }

  document.getElementById("clinicalSummaryBar").innerHTML = `
    <div class="primary-metrics">
      <div class="primary-row primary-row-tier2">
        <div>
          <div class="metric-head-line">
            <span class="metric-hero-label">达标占比</span>
            <span class="metric-target">≥${Math.round(th.tir_min_pct)}%</span>
          </div>
          <span class="metric-hero-val">${fmt1(m.tir_pct)}%</span>
          <span class="metric-sub ${m.target_checks.tir_met ? "ok" : "warn"}">
            ${state.useQcFiltered ? `${tirDelta >= 0 ? "+" : ""}${fmt1(tirDelta)}%` : `严格范围 ${fmt1(m.titr_pct)}%`}
          </span>
        </div>
        <div>
          <div class="metric-head-line">
            <span class="metric-hero-label">偏低占比</span>
            <span class="metric-target">&lt;${Math.round(th.tbr_max_pct)}%</span>
          </div>
          <span class="metric-mid-val">${fmt1(m.tbr_total_pct)}%</span>
          <span class="metric-sub ${m.target_checks.tbr_met ? "ok" : "danger"}">
            ${state.useQcFiltered ? `${tbrDelta >= 0 ? "+" : ""}${fmt1(tbrDelta)}%` : `确认偏低 ${ep.confirmed_clinical_hypo_count} 次`}
          </span>
        </div>
        <div>
          <div class="metric-head-line">
            <span class="metric-hero-label">平均血糖</span>
          </div>
          <span class="metric-mid-val">${fmt1(m.mg_mmol)} <small class="unit-sm">mmol/L</small></span>
          <span class="metric-sub">${ep.steady_hyper_count > 0 ? `明显偏高 ${ep.steady_hyper_count} 次` : "无明显偏高"}</span>
        </div>
      </div>
      <div>
        <div class="agp-range-wrap">
          <div class="agp-range-bar" aria-label="范围比例">
            <div class="agp-seg-tbr" style="width:${Math.max(m.tbr_total_pct, m.tbr_total_pct > 0 ? 1.2 : 0)}%"></div>
            <div class="agp-seg-tir" style="width:${m.tir_pct}%"></div>
            <div class="agp-seg-tar" style="width:${Math.max(m.tar_total_pct, m.tar_total_pct > 0 ? 1.2 : 0)}%"></div>
          </div>
          <div class="agp-target-tick" style="left:${th.tir_min_pct}%" title="达标率目标线 ≥${Math.round(th.tir_min_pct)}%"></div>
        </div>
        <div class="agp-range-legend" style="margin-top:5px;">
          <span>偏低 ${fmt1(m.tbr_total_pct)}%</span>
          <span>达标 ${fmt1(m.tir_pct)}%</span>
          <span>偏高 ${fmt1(m.tar_total_pct)}%</span>
        </div>
      </div>
    </div>
    <div id="proMetricsDrawer" class="pro-metrics-drawer">
      <div class="pro-metrics-grid">
        <div class="kv-item"><span class="kv-label">估算糖化 (GMI)</span><span class="kv-val">${fmt1(m.gmi_pct)}%<span class="kv-target ${m.target_checks.gmi_met ? "ok" : "warn"}">≤${fmt1(th.gmi_max_pct)}%</span></span></div>
        <div class="kv-item"><span class="kv-label">风险分 (GRI)</span><span class="kv-val">${fmt2(m.gri)}<span class="kv-target ${m.gri <= 20 ? "ok" : m.gri <= 40 ? "warn" : "danger"}">${escapeHtml(shortZone(m.gri_zone))}</span></span></div>
        <div class="kv-item"><span class="kv-label">波动幅度 (CV)</span><span class="kv-val">${fmt1(m.cv_pct)}%</span></div>
        <div class="kv-item"><span class="kv-label">严格达标 (TITR)</span><span class="kv-val">${fmt1(m.titr_pct)}%</span></div>
        <div class="kv-item"><span class="kv-label">标准差 (SD)</span><span class="kv-val">${fmt2(m.sd_mmol)}</span></div>
        <div class="kv-item"><span class="kv-label">最大波幅 (LAGE)</span><span class="kv-val">${fmt1(m.lage_mmol)}</span></div>
        <div class="kv-item"><span class="kv-label">平均波幅 (MAGE)</span><span class="kv-val">${fmt2(m.mage_mmol)}</span></div>
        <div class="kv-item"><span class="kv-label">佩戴覆盖率</span><span class="kv-val">${fmt1(m.wear_coverage_pct)}%</span></div>
      </div>
    </div>`;

  const illusion = ep.cross_day_aggregation_illusion;
  const illusionBox = document.getElementById("illusionCallout");
  if (illusion && illusion.detected) {
    const hiD = (illusion.actual_night_high_dates || []).map((d) => `${Number(d.slice(5, 7))}月${Number(d.slice(8, 10))}日`).join("、");
    const loD = (illusion.actual_night_low_dates || []).map((d) => `${Number(d.slice(5, 7))}月${Number(d.slice(8, 10))}日`).join("、");
    document.getElementById("illusionText").innerHTML =
      `<strong>不同夜波动：</strong>晚间偏高在 ${escapeHtml(hiD)}，夜间偏低在 ${escapeHtml(loD)}（同夜 0 次）`;
    illusionBox.classList.remove("hidden");
  } else {
    illusionBox.classList.add("hidden");
  }

  renderChartView();

  if (ep.low_episodes.length === 0) {
    document.getElementById("lowTableWrap").innerHTML = `<div class="empty-table">无</div>`;
  } else {
    document.getElementById("lowTableWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>时间</th><th>最低</th><th>时长</th><th>判定</th></tr></thead>
        <tbody>
          ${ep.low_episodes
            .slice(0, 12)
            .map((l) => {
              const isPisa = l.category === "likely_compression_artifact";
              const isConfirmed = l.category.startsWith("confirmed_clinical");
              const dotCls = isPisa ? "dot-pisa" : isConfirmed ? "dot-danger" : "dot-warn";
              const emphCls = isPisa ? "emph-pisa" : isConfirmed ? "emph-danger" : "emph-warn";
              const label = SHORT_CATEGORY[l.category] || l.category_zh;
              return `<tr class="row-zoomable ${isConfirmed ? "row-alert" : ""}" data-zoom-start="${escapeHtml(l.start)}" data-zoom-end="${escapeHtml(l.end)}" data-zoom-kind="low_episode">
                <td class="nowrap">${fmtShortTs(l.start)}</td>
                <td class="nowrap"><strong>${fmt1(l.nadir_mmol)}</strong></td>
                <td class="nowrap">${Math.round(l.duration_min)} 分钟</td>
                <td>${statusDot(dotCls, label, emphCls)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }

  if (ep.high_episodes.length === 0) {
    document.getElementById("highTableWrap").innerHTML = `<div class="empty-table">无</div>`;
  } else {
    document.getElementById("highTableWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>时间</th><th>峰值</th><th>时长</th><th>判定</th></tr></thead>
        <tbody>
          ${ep.high_episodes
            .slice(0, 12)
            .map((h) => {
              const isWarm = h.category === "warmup_artifact";
              const isL2 = h.category === "confirmed_hyper_l2";
              const dotCls = isWarm ? "dot-warn" : isL2 ? "dot-danger" : "dot-neutral";
              const emphCls = isL2 ? "emph-danger" : isWarm ? "emph-warn" : "";
              const label = SHORT_CATEGORY[h.category] || h.category_zh;
              return `<tr class="row-zoomable ${isL2 ? "row-alert" : ""}" data-zoom-start="${escapeHtml(h.start)}" data-zoom-end="${escapeHtml(h.end)}" data-zoom-kind="high_episode">
                <td class="nowrap">${fmtShortTs(h.start)}</td>
                <td class="nowrap"><strong>${fmt1(h.peak_mmol)}</strong></td>
                <td class="nowrap">${Math.round(h.duration_min)} 分钟</td>
                <td>${statusDot(dotCls, label, emphCls)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  }

  document.querySelectorAll("#panel-qc .row-zoomable").forEach((tr) => {
    tr.addEventListener("click", () => {
      zoomChartToEvent(tr.dataset.zoomStart, tr.dataset.zoomEnd, tr.dataset.zoomKind);
    });
  });

  renderArchiveBatches(ana.archive_batches);

  const bgmTimeInput = document.getElementById("bgmTimeInput");
  if (!bgmTimeInput.value) {
    bgmTimeInput.value = rm.start;
  }

  const fs = qc.fingersticks;
  if (!fs.records || fs.records.length === 0) {
    document.getElementById("bgmSummaryMeta").textContent = "无";
    document.getElementById("bgmTableWrap").innerHTML = `<div class="empty-table">无</div>`;
  } else {
    const biasStr =
      fs.steady_bias_bgm_minus_cgm_mmol !== null
        ? `偏置 ${fs.steady_bias_bgm_minus_cgm_mmol >= 0 ? "+" : ""}${fmt1(fs.steady_bias_bgm_minus_cgm_mmol)} · ${fs.total_count} 条`
        : `${fs.total_count} 条`;
    document.getElementById("bgmSummaryMeta").textContent = biasStr;
    document.getElementById("bgmTableWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>时间</th><th>标注</th><th>指尖血</th><th>动态血糖</th><th>差值</th><th>状态</th><th>操作</th></tr></thead>
        <tbody>
          ${fs.records
            .map((r) => {
              const delBtn =
                r.source === "manual_local" && r.bgm_id
                  ? `<button type="button" class="btn-link-danger bgm-del-btn" data-id="${escapeHtml(r.bgm_id)}">删除</button>`
                  : `<span class="inline-meta">—</span>`;
              return `<tr class="${r.is_dirty ? "row-alert" : ""}">
                <td class="nowrap">${fmtShortTs(r.timestamp)}</td>
                <td class="nowrap">${escapeHtml(r.tag)}</td>
                <td class="nowrap"><strong>${fmt1(r.bgm_mmol)}</strong></td>
                <td class="nowrap">${fmt1(r.nearest_cgm_mmol)}</td>
                <td class="nowrap">${r.offset_bgm_minus_cgm >= 0 ? "+" : ""}${fmt1(r.offset_bgm_minus_cgm)}</td>
                <td>${r.is_dirty ? statusDot("dot-danger", "脏数据", "emph-danger") : statusDot("dot-ok", "正常")}</td>
                <td class="nowrap">${delBtn}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    document.querySelectorAll(".bgm-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/api/bgm/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, bgm_id: btn.dataset.id }),
        });
        invalidatePersonBriefCache(state.datasetId);
        await fetchAndRenderAnalysis(false);
      });
    });
  }

  renderInvestigations(ana.investigations);
}

function computeClinicalYRange(values) {
  const valid = (values || []).filter((v) => Number.isFinite(Number(v))).map(Number);
  let yMin = 2.0;
  let yMax = 14.0;
  if (valid.length) {
    const minV = Math.min(...valid);
    const maxV = Math.max(...valid);
    if (minV < 2.2) yMin = Math.max(0.5, Math.floor((minV - 0.5) * 2) / 2);
    if (maxV > 13.5) yMax = Math.ceil(maxV + 1.0);
  }
  return [yMin, yMax];
}

function buildClockMs(hhmm) {
  const [hh, mm] = String(hhmm || "00:00").split(":").map(Number);
  return new Date(2000, 0, 1, hh || 0, mm || 0, 0).getTime();
}

function ensureEChart() {
  const chartEl = document.getElementById("cgmChart");
  if (!chartEl || typeof echarts === "undefined") return null;
  if (!state.echartsInstance) {
    state.echartsInstance = echarts.init(chartEl, null, { renderer: "canvas" });
    state.echartsInstance.on("datazoom", () => {
      if (state.isProgrammaticZoom || state.chartMode !== "series" || !state.seriesBounds) return;
      const opt = state.echartsInstance.getOption();
      const dz = opt && opt.dataZoom && opt.dataZoom[0];
      if (!dz) return;
      const b = state.seriesBounds;
      const startPct = Number(dz.start ?? 0);
      const endPct = Number(dz.end ?? 100);
      let zStart = Number(dz.startValue);
      let zEnd = Number(dz.endValue);
      if (!Number.isFinite(zStart) || !Number.isFinite(zEnd)) {
        const span = b.endMs - b.startMs;
        zStart = b.startMs + (startPct / 100) * span;
        zEnd = b.startMs + (endPct / 100) * span;
      }
      zStart = Math.max(b.startMs, Math.round(zStart));
      zEnd = Math.min(b.endMs, Math.round(zEnd));
      if (zEnd <= zStart) return;

      const isZoomed = startPct > 0.5 || endPct < 99.5 || zStart > b.startMs + 60000 || zEnd < b.endMs - 60000;
      state.isChartZoomed = isZoomed;
      syncResetChartViewBtn();

      clearTimeout(state.zoomDebounceTimer);
      state.zoomDebounceTimer = setTimeout(() => {
        updateSeriesNocturnalAndAxis(zStart, zEnd);
      }, 150);
    });

    if (typeof ResizeObserver !== "undefined" && !state.echartsResizeObserver) {
      state.echartsResizeObserver = new ResizeObserver(() => {
        if (state.echartsInstance && !document.getElementById("cgmChart").classList.contains("hidden")) {
          state.echartsInstance.resize();
        }
      });
      state.echartsResizeObserver.observe(chartEl);
    }
  }
  return state.echartsInstance;
}

function buildTargetAndNocturnalAreas(zStartMs, zEndMs) {
  const areas = [
    [
      { yAxis: 3.9, itemStyle: { color: "rgba(15, 118, 110, 0.055)" } },
      { yAxis: 10.0 },
    ],
  ];
  if (zEndMs > zStartMs && (zEndMs - zStartMs) / 86400000 <= 3.2) {
    const day0 = new Date(zStartMs);
    day0.setHours(0, 0, 0, 0);
    day0.setDate(day0.getDate() - 1);
    while (day0.getTime() <= zEndMs) {
      const nStart = new Date(day0.getTime());
      nStart.setHours(22, 0, 0, 0);
      const nEnd = new Date(day0.getTime());
      nEnd.setDate(nEnd.getDate() + 1);
      nEnd.setHours(7, 0, 0, 0);
      const c0 = Math.max(zStartMs, nStart.getTime());
      const c1 = Math.min(zEndMs, nEnd.getTime());
      if (c1 > c0) {
        areas.push([
          { xAxis: c0, itemStyle: { color: "rgba(100, 116, 139, 0.055)" } },
          { xAxis: c1 },
        ]);
      }
      day0.setDate(day0.getDate() + 1);
    }
  }
  return areas;
}

function updateSeriesNocturnalAndAxis(zStart, zEnd) {
  if (!state.echartsInstance || state.chartMode !== "series" || !state.seriesBounds) return;
  const s = Number.isFinite(zStart) ? zStart : state.seriesBounds.startMs;
  const e = Number.isFinite(zEnd) ? zEnd : state.seriesBounds.endMs;
  const isShort = e > s && (e - s) / 86400000 <= 3.2;
  const nocKey = isShort ? `short:${Math.round(s / 3600000)}:${Math.round(e / 3600000)}` : "long";
  if (nocKey === state.lastSeriesNocturnalKey) return;
  state.lastSeriesNocturnalKey = nocKey;
  state.isProgrammaticZoom = true;
  state.echartsInstance.setOption({
    series: [
      {
        markArea: {
          silent: true,
          data: buildTargetAndNocturnalAreas(s, e),
        },
      },
    ],
  });
  setTimeout(() => { state.isProgrammaticZoom = false; }, 0);
}

function renderChartView() {
  const chartEl = document.getElementById("cgmChart");
  const gridEl = document.getElementById("dailyOverviewGrid");
  const noteBar = document.getElementById("agpNoteBar");
  if (!state.data || !state.data.analysis) return;

  if (state.chartMode === "daily") {
    state.isChartZoomed = false;
    syncResetChartViewBtn();
    if (chartEl) chartEl.classList.add("hidden");
    if (noteBar) noteBar.classList.add("hidden");
    if (gridEl) gridEl.classList.remove("hidden");
    renderDailyOverview();
    return;
  }

  if (gridEl) gridEl.classList.add("hidden");
  if (chartEl) chartEl.classList.remove("hidden");
  const inst = ensureEChart();
  if (!inst) return;
  inst.resize();

  if (state.chartMode === "agp") {
    state.isChartZoomed = false;
    syncResetChartViewBtn();
    renderAgpPercentileChart();
    return;
  }

  if (noteBar) noteBar.classList.add("hidden");
  renderSeriesChart();
}

function renderSeriesChart() {
  const inst = ensureEChart();
  const ana = state.data && state.data.analysis;
  if (!inst || !ana) return;

  const pts = state.data.points || [];
  let startMs = pts.length ? parseTsMs(pts[0].t) : (state.windowStart ? parseTsMs(`${state.windowStart}T00:00:00`) : Date.now() - 86400000);
  let endMs = pts.length ? parseTsMs(pts[pts.length - 1].t) : (state.windowEnd ? parseTsMs(`${state.windowEnd}T23:59:59`) : startMs + 86400000);
  if (!(endMs > startMs)) endMs = startMs + 3600000;
  state.seriesBounds = { startMs, endMs };
  state.isChartZoomed = false;
  syncResetChartViewBtn();

  const activeDays = ((state.useQcFiltered ? ana.qc_filtered_daily_table : ana.daily_table) || []).length || 1;
  const ep = ana.episodes;
  const fs = ana.qc_report.fingersticks;
  const ma = ana.meal_analysis;
  const artifactSet = new Set(ana.qc_report.artifact_timestamps || []);

  const lineData = [];
  const removedData = [];
  const rawVals = [];
  let prevMs = null;

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const ms = parseTsMs(p.t);
    const isArt = state.useQcFiltered && artifactSet.has(p.t);
    if (isArt) {
      removedData.push([ms, p.g]);
      lineData.push([ms, null]);
      prevMs = ms;
      continue;
    }
    if (prevMs != null && (ms - prevMs) / 60000 > 60) {
      lineData.push([prevMs + 60000, null]);
    }
    lineData.push([ms, p.g]);
    rawVals.push(p.g);
    prevMs = ms;
  }

  const pisaLows = ep.low_episodes.filter((e) => e.category === "likely_compression_artifact");
  const trueLows = ep.low_episodes.filter((e) => e.category !== "likely_compression_artifact");
  const steadyHighs = ep.high_episodes.filter((e) => e.category !== "warmup_artifact");
  const cleanFs = (fs.records || []).filter((r) => !r.is_dirty);
  const alignedMeals = (ma && ma.records ? ma.records : []).filter((r) => r.aligned);

  const extraByMin = new Map();
  const addExtra = (tsStr, text) => {
    const ms = parseTsMs(tsStr);
    if (!ms) return;
    const key = Math.round(ms / 60000);
    if (!extraByMin.has(key)) extraByMin.set(key, []);
    extraByMin.get(key).push(text);
  };
  if (!state.useQcFiltered) pisaLows.forEach((e) => addExtra(e.nadir_time, "疑似压迫伪影"));
  trueLows.forEach((e) => addExtra(e.nadir_time, SHORT_CATEGORY[e.category] || "偏低事件"));
  steadyHighs.forEach((e) => addExtra(e.peak_time, SHORT_CATEGORY[e.category] || "高血糖峰值"));
  cleanFs.forEach((r) => addExtra(r.timestamp, `指尖血 ${fmt1(r.bgm_mmol)} mmol/L`));
  alignedMeals.forEach((r) => addExtra(r.timestamp, `进餐：${r.meal_type}${r.raw_text ? `（${r.raw_text}）` : ""}`));

  const [yMin, yMax] = computeClinicalYRange(rawVals);
  const minVal = rawVals.length ? Math.min(...rawVals) : 5.0;
  const maxVal = rawVals.length ? Math.max(...rawVals) : 8.0;

  const markLineData = [
    { yAxis: 3.9, lineStyle: { color: "#d97706", width: 1, type: "dotted" }, label: { formatter: "3.9", color: "#b45309", fontSize: 10.5 } },
    { yAxis: 10.0, lineStyle: { color: "#dc2626", width: 1, type: "dotted" }, label: { formatter: "10.0", color: "#dc2626", fontSize: 10.5 } },
  ];
  if (minVal < 3.9) {
    markLineData.push({ yAxis: 3.0, lineStyle: { color: "#b91c1c", width: 1, type: "dashed" }, label: { formatter: "3.0", color: "#b91c1c", fontSize: 10.5 } });
  }
  if (maxVal > 12.5) {
    markLineData.push({ yAxis: 13.9, lineStyle: { color: "#991b1b", width: 1, type: "dashed" }, label: { formatter: "13.9", color: "#991b1b", fontSize: 10.5 } });
  }

  const [zStart, zEnd] = [startMs, endMs];
  const isShort = zEnd > zStart && (zEnd - zStart) / 86400000 <= 3.2;
  state.lastSeriesNocturnalKey = isShort ? `short:${Math.round(zStart / 3600000)}:${Math.round(zEnd / 3600000)}` : "long";

  const series = [
    {
      name: "动态血糖",
      type: "line",
      data: lineData,
      showSymbol: false,
      connectNulls: false,
      lineStyle: { width: 1.9 },
      itemStyle: { color: "#0f766e" },
      markArea: {
        silent: true,
        data: buildTargetAndNocturnalAreas(zStart, zEnd),
      },
      markLine: {
        silent: true,
        symbol: "none",
        data: markLineData,
      },
    },
  ];

  if (state.useQcFiltered && removedData.length) {
    series.push({
      name: "已剔除伪影",
      type: "scatter",
      data: removedData,
      symbol: "emptyCircle",
      symbolSize: 7,
      itemStyle: { color: "#94a3b8", borderWidth: 1.4 },
    });
  }
  if (pisaLows.length && !state.useQcFiltered) {
    series.push({
      name: "疑似压迫",
      type: "scatter",
      data: pisaLows.map((e) => [parseTsMs(e.nadir_time), e.nadir_mmol]),
      symbol: "triangle",
      symbolRotate: 180,
      symbolSize: 9,
      itemStyle: { color: "#6d28d9" },
    });
  }
  if (trueLows.length) {
    series.push({
      name: "偏低",
      type: "scatter",
      data: trueLows.map((e) => [parseTsMs(e.nadir_time), e.nadir_mmol]),
      symbol: "diamond",
      symbolSize: 8,
      itemStyle: { color: "#b91c1c" },
    });
  }
  if (steadyHighs.length) {
    series.push({
      name: "高血糖",
      type: "scatter",
      data: steadyHighs.map((e) => [parseTsMs(e.peak_time), e.peak_mmol]),
      symbol: "circle",
      symbolSize: 7,
      itemStyle: { color: "#d97706" },
    });
  }
  if (cleanFs.length) {
    series.push({
      name: "指尖血",
      type: "scatter",
      data: cleanFs.map((r) => [parseTsMs(r.timestamp), r.bgm_mmol]),
      symbol: "pin",
      symbolSize: 12,
      itemStyle: { color: "#047857" },
    });
  }
  if (alignedMeals.length) {
    series.push({
      name: "进餐",
      type: "scatter",
      data: alignedMeals.map((r) => [parseTsMs(r.timestamp), r.baseline_mmol]),
      symbol: "triangle",
      symbolSize: 9,
      itemStyle: { color: "#0284c7" },
    });
  }

  const option = {
    animation: false,
    textStyle: { fontFamily: "IBM Plex Sans, PingFang SC, sans-serif", color: "#475569" },
    grid: { left: 48, right: 34, top: 54, bottom: activeDays <= 1 ? 38 : 72 },
    legend: {
      top: 2,
      left: 0,
      itemWidth: 14,
      itemHeight: 8,
      textStyle: { fontSize: 12, color: "#475569" },
    },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: "#94a3b8", type: "dashed" } },
      backgroundColor: "rgba(255,255,255,0.96)",
      borderColor: "#cbd5e1",
      borderWidth: 1,
      textStyle: { color: "#0f172a", fontSize: 12 },
      formatter: (params) => {
        const list = Array.isArray(params) ? params : [params];
        const curvePt = list.find((p) => p.seriesIndex === 0 && p.value && p.value[1] != null);
        const anyPt = curvePt || list.find((p) => p.value && p.value[1] != null);
        if (!anyPt) return "";
        const tsMs = anyPt.value[0];
        const val = anyPt.value[1];
        if (!curvePt) {
          return `<b>${fmtMsToShort(tsMs)}</b><br>${escapeHtml(anyPt.seriesName)} <b>${fmt1(val)} mmol/L</b>`;
        }
        const statusWord =
          val < 3.0 ? "严重偏低" : val < 3.9 ? "偏低" : val > 13.9 ? "明显偏高" : val > 10.0 ? "偏高" : "达标";
        const minKey = Math.round(tsMs / 60000);
        const notes = [];
        for (let d = -3; d <= 3; d++) {
          const hit = extraByMin.get(minKey + d);
          if (hit) notes.push(...hit);
        }
        const head = `<b>${fmtMsToShort(tsMs)}</b> · <b>${fmt1(val)} mmol/L</b>（${statusWord}）`;
        return notes.length ? `${head}<br>${Array.from(new Set(notes)).map(escapeHtml).join("<br>")}` : head;
      },
    },
    visualMap: {
      show: false,
      seriesIndex: 0,
      dimension: 1,
      pieces: [
        { lt: 3.9, color: "#dc2626" },
        { gte: 3.9, lte: 10.0, color: "#0f766e" },
        { gt: 10.0, lte: 13.9, color: "#d97706" },
        { gt: 13.9, color: "#991b1b" },
      ],
    },
    xAxis: {
      type: "time",
      min: startMs,
      max: endMs,
      axisLine: { lineStyle: { color: "#e2e8f0" } },
      axisTick: { lineStyle: { color: "#cbd5e1" } },
      axisLabel: { color: "#475569", fontSize: 11.5 },
      splitLine: { show: true, lineStyle: { color: "#f1f5f9" } },
    },
    yAxis: {
      type: "value",
      name: "mmol/L",
      nameGap: 10,
      nameTextStyle: { color: "#64748b", fontSize: 11 },
      min: yMin,
      max: yMax,
      axisLabel: { color: "#475569", fontSize: 11.5 },
      splitLine: { lineStyle: { color: "#f1f5f9" } },
    },
    dataZoom: activeDays <= 1
      ? [
          {
            type: "inside",
            xAxisIndex: 0,
            filterMode: "none",
            zoomOnMouseWheel: true,
            moveOnMouseMove: true,
          },
        ]
      : [
          {
            type: "slider",
            xAxisIndex: 0,
            filterMode: "none",
            throttle: 80,
            startValue: zStart,
            endValue: zEnd,
            height: 24,
            bottom: 12,
            borderColor: "#cbd5e1",
            fillerColor: "rgba(15, 118, 110, 0.11)",
            backgroundColor: "#f8fafc",
            dataBackground: {
              lineStyle: { color: "#0f766e", opacity: 0.45, width: 1 },
              areaStyle: { color: "rgba(15, 118, 110, 0.10)" },
            },
            selectedDataBackground: {
              lineStyle: { color: "#0f766e", opacity: 0.9, width: 1.2 },
              areaStyle: { color: "rgba(15, 118, 110, 0.22)" },
            },
            handleSize: "105%",
            handleStyle: { color: "#ffffff", borderColor: "#0f766e", borderWidth: 1.5 },
            moveHandleSize: 5,
            textStyle: { color: "#475569", fontSize: 11 },
          },
          {
            type: "inside",
            xAxisIndex: 0,
            filterMode: "none",
            zoomOnMouseWheel: true,
            moveOnMouseMove: true,
          },
        ],
    series,
  };

  state.isProgrammaticZoom = true;
  inst.setOption(option, true);
  setTimeout(() => { state.isProgrammaticZoom = false; }, 100);
}

function renderAgpPercentileChart() {
  const inst = ensureEChart();
  if (!inst) return;
  const ana = state.data.analysis;
  const noteBar = document.getElementById("agpNoteBar");
  const agpRows = (state.useQcFiltered ? ana.qc_filtered_agp_profile : ana.agp_profile) || [];
  const dailyRows = (state.useQcFiltered ? ana.qc_filtered_daily_table : ana.daily_table) || [];
  const activeDays = dailyRows.length;

  const series = [];
  const valPool = [];
  const notes = [];
  const agpByClockMs = new Map();

  const xMin = new Date(2000, 0, 1, 0, 0, 0).getTime();
  const xMax = new Date(2000, 0, 1, 23, 59, 0).getTime();

  if (activeDays < 3) {
    notes.push(`当前仅选 ${activeDays} 天，按逐日走线与平时中位线对照显示`);
    const fr = state.fullDateRange || {};
    const baseP50 = (state.useQcFiltered ? fr.baseline_agp_p50_qc : fr.baseline_agp_p50) || [];
    if (baseP50.length) {
      baseP50.forEach((r) => valPool.push(r.p50));
      series.push({
        name: "平时中位线",
        type: "line",
        data: baseP50.map((r) => [buildClockMs(r.label), r.p50]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { color: "#94a3b8", width: 1.7, type: "dashed" },
        itemStyle: { color: "#94a3b8" },
      });
    }

    const segPts = state.data.points || [];
    const segArtSet = new Set(ana.qc_report.artifact_timestamps || []);
    const scopedPts = segPts.filter((p) => !(state.useQcFiltered && segArtSet.has(p.t)));

    const byDay = new Map();
    for (const p of scopedPts) {
      const d = p.t.slice(0, 10);
      if (!byDay.has(d)) byDay.set(d, []);
      byDay.get(d).push(p);
    }
    const palette = ["#0f766e", "#0284c7", "#d97706"];
    let cIdx = 0;
    for (const [dayStr, dPts] of byDay.entries()) {
      const lineArr = [];
      for (let i = 0; i < dPts.length; i++) {
        if (i > 0) {
          const dt = (parseTsMs(dPts[i].t) - parseTsMs(dPts[i - 1].t)) / 60000;
          if (dt > 60) lineArr.push([buildClockMs(dPts[i - 1].t.slice(11, 16)) + 60000, null]);
        }
        lineArr.push([buildClockMs(dPts[i].t.slice(11, 16)), dPts[i].g]);
        valPool.push(dPts[i].g);
      }
      const col = palette[cIdx % palette.length];
      series.push({
        name: dayStr.slice(5),
        type: "line",
        data: lineArr,
        showSymbol: false,
        connectNulls: false,
        lineStyle: { color: col, width: 2.0 },
        itemStyle: { color: col },
      });
      cIdx++;
    }
  } else {
    agpRows.forEach((r) => {
      const t = buildClockMs(r.label);
      agpByClockMs.set(t, r);
      valPool.push(r.p05, r.p95);
    });
    series.push(
      {
        name: "_outer_base",
        type: "line",
        stack: "agpOuter",
        data: agpRows.map((r) => [buildClockMs(r.label), r.p05]),
        showSymbol: false,
        smooth: 0.35,
        silent: true,
        lineStyle: { opacity: 0 },
        tooltip: { show: false },
      },
      {
        name: "5%–95% 区间",
        type: "line",
        stack: "agpOuter",
        data: agpRows.map((r) => [buildClockMs(r.label), Number((r.p95 - r.p05).toFixed(2))]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { color: "rgba(15, 118, 110, 0.25)", width: 1, type: "dotted" },
        areaStyle: { color: "rgba(15, 118, 110, 0.09)" },
        itemStyle: { color: "rgba(15, 118, 110, 0.35)" },
      },
      {
        name: "_inner_base",
        type: "line",
        stack: "agpInner",
        data: agpRows.map((r) => [buildClockMs(r.label), r.p25]),
        showSymbol: false,
        smooth: 0.35,
        silent: true,
        lineStyle: { opacity: 0 },
        tooltip: { show: false },
      },
      {
        name: "25%–75% 常规带",
        type: "line",
        stack: "agpInner",
        data: agpRows.map((r) => [buildClockMs(r.label), Number((r.p75 - r.p25).toFixed(2))]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { width: 0 },
        areaStyle: { color: "rgba(15, 118, 110, 0.22)" },
        itemStyle: { color: "rgba(15, 118, 110, 0.45)" },
      },
      {
        name: "中位数",
        type: "line",
        data: agpRows.map((r) => [buildClockMs(r.label), r.p50]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { color: "#0f766e", width: 2.5 },
        itemStyle: { color: "#0f766e" },
      }
    );
  }

  const cmp = state.compareData;
  if (state.overlayCompareOnAgp && cmp && cmp.compared && cmp.a_agp_p50 && cmp.b_agp_p50) {
    cmp.a_agp_p50.forEach((r) => valPool.push(r.p50));
    cmp.b_agp_p50.forEach((r) => valPool.push(r.p50));
    series.push(
      {
        name: `时段A中位 (${cmp.a_period})`,
        type: "line",
        data: cmp.a_agp_p50.map((r) => [buildClockMs(r.label), r.p50]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { color: "#0284c7", width: 2.1 },
        itemStyle: { color: "#0284c7" },
      },
      {
        name: `时段B中位 (${cmp.b_period})`,
        type: "line",
        data: cmp.b_agp_p50.map((r) => [buildClockMs(r.label), r.p50]),
        showSymbol: false,
        smooth: 0.35,
        lineStyle: { color: "#64748b", width: 1.9, type: "dashed" },
        itemStyle: { color: "#64748b" },
      }
    );
    notes.push(`已叠加周期对比中位线（A ${cmp.a_period} vs B ${cmp.b_period}）`);
  }

  if (noteBar) {
    if (notes.length) {
      noteBar.textContent = notes.join(" · ");
      noteBar.classList.remove("hidden");
    } else {
      noteBar.classList.add("hidden");
    }
  }

  const [yMin, yMax] = computeClinicalYRange(valPool);
  const minVal = valPool.length ? Math.min(...valPool) : 5.0;
  const maxVal = valPool.length ? Math.max(...valPool) : 8.0;

  const markLineData = [
    { yAxis: 3.9, lineStyle: { color: "#d97706", width: 1, type: "dotted" }, label: { formatter: "3.9", color: "#b45309", fontSize: 10.5 } },
    { yAxis: 10.0, lineStyle: { color: "#dc2626", width: 1, type: "dotted" }, label: { formatter: "10.0", color: "#dc2626", fontSize: 10.5 } },
  ];
  if (minVal < 3.9) {
    markLineData.push({ yAxis: 3.0, lineStyle: { color: "#b91c1c", width: 1, type: "dashed" }, label: { formatter: "3.0", color: "#b91c1c", fontSize: 10.5 } });
  }
  if (maxVal > 12.5) {
    markLineData.push({ yAxis: 13.9, lineStyle: { color: "#991b1b", width: 1, type: "dashed" }, label: { formatter: "13.9", color: "#991b1b", fontSize: 10.5 } });
  }

  if (series.length) {
    series[series.length - 1].markArea = {
      silent: true,
      data: [[{ yAxis: 3.9, itemStyle: { color: "rgba(15, 118, 110, 0.055)" } }, { yAxis: 10.0 }]],
    };
    series[series.length - 1].markLine = {
      silent: true,
      symbol: "none",
      data: markLineData,
    };
  }

  const legendNames = series.map((s) => s.name).filter((n) => !n.startsWith("_"));

  const option = {
    animation: false,
    textStyle: { fontFamily: "IBM Plex Sans, PingFang SC, sans-serif", color: "#475569" },
    grid: { left: 48, right: 34, top: 54, bottom: 38 },
    legend: {
      top: 2,
      left: 0,
      data: legendNames,
      itemWidth: 14,
      itemHeight: 8,
      textStyle: { fontSize: 12, color: "#475569" },
    },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "line", lineStyle: { color: "#94a3b8", type: "dashed" } },
      backgroundColor: "rgba(255,255,255,0.96)",
      borderColor: "#cbd5e1",
      borderWidth: 1,
      textStyle: { color: "#0f172a", fontSize: 12 },
      formatter: (params) => {
        const list = (Array.isArray(params) ? params : [params]).filter((p) => !String(p.seriesName || "").startsWith("_"));
        if (!list.length) return "";
        const tMs = list[0].value[0];
        const hhmm = `${String(new Date(tMs).getHours()).padStart(2, "0")}:${String(new Date(tMs).getMinutes()).padStart(2, "0")}`;
        const lines = [`<b>${hhmm}</b>`];
        const row = agpByClockMs.get(tMs);
        if (row && activeDays >= 3) {
          lines.push(`中位数：<b>${fmt1(row.p50)}</b> mmol/L`);
          lines.push(`25%–75%：${fmt1(row.p25)} – ${fmt1(row.p75)}`);
          lines.push(`5%–95%：${fmt1(row.p05)} – ${fmt1(row.p95)}`);
          list.filter((p) => String(p.seriesName).startsWith("时段")).forEach((p) => {
            lines.push(`${escapeHtml(p.seriesName)}：${fmt1(p.value[1])} mmol/L`);
          });
        } else {
          list.forEach((p) => {
            if (p.value && p.value[1] != null) {
              lines.push(`${escapeHtml(p.seriesName)}：<b>${fmt1(p.value[1])}</b> mmol/L`);
            }
          });
        }
        return lines.join("<br>");
      },
    },
    xAxis: {
      type: "time",
      min: xMin,
      max: xMax,
      interval: 2 * 3600 * 1000,
      axisLine: { lineStyle: { color: "#e2e8f0" } },
      axisLabel: {
        color: "#475569",
        fontSize: 11.5,
        formatter: (v) => `${String(new Date(v).getHours()).padStart(2, "0")}:${String(new Date(v).getMinutes()).padStart(2, "0")}`,
      },
      splitLine: { show: true, lineStyle: { color: "#f1f5f9" } },
    },
    yAxis: {
      type: "value",
      name: "mmol/L",
      nameGap: 10,
      nameTextStyle: { color: "#64748b", fontSize: 11 },
      min: yMin,
      max: yMax,
      axisLabel: { color: "#475569", fontSize: 11.5 },
      splitLine: { lineStyle: { color: "#f1f5f9" } },
    },
    series,
  };

  state.isProgrammaticZoom = true;
  inst.setOption(option, true);
  setTimeout(() => { state.isProgrammaticZoom = false; }, 60);
}

function buildSparkSvg(pts, yMin, yMax) {
  const W = 240;
  const H = 58;
  const padT = 4;
  const padB = 4;
  const innerH = H - padT - padB;
  const toX = (mod) => (Math.max(0, Math.min(1440, mod)) / 1440) * W;
  const toY = (g) => {
    const clamped = Math.max(yMin, Math.min(yMax, g));
    return padT + ((yMax - clamped) / (yMax - yMin)) * innerH;
  };
  const bandTop = toY(10.0).toFixed(1);
  const bandBot = toY(3.9).toFixed(1);
  const bandH = Math.max(1, Number(bandBot) - Number(bandTop)).toFixed(1);

  let pathsHtml = "";
  if (pts && pts.length) {
    const colorOf = (g) => (g < 3.9 ? "#dc2626" : g > 10.0 ? "#d97706" : "#0f766e");
    const segs = { "#0f766e": [], "#dc2626": [], "#d97706": [] };
    for (let i = 1; i < pts.length; i++) {
      const [m0, g0] = pts[i - 1];
      const [m1, g1] = pts[i];
      if (m1 - m0 > 60) continue;
      const col = colorOf((g0 + g1) / 2);
      segs[col].push(`M${toX(m0).toFixed(1)},${toY(g0).toFixed(1)}L${toX(m1).toFixed(1)},${toY(g1).toFixed(1)}`);
    }
    for (const [col, dList] of Object.entries(segs)) {
      if (dList.length) {
        pathsHtml += `<path d="${dList.join("")}" fill="none" stroke="${col}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />`;
      }
    }
    if (pts.length === 1) {
      pathsHtml += `<circle cx="${toX(pts[0][0]).toFixed(1)}" cy="${toY(pts[0][1]).toFixed(1)}" r="2" fill="${colorOf(pts[0][1])}" />`;
    }
  }

  return `<svg class="daily-spark-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-hidden="true">
    <rect x="0" y="${bandTop}" width="${W}" height="${bandH}" fill="rgba(15, 118, 110, 0.08)" />
    <line x1="0" y1="${bandTop}" x2="${W}" y2="${bandTop}" stroke="rgba(217, 119, 6, 0.35)" stroke-width="0.7" stroke-dasharray="2,2" />
    <line x1="0" y1="${bandBot}" x2="${W}" y2="${bandBot}" stroke="rgba(220, 38, 38, 0.35)" stroke-width="0.7" stroke-dasharray="2,2" />
    ${pathsHtml}
  </svg>`;
}

function renderDailyOverview() {
  const grid = document.getElementById("dailyOverviewGrid");
  if (!grid || !state.fullDateRange) return;
  const days = state.fullDateRange.daily_overview || [];
  const segs = state.fullDateRange.segments || [];
  if (!days.length) {
    grid.innerHTML = `<div class="empty-table">暂无每日数据</div>`;
    return;
  }

  const allMax = days.map((d) => (state.useQcFiltered ? d.qc.max_mmol : d.raw.max_mmol)).filter((v) => v != null);
  const allMin = days.map((d) => (state.useQcFiltered ? d.qc.min_mmol : d.raw.min_mmol)).filter((v) => v != null);
  const [yMin, yMax] = computeClinicalYRange([...allMax, ...allMin]);

  const winS = state.windowStart || state.fullDateRange.min_date;
  const winE = state.windowEnd || state.fullDateRange.max_date;

  let html = "";
  let lastSegIdx = null;
  for (const d of days) {
    if (segs.length >= 2 && d.segment_index !== lastSegIdx) {
      const segObj = segs.find((s) => s.index === d.segment_index);
      if (segObj) {
        html += `<div class="daily-segment-heading">${escapeHtml(segObj.label)}</div>`;
      }
      lastSegIdx = d.segment_index;
    }
    const stat = state.useQcFiltered ? d.qc : d.raw;
    const tir = stat.tir_pct ?? 0;
    const tirCls = tir >= 70 ? "ok" : tir >= 50 ? "warn" : "danger";
    const inWin = state.windowSize !== "all" && d.date >= winS && d.date <= winE;
    const hasLow = (stat.tbr_pct || 0) > 0;
    const hasHigh = (stat.tar_pct || 0) > 0;
    const rangeTxt =
      stat.min_mmol != null && stat.max_mmol != null
        ? `${fmt1(stat.min_mmol)}–${fmt1(stat.max_mmol)}`
        : "—";

    html += `
      <button type="button" class="daily-card ${inWin ? "is-in-window" : ""}" data-daily-date="${d.date}" data-daily-seg="${d.segment_index}">
        <div class="daily-card-head">
          <span class="daily-card-date">${d.date.slice(5)} ${getWeekdayZh(d.date)}</span>
          <span class="daily-card-tir ${tirCls}">${Math.round(tir)}%</span>
        </div>
        ${buildSparkSvg(stat.pts, yMin, yMax)}
        <div class="daily-card-foot">
          <span>${rangeTxt} mmol/L</span>
          <span class="daily-card-dots">
            ${hasLow ? `<span class="dot dot-danger" title="当天有偏低"></span>` : ""}
            ${hasHigh ? `<span class="dot dot-warn" title="当天有偏高"></span>` : ""}
          </span>
        </div>
      </button>`;
  }

  grid.innerHTML = html;
  grid.querySelectorAll("[data-daily-date]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.chartMode = "series";
      syncChartModeButtons();
      selectSingleDay(btn.dataset.dailyDate);
    });
  });
}

/* TAB 2: Brief (auto-prefetched on data change, preserved across tab switches) */
function renderBriefResult(json, key, viewMode = state.briefView) {
  const doc = document.getElementById("briefDocument");
  state.lastBrief = json;
  state.lastBriefKey = key;

  const rm = state.data.analysis.raw_metrics;
  const titleMap = {
    doctor: "诊前血糖整理单（医生版）",
    family: "家属照护摘要",
  };
  const title = titleMap[viewMode] || titleMap.doctor;
  const sheetHead = `
    <div class="sheet-header">
      <div class="sheet-doc-title">${title}</div>
      <div class="sheet-doc-meta">${rm.start.slice(0, 10)} 至 ${rm.end.slice(0, 10)}</div>
    </div>`;
  doc.innerHTML = sheetHead + renderClinicalMarkdown(json.markdown);
}

function fetchAndCacheSingleBrief(viewMode, force = false) {
  const key = buildBriefCacheKey(viewMode);
  if (!force) {
    const cached = getCachedBrief(key);
    if (cached) return Promise.resolve({ key, json: cached });
    if (briefInFlight.has(key)) return briefInFlight.get(key);
  }
  const payload = {
    dataset_id: state.datasetId,
    target_profile: state.targetProfile,
    start_date: state.windowStart,
    end_date: state.windowEnd,
    use_qc_filtered: state.useQcFiltered,
    view_mode: viewMode,
    patient_notes: getSavedVisitNotes(state.datasetId),
    ...getLlmPayload(),
  };
  const reqPromise = fetch("/api/brief", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  })
    .then((res) => res.json())
    .then((json) => {
      if (json && !json.error) {
        setCachedBrief(key, json);
      }
      return { key, json };
    })
    .finally(() => {
      if (briefInFlight.get(key) === reqPromise) {
        briefInFlight.delete(key);
      }
    });
  briefInFlight.set(key, reqPromise);
  return reqPromise;
}

async function prefetchAllBriefs(force = false) {
  if (!state.data || !state.data.analysis || !state.datasetId || !getLlmPayload().api_key) return;
  const mode = state.briefPrefetchMode || "active_only";
  if (mode === "on_demand" && !force) return;
  const tok = ++briefPrefetchToken;
  const ordered =
    mode === "all"
      ? [state.briefView, ...BRIEF_VIEWS.filter((v) => v !== state.briefView)]
      : [state.briefView];
  await Promise.allSettled(
    ordered.map(async (viewMode) => {
      try {
        const res = await fetchAndCacheSingleBrief(viewMode, force);
        if (
          tok === briefPrefetchToken &&
          state.activeTab === "brief" &&
          state.briefView === viewMode &&
          res &&
          res.json &&
          !res.json.error &&
          buildBriefCacheKey(viewMode) === res.key &&
          state.lastBriefKey !== res.key
        ) {
          renderBriefResult(res.json, res.key, viewMode);
        }
      } catch {}
    })
  );
}

async function loadBrief(force = false) {
  const doc = document.getElementById("briefDocument");
  if (!state.data || !state.data.analysis) {
    doc.innerHTML = `<div class="empty-table">暂无数据</div>`;
    return;
  }
  if (!getLlmPayload().api_key) {
    state.lastBrief = null;
    state.lastBriefKey = "";
    doc.innerHTML = `<div class="empty-table">请先在左侧「设置」中填写接口密钥 (API Key)，填写后将自动生成双视角简报。</div>`;
    return;
  }
  const viewMode = state.briefView;
  const key = buildBriefCacheKey(viewMode);
  if (!force) {
    if (state.lastBriefKey === key && state.lastBrief) {
      return;
    }
    const cached = getCachedBrief(key);
    if (cached) {
      renderBriefResult(cached, key, viewMode);
      return;
    }
  }
  doc.innerHTML = `<div class="skeleton-line w-60"></div><div class="skeleton-line w-90"></div><div class="skeleton-line w-75"></div>`;
  const btn = document.getElementById("refreshBriefBtn");
  btn.disabled = true;
  try {
    const { key: resKey, json } = await fetchAndCacheSingleBrief(viewMode, force);
    if (json.error) {
      if (buildBriefCacheKey(viewMode) === key) {
        doc.innerHTML = `<div class="empty-table">${escapeHtml(json.error)}</div>`;
      }
      return;
    }
    if (buildBriefCacheKey(state.briefView) === resKey) {
      renderBriefResult(json, resKey, state.briefView);
    }
  } finally {
    btn.disabled = false;
  }
}

/* TAB 3: Q&A (ephemeral chat memory, follows active window) */
function renderQaEmptyGreeting() {
  const feed = document.getElementById("chatFeed");
  if (!feed) return;
  if (feed.querySelector(".msg")) return;
  const greeting = (state.qaStartersData && state.qaStartersData.greeting) || "";
  if (greeting) {
    feed.innerHTML = `<div class="empty-chat-greeting">${escapeHtml(greeting)}</div>`;
  } else {
    feed.innerHTML = "";
  }
}

async function loadQaStarters() {
  const bar = document.getElementById("qaPromptBar");
  if (!bar) return;
  const params = new URLSearchParams({
    dataset_id: state.datasetId || "",
    target_profile: state.targetProfile || "adult_standard",
  });
  if (state.windowStart) params.set("start_date", state.windowStart);
  if (state.windowEnd) params.set("end_date", state.windowEnd);
  try {
    const res = await fetch(`/api/qa/starters?${params.toString()}`);
    const json = await res.json();
    state.qaStartersData = json;
    const starters = Array.isArray(json.starters) ? json.starters : [];
    bar.innerHTML = starters
      .map(
        (s) =>
          `<button type="button" class="chip-btn qa-chip" data-q="${escapeHtml(s.query)}" title="${escapeHtml(s.query)}">${escapeHtml(s.label)}</button>`
      )
      .join("");
    bar.querySelectorAll(".qa-chip").forEach((btn) => {
      btn.addEventListener("click", () => sendQa(btn.dataset.q));
    });
    renderQaEmptyGreeting();
  } catch {
    bar.innerHTML = "";
  }
}

function appendChatMessage(role, contentHtml, extraHtml = "") {
  const feed = document.getElementById("chatFeed");
  const greet = feed.querySelector(".empty-chat-greeting");
  if (greet) greet.remove();
  const wrap = document.createElement("div");
  wrap.className = `msg ${role === "user" ? "msg-user" : "msg-assistant"}`;
  wrap.innerHTML = contentHtml + extraHtml;
  feed.appendChild(wrap);
  feed.scrollTop = feed.scrollHeight;
  return wrap;
}

function buildQaFollowupBarHtml(followUps) {
  if (!Array.isArray(followUps) || !followUps.length) return "";
  return `<div class="qa-followup-bar">${followUps
    .slice(0, 2)
    .map(
      (q) =>
        `<button type="button" class="qa-followup-chip" data-fq="${escapeHtml(q)}">${escapeHtml(q)}</button>`
    )
    .join("")}</div>`;
}

function bindQaFollowupButtons(container) {
  container.querySelectorAll(".qa-followup-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.dataset.fq;
      container.querySelectorAll(".qa-followup-chip").forEach((x) => (x.disabled = true));
      sendQa(q);
    });
  });
}

async function sendQa(query, resolvedScope = null, displayLabel = null) {
  if (!getLlmPayload().api_key) {
    appendChatMessage("assistant", "<p>请先在左侧「设置」中填写接口密钥 (API Key) 后再提问。</p>");
    return;
  }
  const effectiveScope = resolvedScope || state.resolvedScope;
  if (resolvedScope) {
    state.resolvedScope = resolvedScope;
  }
  appendChatMessage("user", escapeHtml(displayLabel || query));
  const placeholder = appendChatMessage(
    "assistant",
    `<div class="skeleton-line w-60"></div><div class="skeleton-line w-90"></div>`
  );

  const res = await fetch("/api/qa", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_id: state.datasetId,
      target_profile: state.targetProfile,
      start_date: state.windowStart,
      end_date: state.windowEnd,
      query,
      resolved_scope: effectiveScope,
      history: state.chatHistory.slice(-12),
      proactive_rounds_used: state.proactiveRoundsUsed,
      ...getLlmPayload(),
    }),
  });
  const json = await res.json();
  if (json.error) {
    placeholder.innerHTML = `<p>${escapeHtml(json.error)}</p>`;
    return;
  }

  if (Number.isFinite(Number(json.proactive_rounds_used))) {
    state.proactiveRoundsUsed = Number(json.proactive_rounds_used);
  }

  let extra = "";
  if (json.status === "needs_clarification" && json.clarification) {
    state.pendingClarQuery = query;
    extra = `<div class="clar-options">${json.clarification.options
      .map(
        (opt, idx) =>
          `<button type="button" class="btn btn-secondary btn-sm clar-btn" data-idx="${idx}">${escapeHtml(opt.label)}</button>`
      )
      .join("")}</div>`;
    placeholder.innerHTML = renderClinicalMarkdown(json.answer) + extra;
    placeholder.querySelectorAll(".clar-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const opt = json.clarification.options[Number(b.dataset.idx)];
        placeholder.querySelectorAll(".clar-btn").forEach((x) => (x.disabled = true));
        sendQa(state.pendingClarQuery || query, opt.scope, opt.label);
      });
    });
  } else {
    state.chatHistory.push({ role: "user", content: displayLabel || query });
    state.chatHistory.push({ role: "assistant", content: json.answer || "" });
    if (state.chatHistory.length > 12) {
      state.chatHistory = state.chatHistory.slice(-12);
    }

    const pq = json.proactive_question;
    const fus = Array.isArray(json.follow_ups) ? json.follow_ups.slice(0, 2) : [];
    const noteCand = json.note_candidate ? String(json.note_candidate).trim() : "";
    const noteMeta = json.note_candidate_meta || { content: noteCand, category: "其他", source: "user", status: "active" };
    const memConflict = json.memory_conflict || null;
    const obsCand = json.observation_candidate || null;

    let guidanceHtml = "";
    if (pq && pq.text && Array.isArray(pq.options) && pq.options.length) {
      guidanceHtml = `
        <div class="qa-proactive-box">
          <div class="qa-proactive-text">${escapeHtml(pq.text)}</div>
          <div class="qa-proactive-opts">
            ${pq.options
              .map(
                (opt, idx) =>
                  `<button type="button" class="btn btn-secondary btn-sm pq-opt-btn" data-idx="${idx}">${escapeHtml(opt.label)}</button>`
              )
              .join("")}
            <button type="button" class="btn-link-accent pq-skip-btn">跳过</button>
          </div>
        </div>
        <div class="qa-followup-slot hidden">${buildQaFollowupBarHtml(fus)}</div>`;
    } else if (fus.length) {
      guidanceHtml = buildQaFollowupBarHtml(fus);
    }

    let noteHtml = "";
    if (memConflict && memConflict.existing_note && memConflict.candidate) {
      noteHtml = `
        <div class="qa-conflict-box">
          <div class="qa-proactive-text">${escapeHtml(memConflict.reason)}（旧记录：${escapeHtml(memConflict.existing_note.content)}）</div>
          <div class="qa-proactive-opts">
            <button type="button" class="btn btn-secondary btn-sm mem-cf-temp">标为临时变化</button>
            <button type="button" class="btn btn-secondary btn-sm mem-cf-replace">替换旧记录</button>
            <button type="button" class="btn-link-accent mem-cf-skip">不更新</button>
          </div>
        </div>`;
    } else if (noteCand) {
      noteHtml = `<div class="qa-note-bar"><button type="button" class="qa-note-save-btn">记入个人记忆：「${escapeHtml(noteCand)}」</button></div>`;
    }
    const obsHtml = obsCand
      ? `<div class="qa-note-bar"><button type="button" class="qa-obs-save-btn">加入观察项：${escapeHtml(obsCand.slot || "")}血糖变化</button></div>`
      : "";

    const g = json.guardrail_report || {};
    const u = json.llm_usage || { cost_cny: 0, latency_ms: 0 };
    const traceHtml = `
      <details class="trace-details">
        <summary>依据</summary>
        <pre class="code-block">${escapeHtml(JSON.stringify({ mode: json.mode, tools_called: json.tools_called, retries: json.retries, fail_closed: json.fail_closed_triggered, cost_cny: u.cost_cny, guardrail_report: g }, null, 2))}</pre>
      </details>`;
    placeholder.innerHTML = renderClinicalMarkdown(json.answer) + guidanceHtml + noteHtml + obsHtml + traceHtml;

    if (pq && pq.text && Array.isArray(pq.options) && pq.options.length) {
      const box = placeholder.querySelector(".qa-proactive-box");
      placeholder.querySelectorAll(".pq-opt-btn").forEach((b) => {
        b.addEventListener("click", () => {
          const opt = pq.options[Number(b.dataset.idx)];
          placeholder.querySelectorAll(".pq-opt-btn, .pq-skip-btn").forEach((x) => (x.disabled = true));
          sendQa(opt.reply, null, opt.label);
        });
      });
      const skipBtn = placeholder.querySelector(".pq-skip-btn");
      if (skipBtn) {
        skipBtn.addEventListener("click", () => {
          if (box) box.classList.add("hidden");
          const slot = placeholder.querySelector(".qa-followup-slot");
          if (slot) slot.classList.remove("hidden");
        });
      }
    }
    bindQaFollowupButtons(placeholder);

    if (memConflict && memConflict.existing_note && memConflict.candidate) {
      const cfBox = placeholder.querySelector(".qa-conflict-box");
      const saveMem = async (payload) => {
        const nr = await fetch("/api/person_notes", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, ...payload }),
        });
        const nj = await nr.json();
        if (nj.ok) {
          state.personNotes = nj.notes || [];
          renderPersonNotes();
          invalidatePersonBriefCache(state.datasetId);
          if (cfBox) cfBox.innerHTML = `<span class="inline-meta">已更新个人记忆</span>`;
        }
      };
      placeholder.querySelector(".mem-cf-temp")?.addEventListener("click", () => {
        saveMem({ ...memConflict.candidate, category: "临时变化", status: "temporary" });
      });
      placeholder.querySelector(".mem-cf-replace")?.addEventListener("click", () => {
        saveMem({ ...memConflict.candidate, replace_note_id: memConflict.existing_note.note_id, status: "active" });
      });
      placeholder.querySelector(".mem-cf-skip")?.addEventListener("click", () => {
        if (cfBox) cfBox.classList.add("hidden");
      });
    }

    const saveBtn = placeholder.querySelector(".qa-note-save-btn");
    if (saveBtn && noteCand) {
      saveBtn.addEventListener("click", async () => {
        saveBtn.disabled = true;
        try {
          const nr = await fetch("/api/person_notes", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ dataset_id: state.datasetId, ...noteMeta }),
          });
          const nj = await nr.json();
          if (nj.ok) {
            state.personNotes = nj.notes || [];
            renderPersonNotes();
            invalidatePersonBriefCache(state.datasetId);
            if (state.activeTab === "brief") loadBrief(false);
            prefetchAllBriefs(false);
            saveBtn.textContent = "已记入个人记忆";
          } else {
            saveBtn.disabled = false;
          }
        } catch {
          saveBtn.disabled = false;
        }
      });
    }
    const obsSaveBtn = placeholder.querySelector(".qa-obs-save-btn");
    if (obsSaveBtn && obsCand) {
      obsSaveBtn.addEventListener("click", async () => {
        obsSaveBtn.disabled = true;
        const r = await fetch("/api/observations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: state.datasetId,
            slot: obsCand.slot || "",
            title: `${obsCand.slot || ""}血糖变化`,
            description: obsCand.suggestion || "",
            status: "active",
          }),
        });
        const j = await r.json();
        if (j.ok) {
          obsSaveBtn.textContent = "已加入观察";
          loadObservations();
        } else {
          obsSaveBtn.disabled = false;
        }
      });
    }
  }
  const feed = document.getElementById("chatFeed");
  feed.scrollTop = feed.scrollHeight;
}

/* TAB 4: Meals */
function renderMealsTab() {
  if (!state.data || !state.data.analysis) return;
  const rm = state.data.analysis.raw_metrics;
  const ma = state.data.analysis.meal_analysis || { total_meals: 0, aligned_meals: 0, records: [], n_of_1_by_category: [], n_of_1_by_meal_type: [] };

  const timeInput = document.getElementById("mealTimeInput");
  if (!timeInput.value) {
    timeInput.value = state.datasetId === "person_baba" ? "2026-11-25 20:50" : rm.start;
  }

  document.getElementById("mealCountMeta").textContent =
    ma.aligned_meals ? `${ma.aligned_meals} 餐` : "";

  if (!ma.records || ma.records.length === 0) {
    document.getElementById("mealRecordsWrap").innerHTML = `<div class="empty-table">无</div>`;
  } else {
    document.getElementById("mealRecordsWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>时间</th><th>餐次</th><th>内容</th><th>餐前</th><th>峰值</th><th>升幅</th><th>达峰</th><th>分级</th><th>操作</th></tr></thead>
        <tbody>
          ${ma.records
            .map((r) => {
              const dotCls =
                r.impact_tier === "重度升糖"
                  ? "dot-danger"
                  : r.impact_tier === "中度升糖"
                  ? "dot-warn"
                  : r.impact_tier === "轻度平稳"
                  ? "dot-ok"
                  : "dot-neutral";
              const emph = r.impact_tier === "重度升糖" ? "emph-danger" : r.impact_tier === "中度升糖" ? "emph-warn" : "";
              const delBtn =
                r.source === "manual_5s"
                  ? `<button type="button" class="btn-link-danger meal-del-btn" data-id="${escapeHtml(r.meal_id)}">删除</button>`
                  : `<span class="inline-meta">—</span>`;
              const lifeTags = [
                r.exercise ? `<span class="note-tag">${escapeHtml(r.exercise)}</span>` : "",
                r.sleep_note ? `<span class="note-tag">${escapeHtml(r.sleep_note)}</span>` : "",
                r.special_event ? `<span class="note-tag note-tag-temporary">${escapeHtml(r.special_event)}</span>` : "",
              ].filter(Boolean).join("");
              const warnNote =
                r.note_qc && r.note_qc !== "稳态有效对齐"
                  ? `<div class="field-hint">${escapeHtml(r.note_qc)}</div>`
                  : "";
              return `<tr class="${r.aligned ? "row-zoomable" : ""} ${r.impact_tier === "重度升糖" ? "row-alert" : ""}" data-meal-ts="${escapeHtml(r.timestamp)}" data-meal-aligned="${r.aligned ? "1" : "0"}">
                <td class="nowrap">${fmtShortTs(r.timestamp)}</td>
                <td class="nowrap">${escapeHtml(r.meal_type)}</td>
                <td><div>${escapeHtml(r.raw_text)}</div>${lifeTags ? `<div class="meal-life-tags">${lifeTags}</div>` : ""}${warnNote}</td>
                <td class="nowrap">${r.aligned ? fmt1(r.baseline_mmol) : "—"}</td>
                <td class="nowrap"><strong>${r.aligned ? fmt1(r.peak_2h_mmol) : "—"}</strong></td>
                <td class="nowrap">${r.aligned ? `+${fmt1(r.delta_bg_mmol)}` : "—"}</td>
                <td class="nowrap">${r.aligned ? `${r.time_to_peak_min} 分钟` : "—"}</td>
                <td>${statusDot(dotCls, r.impact_tier, emph)}</td>
                <td class="nowrap">${delBtn}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    document.querySelectorAll("#mealRecordsWrap tr.row-zoomable").forEach((tr) => {
      tr.addEventListener("click", (ev) => {
        if (ev.target.closest(".meal-del-btn")) return;
        const startTs = tr.dataset.mealTs;
        const endDate = new Date(parseTsToDate(startTs).getTime() + 120 * 60 * 1000);
        zoomChartToEvent(startTs, fmtDateToTs(endDate), "meal_record");
      });
    });

    document.querySelectorAll(".meal-del-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch("/api/meals/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ dataset_id: state.datasetId, meal_id: btn.dataset.id }),
        });
        invalidatePersonBriefCache(state.datasetId);
        await fetchAndRenderAnalysis(false);
      });
    });
  }

  const renderGroupTable = (rows) => {
    if (!rows || rows.length === 0) {
      return `<div class="empty-table">无</div>`;
    }
    return `
      <table class="data-table">
        <thead><tr><th>分类</th><th>餐数</th><th>均值升幅</th><th>均值峰值</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (c) => `<tr>
              <td class="nowrap"><strong>${escapeHtml(c.group)}</strong></td>
              <td class="nowrap">${c.count}</td>
              <td class="nowrap">+${fmt1(c.mean_delta_bg)}</td>
              <td class="nowrap">${fmt1(c.mean_peak_2h)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  };

  document.getElementById("mealByCategoryWrap").innerHTML = renderGroupTable(ma.n_of_1_by_category);
  document.getElementById("mealByTypeWrap").innerHTML = renderGroupTable(ma.n_of_1_by_meal_type);
}

/* Upload 1-Second Pre-Check Preview */
async function triggerUploadPreview() {
  const fileInput = document.getElementById("uploadDataFile");
  const personInput = document.getElementById("uploadPersonInput");
  const box = document.getElementById("uploadPreviewBox");
  const btn = document.getElementById("uploadSubmitBtn");

  if (!fileInput.files || !fileInput.files.length || !personInput.value.trim()) {
    box.classList.add("hidden");
    box.classList.remove("warn");
    btn.disabled = false;
    return;
  }

  const fd = new FormData();
  fd.append("data_file", fileInput.files[0]);
  fd.append("person_name", personInput.value.trim());

  box.textContent = "预检中...";
  box.classList.remove("hidden", "warn");
  try {
    const res = await fetch("/api/upload/preview", { method: "POST", body: fd });
    const json = await res.json();
    if (!json.ok) {
      box.textContent = json.error || "预检失败";
      box.classList.add("warn");
      btn.disabled = true;
      return;
    }
    const p = json.preview;
    if (p.duplicate_file) {
      box.textContent = `与「${p.person_name}」已存文件「${p.duplicate_filename}」完全重复，无需再次导入。`;
      box.classList.add("warn");
      btn.disabled = true;
      return;
    }
    btn.disabled = false;
    const span = `${p.start_ts.slice(5, 10)} 至 ${p.end_ts.slice(5, 10)}`;
    if (p.will_create_person) {
      box.textContent = `将新建「${p.person_name}」· ${span} · ${p.batch_points.toLocaleString()} 点`;
    } else {
      const dupTxt = p.overlapped_points > 0 ? `，去重 ${p.overlapped_points.toLocaleString()} 点` : "";
      box.textContent = `并入「${p.person_name}」· ${span} · 新增 ${p.added_unique_points.toLocaleString()} 点${dupTxt}`;
    }
  } catch (err) {
    box.textContent = "预检异常";
    box.classList.add("warn");
  }
}

async function exportOverviewPdf() {
  if (!state.data || !state.data.analysis) return;
  const btn = document.getElementById("exportOverviewPdfBtn");
  const hdr = document.getElementById("overviewPrintHeader");
  const chartEl = document.getElementById("cgmChart");
  const bgmDrawer = document.getElementById("bgmDrawer");
  const prevBgmOpen = bgmDrawer ? bgmDrawer.open : false;
  const qcExtraDrawer = document.getElementById("qcExtraDrawer");
  const prevQcExtraOpen = qcExtraDrawer ? qcExtraDrawer.open : false;
  const ana = state.data.analysis;
  const rm = ana.raw_metrics;
  const cur = state.datasets.find((d) => d.id === state.datasetId);
  const personName = (cur && cur.display_name) || state.data.display_name || state.datasetId || "成员";
  const sd = rm.start.slice(0, 10);
  const ed = rm.end.slice(0, 10);
  const daysNum = Math.max(1, (ana.daily_table || []).length || Math.round(rm.span_days));
  const caliberTxt = state.useQcFiltered ? "剔除伪影口径" : "原始全量口径";
  const filename = `${personName}_血糖概览_${sd}_${ed}.pdf`;

  if (hdr) {
    hdr.innerHTML =
      `<div class="overview-print-title">血糖监测概览报告</div>` +
      `<div class="overview-print-meta">成员：${escapeHtml(personName)} · 时段：${escapeHtml(sd)} 至 ${escapeHtml(ed)}（${daysNum} 天）· 目标：${escapeHtml(rm.target_profile_label || "")} · 口径：${caliberTxt}</div>`;
  }

  let tempImg = null;
  const origTitle = document.title;
  document.body.classList.add("print-overview");
  if (bgmDrawer) bgmDrawer.open = true;
  if (qcExtraDrawer) qcExtraDrawer.open = true;
  if (btn) btn.disabled = true;

  try {
    if (state.chartMode !== "daily" && state.echartsInstance && chartEl) {
      const dataUrl = state.echartsInstance.getDataURL({
        type: "png",
        pixelRatio: 2,
        backgroundColor: "#ffffff",
      });
      tempImg = document.createElement("img");
      tempImg.className = "print-chart-img";
      tempImg.src = dataUrl;
      chartEl.parentNode.insertBefore(tempImg, chartEl.nextSibling);
      document.body.classList.add("has-print-chart-img");
    }

    await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 100)));

    if (window.pywebview && window.pywebview.api && window.pywebview.api.save_overview_pdf) {
      const ok = await window.pywebview.api.save_overview_pdf(filename);
      if (ok && btn) {
        const oldTxt = btn.textContent;
        btn.textContent = "已导出";
        setTimeout(() => { btn.textContent = oldTxt; }, 1600);
      }
    } else {
      document.title = filename.replace(/\.pdf$/i, "");
      window.print();
    }
  } finally {
    document.title = origTitle;
    document.body.classList.remove("print-overview", "has-print-chart-img");
    if (bgmDrawer) bgmDrawer.open = prevBgmOpen;
    if (qcExtraDrawer) qcExtraDrawer.open = prevQcExtraOpen;
    if (tempImg && tempImg.parentNode) tempImg.parentNode.removeChild(tempImg);
    if (btn) btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  loadSavedLlmConfig();

  document.getElementById("datasetSelect").addEventListener("change", (e) => {
    state.datasetId = e.target.value;
    state.chatHistory = [];
    state.resolvedScope = null;
    state.proactiveRoundsUsed = 0;
    const cur = state.datasets.find((d) => d.id === state.datasetId);
    if (cur && cur.target_profile) {
      state.targetProfile = cur.target_profile;
      syncTargetButtons();
    }
    syncUploadPersonDefault();
    syncVisitNotesUi();
    fetchAndRenderAnalysis(true);
  });

  document.getElementById("compareDrawer").addEventListener("toggle", () => {
    fetchAndRenderComparison();
  });

  document.getElementById("compareDaysSelect").addEventListener("change", (e) => {
    const customInput = document.getElementById("compareCustomDays");
    const isCustom = e.target.value === "custom";
    customInput.classList.toggle("hidden", !isCustom);
    if (!isCustom) customInput.value = e.target.value;
    clampCompareStartsForDuration();
    updateCompareEndLabels();
    fetchAndRenderComparison();
  });

  document.getElementById("compareCustomDays").addEventListener("change", () => {
    clampCompareStartsForDuration();
    updateCompareEndLabels();
    fetchAndRenderComparison();
  });

  document.getElementById("compareAStart").addEventListener("change", (e) => {
    state.compareAStart = e.target.value;
    updateCompareEndLabels();
    fetchAndRenderComparison();
  });

  document.getElementById("compareBStart").addEventListener("change", (e) => {
    state.compareBStart = e.target.value;
    updateCompareEndLabels();
    fetchAndRenderComparison();
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.targetProfile = btn.dataset.profile;
      syncTargetButtons();
      if (state.datasetId) {
        fetch("/api/profiles/target", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ person_id: state.datasetId, target_profile: state.targetProfile }),
        }).catch(() => {});
        const cur = state.datasets.find((d) => d.id === state.datasetId);
        if (cur) cur.target_profile = state.targetProfile;
      }
      await fetchAndRenderAnalysis(false);
    });
  });

  document.getElementById("qcArtifactBtn").addEventListener("click", () => {
    state.useQcFiltered = !state.useQcFiltered;
    sendTelemetry("qc_caliber_toggled", { dataset_id: state.datasetId, use_qc_filtered: state.useQcFiltered });
    if (state.data && state.data.analysis) renderQcTab();
    fetchAndRenderComparison();
    if (state.activeTab === "brief") loadBrief(false);
    prefetchAllBriefs(false);
  });

  document.getElementById("apiKeyInput").addEventListener("input", saveLlmConfig);
  document.getElementById("baseUrlInput").addEventListener("input", saveLlmConfig);
  document.getElementById("modelInput").addEventListener("input", saveLlmConfig);
  ["apiKeyInput", "baseUrlInput", "modelInput"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      saveLlmConfig();
      prefetchAllBriefs(false);
    });
  });

  document.getElementById("deletePersonBtn").addEventListener("click", async () => {
    const cur = state.datasets.find((d) => d.id === state.datasetId);
    if (!cur) return;
    if (!confirm(`确定删除成员「${cur.display_name}」及其全部已存血糖、指尖血和饮食记录吗？`)) {
      return;
    }
    const res = await fetch("/api/profiles/delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ person_id: state.datasetId }),
    });
    const json = await res.json();
    if (json.ok) {
      invalidatePersonBriefCache(state.datasetId);
      state.datasetId = json.next_dataset_id || "";
      state.chatHistory = [];
      state.resolvedScope = null;
      state.proactiveRoundsUsed = 0;
      await loadDatasets();
      await fetchAndRenderAnalysis(true);
    }
  });

  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.dataset.tab));
  });

  document.getElementById("compareOverlayAgp").addEventListener("change", (e) => {
    state.overlayCompareOnAgp = e.target.checked;
    if (state.chartMode === "agp") renderChartView();
  });

  document.querySelectorAll("[data-chart-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.chartMode = btn.dataset.chartMode;
      syncChartModeButtons();
      renderChartView();
    });
  });

  document.querySelectorAll("[data-window-size]").forEach((btn) => {
    btn.addEventListener("click", () => selectWindowSize(btn.dataset.windowSize));
  });

  document.getElementById("timePrevBtn").addEventListener("click", () => stepGlobalTime(-1));
  document.getElementById("timeNextBtn").addEventListener("click", () => stepGlobalTime(1));
  document.getElementById("jumpLatestBtn").addEventListener("click", () => {
    selectWindowSize(state.windowSize === "custom" ? "7" : state.windowSize);
  });

  const pickerTrigger = document.getElementById("timePickerTrigger");
  const pickerPopover = document.getElementById("timePickerPopover");
  if (pickerTrigger && pickerPopover) {
    pickerTrigger.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = pickerPopover.classList.contains("hidden");
      pickerPopover.classList.toggle("hidden", !willOpen);
      pickerTrigger.setAttribute("aria-expanded", willOpen ? "true" : "false");
    });
    pickerPopover.addEventListener("click", (e) => e.stopPropagation());
    document.addEventListener("click", () => closeTimePopover());
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeTimePopover();
    });
  }

  document.getElementById("timeDaySelect").addEventListener("change", (e) => {
    if (e.target.value) selectSingleDay(e.target.value);
  });

  document.getElementById("timeApplyBtn").addEventListener("click", () => {
    const sVal = document.getElementById("timeStartInput").value;
    const eVal = document.getElementById("timeEndInput").value;
    selectCustomSpan(sVal, eVal);
  });

  const exportPdfBtn = document.getElementById("exportOverviewPdfBtn");
  if (exportPdfBtn) {
    exportPdfBtn.addEventListener("click", () => exportOverviewPdf());
  }

  document.getElementById("resetChartViewBtn").addEventListener("click", () => resetChartView());

  document.getElementById("runSkepticBtn").addEventListener("click", async () => {
    if (!getLlmPayload().api_key) {
      const apiBox = document.querySelector(".api-disclosure");
      if (apiBox) apiBox.open = true;
      const keyInput = document.getElementById("apiKeyInput");
      if (keyInput) keyInput.focus();
      const summary = document.getElementById("qcExtraSummary");
      if (summary) summary.textContent = "需先在左侧「设置」填写 API Key";
      return;
    }
    const btn = document.getElementById("runSkepticBtn");
    btn.disabled = true;
    try {
      const res = await fetch("/api/investigations/skeptic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          target_profile: state.targetProfile,
          start_date: state.windowStart,
          end_date: state.windowEnd,
          ...getLlmPayload(),
        }),
      });
      const json = await res.json();
      if (!json.error) {
        state.data.analysis.investigations = json;
        renderInvestigations(json);
      }
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("bgmForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("bgmFormStatus");
    const btn = document.getElementById("bgmSubmitBtn");
    const valStr = document.getElementById("bgmValInput").value.trim();
    if (!valStr) {
      status.textContent = "请填写指尖血数值 (mmol/L)";
      document.getElementById("bgmValInput").focus();
      return;
    }
    btn.disabled = true;
    status.textContent = "";
    try {
      const res = await fetch("/api/bgm", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          timestamp: document.getElementById("bgmTimeInput").value.trim(),
          tag: document.getElementById("bgmTagInput").value,
          bgm_mmol: valStr,
        }),
      });
      const json = await res.json();
      if (json.ok) {
        document.getElementById("bgmValInput").value = "";
        invalidatePersonBriefCache(state.datasetId);
        await fetchAndRenderAnalysis(false);
      } else {
        status.textContent = json.error;
      }
    } finally {
      btn.disabled = false;
    }
  });

  function syncVisitNotesVisibility() {
    const drawer = document.getElementById("visitNotesDrawer");
    if (drawer) drawer.classList.toggle("hidden", state.briefView === "family");
  }
  syncVisitNotesVisibility();

  document.querySelectorAll("[data-brief-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.briefView = btn.dataset.briefView;
      document.querySelectorAll("[data-brief-view]").forEach((b) => {
        const act = b === btn;
        b.classList.toggle("active", act);
        b.setAttribute("aria-checked", String(act));
      });
      syncVisitNotesVisibility();
      loadBrief(false);
    });
  });

  document.getElementById("refreshBriefBtn").addEventListener("click", () => loadBrief(true));

  document.getElementById("saveVisitNotesBtn").addEventListener("click", () => {
    const ta = document.getElementById("visitNotesInput");
    const lines = (ta ? ta.value : "")
      .split("\n")
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 3);
    try {
      localStorage.setItem(getVisitNotesStorageKey(state.datasetId), lines.join("\n"));
    } catch {}
    syncVisitNotesUi();
    if (getLlmPayload().api_key) {
      prefetchAllBriefs(true);
    } else if (state.activeTab === "brief") {
      loadBrief(false);
    }
  });

  document.getElementById("clearVisitNotesBtn").addEventListener("click", () => {
    try {
      localStorage.removeItem(getVisitNotesStorageKey(state.datasetId));
    } catch {}
    syncVisitNotesUi();
    if (getLlmPayload().api_key) {
      prefetchAllBriefs(true);
    } else if (state.activeTab === "brief") {
      loadBrief(false);
    }
  });
  document.getElementById("printBriefBtn").addEventListener("click", () => {
    sendTelemetry("brief_exported", { dataset_id: state.datasetId, view_mode: state.briefView, format: "print" });
    window.print();
  });
  document.getElementById("exportBriefBtn").addEventListener("click", async () => {
    if (!state.lastBrief) return;
    sendTelemetry("brief_exported", { dataset_id: state.datasetId, view_mode: state.briefView, format: "markdown" });
    const fname = `glycobridge_${state.briefView}_${state.datasetId}.md`;
    if (window.pywebview && window.pywebview.api && window.pywebview.api.save_markdown) {
      await window.pywebview.api.save_markdown(fname, state.lastBrief.markdown);
      return;
    }
    const blob = new Blob([state.lastBrief.markdown], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = fname;
    a.click();
  });

  document.getElementById("clearChatBtn").addEventListener("click", () => {
    state.chatHistory = [];
    state.resolvedScope = null;
    state.pendingClarQuery = null;
    state.proactiveRoundsUsed = 0;
    renderQaEmptyGreeting();
  });

  document.getElementById("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = document.getElementById("chatInput");
    const q = input.value.trim();
    if (!q) return;
    input.value = "";
    sendQa(q);
  });

  document.querySelectorAll(".meal-quick-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("mealTimeInput").value = btn.dataset.ts;
      document.getElementById("mealTextInput").value = btn.dataset.txt;
      const d = document.getElementById("mealQuickDrawer");
      if (d) d.open = false;
    });
  });

  document.getElementById("mealForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("mealFormStatus");
    const submitBtn = document.getElementById("mealSubmitBtn");
    submitBtn.disabled = true;
    status.textContent = "";
    try {
      const res = await fetch("/api/meals", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          timestamp: document.getElementById("mealTimeInput").value.trim(),
          raw_text: document.getElementById("mealTextInput").value.trim(),
          ...getLlmPayload(),
        }),
      });
      const json = await res.json();
      if (json.ok) {
        document.getElementById("mealTextInput").value = "";
        invalidatePersonBriefCache(state.datasetId);
        await fetchAndRenderAnalysis(false);
      } else {
        status.textContent = json.error;
      }
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.getElementById("uploadDataFile").addEventListener("change", triggerUploadPreview);
  document.getElementById("uploadPersonInput").addEventListener("input", () => {
    clearTimeout(state.previewTimer);
    state.previewTimer = setTimeout(triggerUploadPreview, 250);
  });

  document.getElementById("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const status = document.getElementById("uploadStatus");
    const box = document.getElementById("uploadPreviewBox");
    status.textContent = "";
    const fd = new FormData(e.target);
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const json = await res.json();
    if (json.ok && json.merge_summary) {
      const ms = json.merge_summary;
      const dupTxt = ms.overlapped_points > 0 ? `，去重 ${ms.overlapped_points.toLocaleString()} 点` : "";
      const prefix = json.created_new_person ? `已建「${json.person_name}」` : `已并入「${json.person_name}」`;
      status.textContent = `${prefix} +${ms.added_unique_points.toLocaleString()} 点${dupTxt}（共 ${ms.batch_count} 段）`;
      box.classList.add("hidden");
      state.datasetId = json.dataset_id;
      invalidatePersonBriefCache(state.datasetId);
      document.getElementById("uploadDataFile").value = "";
      await loadDatasets();
      await fetchAndRenderAnalysis(true);
    } else {
      status.textContent = json.error || "导入失败";
    }
  });

  document.getElementById("personNoteForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const input = document.getElementById("personNoteInput");
    const catSel = document.getElementById("personNoteCategorySelect");
    const content = (input.value || "").trim();
    const category = catSel ? catSel.value : "其他";
    if (!content || !state.datasetId) return;
    const res = await fetch("/api/person_notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: state.datasetId, content, category, status: category === "临时变化" ? "temporary" : "active" }),
    });
    const json = await res.json();
    if (json.ok) {
      input.value = "";
      state.personNotes = json.notes || [];
      renderPersonNotes();
      invalidatePersonBriefCache(state.datasetId);
      if (state.activeTab === "brief") loadBrief(false);
      prefetchAllBriefs(false);
    }
  });

  const visitForm = document.getElementById("doctorVisitForm");
  if (visitForm) {
    const vd = document.getElementById("visitDateInput");
    if (vd && !vd.value) vd.value = new Date().toISOString().slice(0, 10);
    visitForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const visitDate = (document.getElementById("visitDateInput").value || "").trim();
      const doctorFeedback = (document.getElementById("visitFeedbackInput").value || "").trim();
      const nextFocus = (document.getElementById("visitFocusInput").value || "").trim();
      const qs = (document.getElementById("visitNotesInput").value || "")
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      if (!visitDate || !doctorFeedback || !state.datasetId) return;
      const res = await fetch("/api/visits", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: state.datasetId,
          visit_date: visitDate,
          doctor_feedback: doctorFeedback,
          questions: qs,
          next_focus: nextFocus,
        }),
      });
      const json = await res.json();
      if (json.ok) {
        document.getElementById("visitFeedbackInput").value = "";
        document.getElementById("visitFocusInput").value = "";
        invalidatePersonBriefCache(state.datasetId);
        loadVisitsAndCandidates();
      }
    });
  }

  // 全部交互事件就绪后再拉取初始数据，避免加载阶段按钮点击无响应
  await loadDatasets();
  await fetchAndRenderAnalysis(true);
});

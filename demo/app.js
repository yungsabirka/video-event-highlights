/* Video Event Highlights — local demo UI. Plain JS, no build step, no network beyond the local API. */
"use strict";

const COLORS = { "Goal": "#ffc53d", "Substitution": "#5cc8ff", "Corner": "#b48cff", "Shots on target": "#ff6b8a" };
const FALLBACK = ["#2fd18b", "#ff9f5a", "#7aa2ff", "#e879f9"];
const TIMING = [["decode", "Decode", "#5cc8ff"], ["transform", "Resize & normalise", "#7aa2ff"],
  ["extract", "ResNet-18 features", "#b48cff"], ["head", "Temporal head", "#ff6b8a"],
  ["postprocess", "Event selection", "#ffc53d"], ["export", "Clip export", "#2fd18b"], ["startup", "Start-up", "#5f6b7c"]];
const GOAL_TIMING = [["audio", "Audio track", "#5cc8ff"], ["resnet18", "ResNet-18 features", "#7aa2ff"],
  ["x3d_s", "X3D-S features", "#b48cff"], ["slowfast_r50", "SlowFast-R50 features", "#e879f9"],
  ["heads", "Temporal heads", "#ff6b8a"], ["postprocess", "Fusion & event selection", "#ffc53d"],
  ["export", "Clip export", "#2fd18b"], ["startup", "Start-up", "#5f6b7c"]];
const STEPS = {
  prototype: [["starting", "Load model"], ["analysing", "Scan windows"], ["selecting", "Select events"], ["exporting", "Cut clips"]],
  goal: [["starting", "Load models"], ["audio", "Audio track"], ["video", "Video features"], ["selecting", "Fuse & select"], ["exporting", "Cut clips"]],
};
const STAGE_TEXT = { queued: "Waiting in queue", starting: "Loading the models",
  audio: "Scoring the audio track", video: "Extracting video features",
  analysing: "Scanning sliding windows", selecting: "Selecting events", exporting: "Cutting highlight clips",
  finishing: "Saving results", done: "Done", failed: "Analysis failed", cancelled: "Cancelled" };
const PIPELINE = {
  "x3d-audio": [["Sliding windows", "8 s windows every second, 32 s context"], ["Frozen X3D-S", "Kinetics-400 clip features, 4 clips per window"],
    ["Audio branch", "Log-mel spectrogram CNN on the same windows"], ["Score fusion", "Temporal head + audio, weight fixed on 6 matches"],
    ["Highlights", "Frozen threshold, temporal NMS, ±10 s clips"]],
  "fusion": [["Sliding windows", "8 s windows every second, 32 s context"], ["Three frozen extractors", "ResNet-18, X3D-S and SlowFast-R50"],
    ["Four temporal modules", "Fine-tuned on full matches, 3 seeds × 3 folds"], ["Learned fusion", "Logistic regression over 4 models + audio"],
    ["Highlights", "Frozen threshold, temporal NMS, ±10 s clips"]],
  "prototype": [["Sliding windows", "8 s windows every second, 16 frames each"], ["Frozen backbone", "ImageNet ResNet-18 frame features"],
    ["Temporal head", "Per-window scores for 4 event classes"], ["Pilot thresholds", "Tuned on 32 pilot validation windows"],
    ["Highlights", "Thresholds, temporal NMS, ±10 s clips"]],
};

const state = {
  info: null, system: null, jobs: [], library: null, libSplit: "valid", libQuery: "",
  selected: null, lengthSec: 0, startSec: 0,
  jobId: null, poll: null, result: null, resultJobId: null,
  visible: new Set(), focus: null, minScore: 0, showGT: true,
  t0: 0, t1: 1, clip: null, clipSort: "score", hover: null,
};

/* ---------- helpers ---------- */
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const color = (name) => COLORS[name] || FALLBACK[(state.result?.classes.indexOf(name) ?? 0) % FALLBACK.length];
const pad = (n) => String(n).padStart(2, "0");
function clock(ms) {
  const s = Math.max(0, Math.round(ms / 1000)), h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${Math.floor(s / 60)}:${pad(s % 60)}`;
}
function duration(seconds) {
  if (seconds == null || !isFinite(seconds)) return "–";
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`;
  const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min ${pad(s)} s`;
}
const bytes = (n) => n == null ? "–" : n > 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${Math.round(n / 1e6)} MB`;
const num = (n) => Number(n).toLocaleString("en-US");
function parseClock(text) {
  const parts = String(text).trim().split(":").map(Number);
  if (!parts.length || parts.some((p) => !isFinite(p) || p < 0)) return null;
  return parts.reduce((acc, p) => acc * 60 + p, 0);
}
function swatch(name) { return `<span class="sw" style="--c:${color(name)};background:${color(name)}"></span>`; }
function scoreBar(score, name) {
  return `<span class="scorebar" style="--c:${color(name)}"><i style="--w:${Math.round(score * 100)}%"></i>${score.toFixed(2)}</span>`;
}

async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.headers.get("content-type")?.includes("json") ? response.json() : response.text();
}
let toastTimer;
function toast(message, error = false) {
  const node = $("toast");
  node.textContent = message; node.className = "toast" + (error ? " err" : ""); node.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { node.hidden = true; }, 4200);
}

/* ---------- server status & history ---------- */
async function refreshInfo() {
  const pill = $("server-pill");
  try {
    state.info = await api("/api/info");
    const device = (state.info.device || "").toUpperCase();
    if (state.info.running) {
      pill.className = "pill busy";
      $("server-text").textContent = `Analysing${state.info.queued ? ` · ${state.info.queued} queued` : ""}`;
    } else {
      pill.className = "pill ok";
      $("server-text").textContent = `Ready${device ? ` · ${device}` : ""}`;
    }
    $("device-note").textContent = `Runs locally on ${device || "the configured device"} · one video at a time · results are kept in outputs/demo`;
    if (!state.system) {
      state.system = (state.info.systems.find((x) => x.default && x.available) || state.info.systems.find((x) => x.available))?.id || null;
      renderSystems(); renderPipeline();
    }
    applyPreset();
  } catch (_) {
    pill.className = "pill err"; $("server-text").textContent = "Server offline";
  }
}

// #/new?video=<path>&system=<id> opens the start page with a video and a model already chosen.
function applyPreset() {
  const wanted = state.wantSystem;
  if (!wanted || !state.info) return;
  state.wantSystem = null;
  if (systemOf(wanted)?.available && state.system !== wanted) { state.system = wanted; renderSystems(); renderPipeline(); }
}
const systemOf = (id) => state.info?.systems?.find((x) => x.id === id);
const SYSTEM_NAMES = { "x3d-audio": "X3D-S + audio", fusion: "4-model fusion", prototype: "ResNet-18 prototype" };
const systemName = (id) => systemOf(id)?.name || SYSTEM_NAMES[id] || id;
const roughly = (seconds) => seconds < 90 ? `${Math.max(10, Math.round(seconds / 10) * 10)} s` : `${Math.round(seconds / 60)} min`;
function intervalSeconds() {
  const v = state.selected;
  if (!v) return null;
  const total = v.duration_ms / 1000, begin = Math.min(state.startSec, total);
  return Math.max(0, (state.lengthSec ? Math.min(total, begin + state.lengthSec) : total) - begin);
}
function renderSystems() {
  const systems = state.info?.systems || [], span = intervalSeconds();
  $("systems").innerHTML = systems.map((x) => {
    const ref = x.reference, cost = x.seconds_per_video_second;
    const time = cost && span ? `≈ ${roughly(cost * span + 15)} on the GPU` : cost ? `≈ ${roughly(cost * 2700)} per 45-min half on the GPU` : "fast, video only";
    return `<button class="system" role="radio" data-system="${esc(x.id)}" aria-checked="${state.system === x.id}" ${x.available ? "" : "disabled"}
        title="${esc(x.available ? x.description : "Not installed here: " + x.missing.join(", "))}">
      <span class="radio"></span>
      <span class="sys-name">${esc(x.name)}<small>${esc(x.short)}</small></span>
      <span class="sys-f1">${ref ? `F1 ${ref.f1.toFixed(3)} <small>· ${ref.matches} matches</small>` : ""}</span>
      <span class="sys-sub">${esc(x.classes.length > 1 ? `${x.classes.length} classes` : x.classes[0])} · ${esc(x.extractors.join(" + "))}${x.id === "prototype" ? "" : " + audio"} · ${x.available ? time : "not installed here"}</span>
    </button>`;
  }).join("");
}
function renderPipeline() {
  const steps = PIPELINE[state.system] || PIPELINE.prototype;
  $("pipeline-strip").innerHTML = steps.map(([title, text], i) =>
    `<div><span class="ps-num">0${i + 1}</span><strong>${esc(title)}</strong><span>${esc(text)}</span></div>`).join("");
}

function jobTitle(job) {
  if (job.match) return `${job.match.title}`;
  return job.video_name || job.id;
}
function jobSub(job) {
  const half = job.match?.half ? `${job.match.half === 1 ? "1st" : "2nd"} half · ` : "";
  if (job.status === "running") return `${half}${Math.round(job.progress * 100)}% · ${STAGE_TEXT[job.stage] || job.stage}`;
  if (job.status === "queued") return `${half}Waiting in queue`;
  if (job.status === "failed") return `${half}Failed`;
  if (job.status === "cancelled") return `${half}Cancelled`;
  const span = job.duration_seconds ? duration(job.duration_seconds) : "whole video";
  if (job.origin === "earlier") return `${half}${span} · ${job.result_dir.split("/").pop()}`;
  return `${half}${span} · ${systemName(job.system)}`;
}
async function refreshJobs() {
  try { state.jobs = await api("/api/jobs"); } catch (_) { return; }
  const list = $("history");
  $("history-count").textContent = state.jobs.length || "";
  if (!state.jobs.length) { list.innerHTML = `<li class="h-empty">No analyses yet.</li>`; return; }
  list.innerHTML = state.jobs.map((job) => `
    <li><a href="#/job/${esc(job.id)}" class="${job.id === state.jobId ? "active" : ""}" title="${esc(job.video)}">
      <span class="h-dot ${esc(job.status)}"></span>
      <span class="h-title">${esc(jobTitle(job))}</span>
      <span class="h-sub">${esc(jobSub(job))}</span>
    </a></li>`).join("");
}

/* ---------- routing ---------- */
function show(view) {
  for (const id of ["view-new", "view-job", "view-result"]) $(id).hidden = id !== view;
}
async function route() {
  clearTimeout(state.poll);
  const [path, query] = location.hash.split("?");
  const [, page, id] = path.split("/");
  state.viewParams = new URLSearchParams(query || "");
  if (page === "job" && id) {
    state.jobId = decodeURIComponent(id);
    refreshJobs();
    await openJob(state.jobId);
  } else {
    state.jobId = null;
    refreshJobs();
    show("view-new");
    loadLibrary();
    state.wantSystem = state.viewParams.get("system");
    applyPreset();
    const video = state.viewParams.get("video");
    if (video && state.selected?.video !== video) selectVideo(video);
  }
  window.scrollTo({ top: 0 });
}

/* ---------- new analysis ---------- */
async function loadLibrary() {
  if (state.library) return renderLibrary();
  $("library").innerHTML = `<li class="h-empty">Loading match list…</li>`;
  try { state.library = await api("/api/videos"); } catch (error) { state.library = []; toast(error.message, true); }
  renderLibrary();
}
function renderLibrary() {
  const query = state.libQuery.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = state.library.filter((v) => (state.libSplit === "all" || v.split === state.libSplit)
    && query.every((q) => `${v.title} ${v.league} ${v.season} ${v.date}`.toLowerCase().includes(q)));
  const shown = matches.slice(0, 150);
  $("library").innerHTML = shown.length ? shown.map((v) => `
    <li><button data-video="${esc(v.video)}" aria-pressed="${state.selected?.video === v.video}">
      <span><span class="lib-title">${esc(v.title)}</span><span class="lib-score">${esc(v.score || "")}</span></span>
      <span class="lib-tags"><span class="tag">${v.half === 1 ? "1st" : "2nd"} half</span><span class="tag ${esc(v.split)}">${esc(v.split)}</span></span>
      <span class="lib-meta">${esc(v.league)} · ${esc(v.season)}${v.date ? " · " + esc(v.date) : ""}</span>
    </button></li>`).join("") : `<li class="h-empty">No matches found.</li>`;
  $("library-foot").textContent = state.library.length
    ? `${num(matches.length)} of ${num(state.library.length)} halves${matches.length > shown.length ? " · refine the search to see more" : ""}`
    : "No SoccerNet videos found under SoccerNet/videos-224p. Upload a video instead.";
}
async function selectVideo(video) {
  try {
    const info = await api(`/api/videos/info?video=${encodeURIComponent(video)}`);
    state.selected = info;
    renderSelected();
    renderLibrary();
  } catch (error) { toast(error.message, true); }
}
function renderSelected() {
  const v = state.selected, box = $("selected");
  if (!v) { box.innerHTML = `<div class="selected-empty">No video selected yet.</div>`; $("analyse-btn").disabled = true; return; }
  const m = v.match;
  box.innerHTML = `
    <div class="sel-title">${esc(m ? `${m.title}  ${m.score || ""}` : v.name)}</div>
    <div class="sel-meta">${esc(m ? `${m.league} · ${m.season} · ${m.half === 1 ? "1st" : "2nd"} half` : "Uploaded video")}</div>
    <div class="sel-facts"><span>Length <b>${clock(v.duration_ms)}</b></span><span>Resolution <b>${v.width}×${v.height}</b></span>
      <span>Size <b>${bytes(v.size_bytes)}</b></span>${m ? `<span>Split <b>${esc(m.split)}</b></span>` : ""}</div>
    ${m?.split === "test" ? `<div class="sel-warn">Test split: the experiment protocol keeps it closed until the final evaluation. Prefer a validation video for demos.</div>` : ""}`;
  $("analyse-btn").disabled = false;
  updateInterval();
}
function updateInterval() {
  const v = state.selected;
  const start = parseClock($("start-input").value);
  $("start-input").style.borderColor = start == null ? "var(--danger)" : "";
  state.startSec = start ?? 0;
  renderSystems();
  if (!v) { $("interval-hint").textContent = ""; $("range-fill").style.cssText = "left:0;width:0"; return; }
  const total = v.duration_ms / 1000;
  const begin = Math.min(state.startSec, total);
  const end = state.lengthSec ? Math.min(total, begin + state.lengthSec) : total;
  const windows = Math.max(1, Math.floor(Math.max(0, end - begin - (state.info?.window_ms ?? 8000) / 1000) / ((state.info?.stride_ms ?? 1000) / 1000)) + 1);
  $("interval-hint").textContent = end > begin ? `${clock(begin * 1000)} – ${clock(end * 1000)} · ≈ ${num(windows)} windows` : "Start is past the end";
  $("analyse-btn").disabled = !(end > begin) || start == null;
  $("range-fill").style.cssText = `left:${(begin / total) * 100}%;width:${((end - begin) / total) * 100}%`;
}
async function startAnalysis() {
  const button = $("analyse-btn");
  button.disabled = true;
  try {
    const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({
      video: state.selected.video, start_seconds: state.startSec, duration_seconds: state.lengthSec || null,
      system: state.system }) });
    location.hash = `#/job/${job.id}`;
  } catch (error) { toast(error.message, true); button.disabled = false; }
}
function uploadFile(file) {
  if (!file) return;
  $("upload-progress").hidden = false;
  $("upload-name").textContent = file.name;
  const xhr = new XMLHttpRequest();
  xhr.open("PUT", `/api/uploads?name=${encodeURIComponent(file.name)}`);
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const pct = Math.round((e.loaded / e.total) * 100);
    $("upload-bar").style.width = pct + "%"; $("upload-pct").textContent = `${pct}% of ${bytes(e.total)}`;
  };
  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      state.selected = JSON.parse(xhr.responseText);
      $("upload-pct").textContent = "Uploaded";
      renderSelected(); toast("Video uploaded. Set the interval and start the analysis.");
    } else {
      let message = "Upload failed";
      try { message = JSON.parse(xhr.responseText).detail; } catch (_) { /* keep default */ }
      $("upload-pct").textContent = "Failed"; toast(message, true);
    }
  };
  xhr.onerror = () => toast("Upload failed", true);
  xhr.send(file);
}

/* ---------- job progress ---------- */
async function openJob(id) {
  let job;
  try { job = await api(`/api/jobs/${encodeURIComponent(id)}`); } catch (error) { toast(error.message, true); location.hash = "#/new"; return; }
  if (job.status === "done") {
    if (state.resultJobId !== id) await loadResult(id);
    show("view-result");
    return;
  }
  show("view-job");
  renderJob(job);
  if (job.status === "queued" || job.status === "running") {
    state.poll = setTimeout(() => { if (state.jobId === id) openJob(id); }, 1000);
  }
}
function renderJob(job) {
  const title = job.match ? job.match.title : job.video_name;
  $("job-title").textContent = title;
  const half = job.match?.half ? `${job.match.half === 1 ? "1st" : "2nd"} half · ` : "";
  const span = job.duration_seconds ? `${clock(job.start_seconds * 1000)} – ${clock((job.start_seconds + job.duration_seconds) * 1000)}` : "whole video";
  $("job-sub").textContent = `${half}${span} · ${job.match ? `${job.match.league} · ${job.match.season}` : job.video_name}`;
  const active = job.status === "queued" || job.status === "running";
  $("job-eyebrow").textContent = job.status === "queued"
    ? `Waiting in queue${job.queue_position > 1 ? ` · position ${job.queue_position}` : ""}` : STAGE_TEXT[job.stage] || job.stage;
  $("job-eyebrow").style.color = job.status === "failed" ? "var(--danger)" : "";
  const pct = Math.round((job.progress || 0) * 100);
  $("job-pct").textContent = `${pct}%`;
  $("job-bar").style.width = `${Math.max(2, pct)}%`;
  $("job-bar").parentElement.classList.toggle("indeterminate", active && job.stage === "analysing" && !job.windows_done);
  const goal = job.system !== "prototype", steps = STEPS[goal ? "goal" : "prototype"];
  const current = steps.findIndex(([stage]) => stage === (job.stage === "finishing" ? "exporting" : job.stage));
  $("stepper").style.setProperty("--steps", steps.length);
  $("stepper").innerHTML = steps.map(([, label], i) => `<li class="${job.status === "done" || current > i ? "done" : current === i && active ? "active" : ""}">
    <span class="st-dot"></span><span>${esc(label)}</span></li>`).join("");
  const system = systemOf(job.system), chips = [systemName(job.system)];
  if (system?.threshold != null) chips.push(`threshold ${system.threshold.toFixed(3)}`);
  if (system?.audio_weight != null) chips.push(`audio weight ${system.audio_weight}`);
  if (system?.reference) chips.push(`F1 ${system.reference.f1.toFixed(3)} on ${system.reference.matches} new matches`);
  $("job-model").innerHTML = chips.map((c) => `<span class="meta-chip">${esc(c)}</span>`).join("");
  if (job.detail && active && job.status === "running") $("job-eyebrow").textContent = `${STAGE_TEXT[job.stage] || job.stage} · ${job.detail}`;
  $("job-windows").textContent = job.windows_total ? `${num(job.windows_done || 0)} / ${num(job.windows_total)}` : "–";
  const counting = goal && active && job.detail && job.unit_total && job.stage !== "exporting";
  $("job-unit-label").textContent = counting ? job.detail[0].toUpperCase() + job.detail.slice(1) : "Clips cut";
  $("job-clips").textContent = counting ? `${num(job.unit_done)} / ${num(job.unit_total)}`
    : job.stage === "exporting" || job.stage === "finishing" ? num(job.clips_done) : "–";
  $("job-elapsed").textContent = job.elapsed_seconds != null ? duration(job.elapsed_seconds) : "–";
  $("job-eta").textContent = job.eta_seconds != null ? `≈ ${duration(job.eta_seconds)}` : active && ["starting", "analysing", "audio", "video"].includes(job.stage) ? "estimating…" : "–";
  $("cancel-btn").hidden = !active;
  const failed = job.status === "failed" || job.status === "cancelled";
  $("job-error").hidden = !failed;
  if (failed) $("job-error").textContent = job.error || "The analysis was cancelled.";
  if ($("job-log").closest("details").open || failed) refreshLog(job.id, failed);
}
let logAt = 0;
async function refreshLog(id, force) {
  if (!force && Date.now() - logAt < 2500) return;
  logAt = Date.now();
  try {
    const text = await api(`/api/jobs/${encodeURIComponent(id)}/log`);
    const pre = $("job-log");
    pre.textContent = text || "(no output yet)";
    pre.scrollTop = pre.scrollHeight;
  } catch (_) { /* ignore */ }
}

/* ---------- result ---------- */
async function loadResult(id) {
  const data = await api(`/api/jobs/${encodeURIComponent(id)}/result`);
  state.result = data; state.resultJobId = id; state.clip = null;
  const classes = data.classes;
  // Optional view in the URL, e.g. #/job/<id>?show=Goal,Corner&min=0.4 (first class is the focus).
  const params = state.viewParams || new URLSearchParams();
  const shown = (params.get("show") || "").split(",").map((c) => c.trim()).filter((c) => classes.includes(c));
  state.focus = shown[0] || (classes.includes("Goal") ? "Goal" : classes[0]);
  state.visible = new Set(shown.length ? shown : [state.focus]);
  state.minScore = Math.min(0.95, Math.max(0, Number(params.get("min")) || 0));
  $("score-min").value = state.minScore; $("score-out").textContent = state.minScore.toFixed(2);
  state.t0 = data.summary.analysis_start_ms; state.t1 = data.summary.analysis_end_ms;
  const gt = data.annotations;
  state.showGT = Boolean(gt?.available);
  $("gt-switch").checked = state.showGT; $("gt-switch").disabled = !gt?.available;
  $("gt-switch-wrap").classList.toggle("disabled", !gt?.available);
  $("gt-switch-wrap").title = gt?.available ? `SoccerNet annotations (${gt.split} split)` : gt ? gt.reason : "No annotations for this video";
  const player = $("player");
  player.pause(); player.removeAttribute("src"); player.removeAttribute("poster"); player.load();
  $("player-empty").hidden = false;
  renderResultHead();
  renderResult();
  // Cue the best clip so the player is not empty; playback starts on the viewer's click.
  const best = clipsWithVisible().sort((a, b) => b.best.score - a.best.score)[0];
  if (best) playClip(best, Math.max(0, best.best.timestamp_ms - best.start_ms - 3000), best.best, false);
}
const visibleEvents = () => state.result.events.filter((e) => state.visible.has(e.class) && e.score >= state.minScore);
function clipsWithVisible() {
  const shown = new Set(visibleEvents().map((e) => e.index));
  return state.result.clips.map((clip, i) => {
    const inside = clip.event_indices.filter((k) => shown.has(k)).map((k) => state.result.events[k]);
    const best = inside.reduce((a, e) => (!a || e.score > a.score ? e : a), null);
    return { ...clip, number: i + 1, visible: inside, best };
  }).filter((clip) => clip.visible.length);
}
function renderResultHead() {
  const { job, summary, annotations } = state.result;
  const m = job.match;
  const finished = new Date(job.finished * 1000).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
  $("res-eyebrow").textContent = summary.model?.live ? `Analysis complete · ${finished} · ${summary.model.name}`
    : summary.model ? `${summary.model.source.split(" (")[0]} · ${summary.model.name}`
    : job.origin === "earlier" ? `Earlier analysis · ${job.result_dir}` : `Analysis complete · ${new Date(job.finished * 1000).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" })}`;
  $("res-title").textContent = m ? m.title : job.video_name;
  const chips = [];
  if (m) chips.push(`${m.league} · ${m.season}`, `${m.half === 1 ? "1st" : "2nd"} half`);
  chips.push(`Analysed ${clock(summary.analysis_start_ms)} – ${clock(summary.analysis_end_ms)}`);
  if (summary.video_width) chips.push(`${summary.video_width}×${summary.video_height}`);
  if (annotations) chips.push(annotations.available ? `${annotations.split} split · annotations shown` : `${annotations.split} split · annotations closed`);
  $("res-meta").innerHTML = chips.map((c) => `<span class="meta-chip">${esc(c)}</span>`).join("");
  $("dl-events").href = `/api/jobs/${encodeURIComponent(job.id)}/files/events.json`;
}
function renderResult() {
  renderChips(); renderKpis(); renderChart(); renderClips(); renderEvents(); renderNow(); renderModel();
}
function renderChips() {
  const counts = {};
  for (const e of state.result.events) if (e.score >= state.minScore) counts[e.class] = (counts[e.class] || 0) + 1;
  $("class-chips").innerHTML = state.result.classes.map((name) => `
    <button class="class-chip" style="--c:${color(name)}" data-class="${esc(name)}" aria-pressed="${state.visible.has(name)}"
      title="Click to show or hide · double-click to show only this class">
      <span class="sw"></span>${esc(name)} <span class="n">${counts[name] || 0}</span></button>`).join("");
}
function renderKpis() {
  const { summary, annotations } = state.result;
  const events = visibleEvents(), clips = clipsWithVisible();
  const focusEvents = events.filter((e) => e.class === state.focus);
  const top = focusEvents.reduce((a, e) => Math.max(a, e.score), 0);
  const gtFocus = annotations?.available ? annotations.events.filter((e) => e.class === state.focus).length : null;
  const clipSeconds = clips.reduce((a, c) => a + c.duration_ms / 1000, 0);
  const span = (summary.analysis_end_ms - summary.analysis_start_ms) / 1000;
  const speed = summary.real_time_factor ? 1 / summary.real_time_factor : null;
  const label = summary.model ? `${state.focus} detections` : state.focus === "Goal" ? "Goal candidates" : `${state.focus} candidates`;
  const live = summary.model?.live, counts = summary.model?.half_counts;
  const timeKpi = `<div class="kpi"><div class="k-label">Processing time</div><div class="k-value">${duration(summary.end_to_end_seconds ?? summary.elapsed_seconds)}</div>
      <div class="k-sub">${live ? `${clock(span * 1000)} of video · ` : ""}${speed ? `${speed >= 10 ? Math.round(speed) : speed.toFixed(1)}× faster than real time` : ""}</div></div>`;
  $("kpis").innerHTML = `
    <div class="kpi focus" style="${state.focus !== "Goal" ? `--goal:${color(state.focus)}` : ""}">
      <div class="k-label">${esc(label)}</div>
      <div class="k-value" style="color:${color(state.focus)}">${num(focusEvents.length)}</div>
      <div class="k-sub">${focusEvents.length ? `top score ${top.toFixed(2)}` : "none above the threshold"}${gtFocus != null ? ` · ${gtFocus} annotated` : ""}</div>
    </div>
    <div class="kpi"><div class="k-label">Highlight clips</div><div class="k-value">${num(clips.length)}</div>
      <div class="k-sub">${duration(clipSeconds)} of video${events.length !== focusEvents.length ? ` · ${num(events.length)} events shown` : ""}</div></div>
    ${live && counts ? confirmationKpi(summary.model) : `
    <div class="kpi"><div class="k-label">Video analysed</div><div class="k-value">${clock(span * 1000)}</div>
      <div class="k-sub">${num(summary.windows)} windows · ${(state.info?.window_ms ?? 8000) / 1000} s every ${(state.info?.stride_ms ?? 1000) / 1000} s</div></div>`}
    ${counts && !live ? confirmationKpi(summary.model) : timeKpi}`;
}
function confirmationKpi(model) {
  const { tp, fp, fn } = model.half_counts, tol = (model.tolerance_ms ?? 2500) / 1000;
  return `<div class="kpi kpi-check"><div class="k-label">Annotated goals found</div>
    <div class="k-value">${tp}<small>/ ${tp + fn}</small></div>
    <div class="k-sub">${fp ? `${fp} false alarm${fp === 1 ? "" : "s"}` : "no false alarms"} · ±${tol} s · frozen threshold</div></div>`;
}

/* ---------- timeline chart ---------- */
const M = { left: 78, right: 16, laneTop: 10, laneH: 30, plotTop: 52, plotH: 156, gtTop: 220, gtH: 22, axis: 262, height: 300 };
let geometry = null;

function lowerBound(array, value) {
  let lo = 0, hi = array.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (array[mid] < value) lo = mid + 1; else hi = mid; }
  return lo;
}
function series(name, from, to, buckets) {
  const t = state.result.curve.t_ms, s = state.result.curve.scores[name];
  const i0 = Math.max(0, lowerBound(t, from) - 1), i1 = Math.min(t.length, lowerBound(t, to) + 1);
  const count = i1 - i0;
  if (count <= buckets * 1.5) return Array.from({ length: count }, (_, k) => [t[i0 + k], s[i0 + k]]);
  const out = [], step = count / buckets;
  for (let b = 0; b < buckets; b++) {
    const a = i0 + Math.floor(b * step), z = Math.min(i1, i0 + Math.floor((b + 1) * step));
    let best = a;
    for (let k = a; k < z; k++) if (s[k] > s[best]) best = k;
    out.push([t[best], s[best]]);
  }
  return out;
}
function tickStep(spanMs, width) {
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].map((s) => s * 1000);
  const target = spanMs / Math.max(3, Math.floor(width / 90));
  return steps.find((s) => s >= target) || steps[steps.length - 1];
}
function renderChart() {
  const svg = $("chart"), width = svg.clientWidth || 900, { result } = state;
  const t0 = state.t0, t1 = state.t1, plotW = width - M.left - M.right;
  const x = (t) => M.left + ((t - t0) / (t1 - t0)) * plotW;
  const y = (s) => M.plotTop + M.plotH - s * M.plotH;
  geometry = { x, t: (px) => t0 + ((px - M.left) / plotW) * (t1 - t0), width, plotW };
  svg.setAttribute("viewBox", `0 0 ${width} ${M.height}`);
  const parts = [];
  // defs
  parts.push("<defs>" + result.classes.map((name, i) => `
    <linearGradient id="g${i}" x1="0" x2="0" y1="0" y2="1">
      <stop offset="0" stop-color="${color(name)}" stop-opacity=".42"/><stop offset="1" stop-color="${color(name)}" stop-opacity="0"/>
    </linearGradient>`).join("") + `<clipPath id="plotclip"><rect x="${M.left}" y="0" width="${plotW}" height="${M.height}"/></clipPath></defs>`);
  // clip bands
  const clips = clipsWithVisible();
  parts.push(`<g clip-path="url(#plotclip)">`);
  for (const clip of clips) {
    const a = x(clip.start_ms), b = x(clip.end_ms);
    if (b < M.left || a > width - M.right) continue;
    const sel = state.clip && state.clip.file === clip.file;
    parts.push(`<rect class="clip-band${sel ? " sel" : ""}" x="${a}" y="${M.laneTop - 4}" width="${Math.max(1, b - a)}" height="${M.gtTop + M.gtH - M.laneTop + 4}" rx="3"/>`);
  }
  parts.push("</g>");
  // grid & score axis
  parts.push(`<g class="grid">`);
  for (const s of [0, 0.25, 0.5, 0.75, 1]) parts.push(`<line x1="${M.left}" x2="${width - M.right}" y1="${y(s)}" y2="${y(s)}" ${s === 0 ? 'style="stroke:var(--line-2)"' : ""}/>`);
  parts.push(`</g><g class="axis">`);
  for (const s of [0, 0.5, 1]) parts.push(`<text x="${M.left - 8}" y="${y(s) + 4}" text-anchor="end">${s.toFixed(1)}</text>`);
  parts.push(`</g>`);
  parts.push(`<text class="lane-label" x="10" y="${M.laneTop + M.laneH / 2 + 4}">Detected</text>`);
  parts.push(`<text class="lane-label" x="10" y="${M.plotTop + 10}">Score</text>`);
  // curves: other classes first, focus last
  const order = result.classes.filter((c) => state.visible.has(c) && c !== state.focus);
  if (state.visible.has(state.focus)) order.push(state.focus);
  parts.push(`<g clip-path="url(#plotclip)">`);
  for (const name of order) {
    const pts = series(name, t0, t1, Math.round(plotW));
    if (!pts.length) continue;
    const line = pts.map(([t, s], i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(s).toFixed(1)}`).join("");
    const focus = name === state.focus;
    if (focus) parts.push(`<path d="${line}L${x(pts[pts.length - 1][0]).toFixed(1)},${y(0)}L${x(pts[0][0]).toFixed(1)},${y(0)}Z" fill="url(#g${result.classes.indexOf(name)})"/>`);
    parts.push(`<path d="${line}" fill="none" stroke="${color(name)}" stroke-width="${focus ? 1.8 : 1.2}" stroke-opacity="${focus ? 1 : 0.75}"/>`);
  }
  parts.push("</g>");
  // threshold of the focus class
  const k = result.classes.indexOf(state.focus), thr = result.summary.thresholds?.[k];
  if (thr != null && state.visible.has(state.focus)) {
    const level = Math.max(thr, state.minScore);
    parts.push(`<line class="thr" x1="${M.left}" x2="${width - M.right}" y1="${y(level)}" y2="${y(level)}" stroke="${color(state.focus)}"/>`);
    parts.push(`<text class="lane-label" x="${width - M.right - 4}" y="${y(level) - 5}" text-anchor="end" style="fill:${color(state.focus)}">${state.minScore > thr ? "min score" : "threshold"} ${level.toFixed(2)}</text>`);
  }
  // annotations lane
  const gt = result.annotations;
  if (gt) {
    parts.push(`<text class="lane-label" x="10" y="${M.gtTop + M.gtH / 2 + 4}">Annotated</text>`);
    if (!gt.available) {
      parts.push(`<text class="lane-label" x="${M.left + 6}" y="${M.gtTop + M.gtH / 2 + 4}" style="text-transform:none;letter-spacing:0">Hidden: ${esc(gt.split)}-split labels stay closed by the protocol</text>`);
    } else if (state.showGT) {
      for (const e of gt.events) {
        if (!state.visible.has(e.class) || e.timestamp_ms < t0 || e.timestamp_ms > t1) continue;
        const cx = x(e.timestamp_ms), top = M.gtTop + 3;
        parts.push(`<path class="gt" d="M${cx},${top}l6,${M.gtH - 6}h-12z" style="fill:${color(e.class)}"><title>Annotated ${esc(e.class)} at ${clock(e.timestamp_ms)}</title></path>`);
      }
    }
  }
  // event markers
  const events = visibleEvents().filter((e) => e.timestamp_ms >= t0 && e.timestamp_ms <= t1).sort((a, b) => a.score - b.score);
  const mid = M.laneTop + M.laneH / 2;
  parts.push(`<g>`);
  for (const e of events) {
    const cx = x(e.timestamp_ms), r = 3.5 + e.score * 5, c = color(e.class);
    parts.push(`<line x1="${cx}" x2="${cx}" y1="${mid}" y2="${y(e.score)}" stroke="${c}" stroke-opacity=".28"/>`);
    parts.push(`<g class="marker" data-index="${e.index}"><circle cx="${cx}" cy="${mid}" r="${r}" fill="${c}" fill-opacity="${0.55 + e.score * 0.45}"/></g>`);
  }
  parts.push(`</g>`);
  // time axis
  const step = tickStep(t1 - t0, plotW);
  parts.push(`<g class="axis">`);
  for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) {
    parts.push(`<line x1="${x(t)}" x2="${x(t)}" y1="${M.axis - 12}" y2="${M.axis - 8}" stroke="var(--line-2)"/>`);
    parts.push(`<text x="${x(t)}" y="${M.axis + 6}" text-anchor="middle">${clock(t)}</text>`);
  }
  parts.push(`</g>`);
  parts.push(`<line class="hover-line" id="hover-line" y1="${M.laneTop - 4}" y2="${M.gtTop + M.gtH}" x1="-10" x2="-10"/>`);
  parts.push(`<line class="playhead" id="playhead" y1="${M.laneTop - 4}" y2="${M.gtTop + M.gtH}" x1="-10" x2="-10"/>`);
  parts.push(`<rect class="brush" id="brush" x="0" y="${M.laneTop - 4}" width="0" height="${M.gtTop + M.gtH - M.laneTop + 4}" hidden/>`);
  svg.innerHTML = parts.join("");
  updatePlayhead();
  const zoomed = t0 > result.summary.analysis_start_ms || t1 < result.summary.analysis_end_ms;
  $("zoom-reset").disabled = !zoomed;
  $("timeline-legend").innerHTML = `
    <span><span class="lg-pin" style="background:${color(state.focus)}"></span>Detected event (size = score)</span>
    <span><span class="lg-band"></span>Highlight clip</span>
    <span><span class="lg-thr"></span>Decision threshold</span>
    ${gt?.available ? `<span><span class="lg-gt"></span>SoccerNet annotation</span>` : ""}
    <span style="margin-left:auto">Drag to zoom · double-click to reset · click to play</span>`;
}
function updatePlayhead() {
  const line = $("playhead"), player = $("player");
  if (!line || !geometry) return;
  if (!state.clip || !player.src) { line.setAttribute("x1", -10); line.setAttribute("x2", -10); return; }
  const px = geometry.x(state.clip.start_ms + player.currentTime * 1000);
  line.setAttribute("x1", px); line.setAttribute("x2", px);
}
function nearestEvent(px, py) {
  if (!geometry) return null;
  const mid = M.laneTop + M.laneH / 2;
  if (py > M.plotTop + 4 && py < M.gtTop) return null;
  let best = null, bestD = 10;
  for (const e of visibleEvents()) {
    const d = Math.abs(geometry.x(e.timestamp_ms) - px);
    if (d < bestD || (d === bestD && best && e.score > best.score)) { best = e; bestD = d; }
  }
  return best && Math.abs(py - mid) < 40 ? best : null;
}
function scoreAt(t) {
  const times = state.result.curve.t_ms;
  let i = lowerBound(times, t);
  if (i > 0 && (i === times.length || t - times[i - 1] < times[i] - t)) i -= 1;
  return i;
}
function chartPoint(event) {
  const rect = $("chart").getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top, rect];
}
function onChartMove(event) {
  if (!state.result || !geometry) return;
  const [px, py] = chartPoint(event);
  const tip = $("tooltip"), line = $("hover-line");
  if (drag) {
    const a = Math.min(drag.x, px), b = Math.max(drag.x, px);
    const brush = $("brush");
    brush.removeAttribute("hidden"); brush.setAttribute("x", Math.max(M.left, a)); brush.setAttribute("width", Math.max(0, Math.min(geometry.width - M.right, b) - Math.max(M.left, a)));
  }
  if (px < M.left || px > geometry.width - M.right) { tip.hidden = true; line.setAttribute("x1", -10); line.setAttribute("x2", -10); return; }
  const t = geometry.t(px);
  line.setAttribute("x1", px); line.setAttribute("x2", px);
  const hit = nearestEvent(px, py);
  const i = scoreAt(t);
  const rows = state.result.classes.filter((c) => state.visible.has(c)).map((c) => `
    <div class="tt-row"><span><span class="tt-sw" style="background:${color(c)}"></span>${esc(c)}</span><b>${state.result.curve.scores[c][i].toFixed(2)}</b></div>`).join("");
  const clip = clipsWithVisible().find((c) => t >= c.start_ms && t <= c.end_ms);
  tip.innerHTML = hit
    ? `<div class="tt-time">${esc(hit.class)} · ${clock(hit.timestamp_ms)}</div><div class="tt-row"><span>Score</span><b>${hit.score.toFixed(3)}</b></div><div class="tt-hint">Click to play this moment</div>`
    : `<div class="tt-time">${clock(t)}</div>${rows}${clip ? `<div class="tt-hint">Inside clip ${clip.number} · click to play</div>` : ""}`;
  tip.hidden = false;
  const box = $("timeline").getBoundingClientRect();
  const left = px + 16 + tip.offsetWidth > box.width ? px - tip.offsetWidth - 16 : px + 16;
  tip.style.left = `${left}px`; tip.style.top = `${Math.min(py + 12, M.height - tip.offsetHeight)}px`;
  $("chart").style.cursor = hit ? "pointer" : "crosshair";
}
let drag = null;
function onChartDown(event) {
  if (event.button !== 0 || !geometry) return;
  const [px] = chartPoint(event);
  drag = { x: px };
}
function onChartUp(event) {
  if (!drag || !geometry) return;
  const [px, py] = chartPoint(event);
  const start = drag.x; drag = null;
  $("brush").setAttribute("hidden", "");
  if (Math.abs(px - start) > 6) {
    const a = geometry.t(Math.max(M.left, Math.min(start, px))), b = geometry.t(Math.min(geometry.width - M.right, Math.max(start, px)));
    if (b - a >= 8000) { state.t0 = a; state.t1 = b; renderChart(); }
    else toast("Select at least 8 seconds to zoom");
    return;
  }
  const hit = nearestEvent(px, py);
  if (hit) return playEvent(hit);
  const t = geometry.t(px);
  const clip = clipsWithVisible().find((c) => t >= c.start_ms && t <= c.end_ms);
  if (clip) playClip(clip, t - clip.start_ms);
}
function resetZoom() {
  state.t0 = state.result.summary.analysis_start_ms; state.t1 = state.result.summary.analysis_end_ms; renderChart();
}

/* ---------- clips & player ---------- */
const clipUrl = (file) => `/api/jobs/${encodeURIComponent(state.resultJobId)}/clips/${file}`;
function posterUrl(clip) {
  const at = clip.best ? Math.max(0, (clip.best.timestamp_ms - clip.start_ms) / 1000) : 1;
  return `${clipUrl(clip.file)}/poster.jpg?at=${at.toFixed(1)}`;
}
function renderClips() {
  const clips = clipsWithVisible();
  const ranked = [...clips].sort((a, b) => b.best.score - a.best.score);
  const rank = new Map(ranked.map((c, i) => [c.file, i + 1]));
  const ordered = state.clipSort === "score" ? ranked : clips;
  $("clips-count").textContent = clips.length ? num(clips.length) : "";
  $("clips").innerHTML = ordered.length ? ordered.map((clip) => {
    const classes = [...new Set(clip.visible.map((e) => e.class))];
    return `<button class="clip${state.clip?.file === clip.file ? " sel" : ""}" data-file="${esc(clip.file)}">
      <div class="clip-thumb">
        ${clip.available ? `<img loading="lazy" src="${posterUrl(clip)}" alt="">` : ""}
        <span class="rank">#${rank.get(clip.file)}</span><span class="dur">${clock(clip.duration_ms)}</span>
        <span class="play"><svg viewBox="0 0 48 48"><path d="M17 12l20 12-20 12z"/></svg></span>
      </div>
      <div class="clip-body">
        <span class="clip-time">${clock(clip.start_ms)} – ${clock(clip.end_ms)}</span>
        <span class="clip-classes">${classes.map((c) => `<span class="cls-tag" style="--c:${color(c)}"><span class="sw"></span>${esc(c)}${clip.visible.filter((e) => e.class === c).length > 1 ? ` ×${clip.visible.filter((e) => e.class === c).length}` : ""}</span>`).join("")}</span>
        ${scoreBar(clip.best.score, clip.best.class)}
      </div>
    </button>`;
  }).join("") : `<div class="clips-empty">No clips for the selected classes and score. Lower the minimum score or enable more classes.</div>`;
}
function renderEvents() {
  const events = visibleEvents().sort((a, b) => b.score - a.score);
  $("events-count").textContent = num(events.length);
  $("events-body").innerHTML = events.slice(0, 400).map((e) => `
    <tr data-index="${e.index}"><td class="ev-time">${clock(e.timestamp_ms)}</td>
      <td><span class="ev-class" style="--c:${color(e.class)}"><span class="sw"></span>${esc(e.class)}</span></td>
      <td>${scoreBar(e.score, e.class)}</td>
      <td class="muted">${e.clip ? esc(e.clip.replace(".mp4", "")) : "–"}</td></tr>`).join("")
    + (events.length > 400 ? `<tr><td colspan="4" class="muted">… ${num(events.length - 400)} more (raise the minimum score)</td></tr>` : "");
}
function playEvent(event) {
  const clip = state.result.clips.find((c) => c.event_indices.includes(event.index));
  if (!clip) return toast("No clip was exported for this event", true);
  playClip({ ...clip, number: state.result.clips.indexOf(clip) + 1 }, Math.max(0, event.timestamp_ms - clip.start_ms - 3000), event);
}
function playClip(clip, offsetMs = 0, event = null, autoplay = true) {
  if (!clip.available) return toast("This clip file is missing", true);
  const player = $("player");
  const url = clipUrl(clip.file);
  state.clip = clip; state.clipEvent = event;
  $("player-empty").hidden = true;
  if (!autoplay && clip.best) player.poster = posterUrl(clip); else player.removeAttribute("poster");
  const seek = () => { player.currentTime = offsetMs / 1000; if (autoplay) player.play().catch(() => {}); };
  if (!player.src.endsWith(url)) { player.src = url; player.addEventListener("loadedmetadata", seek, { once: true }); }
  else seek();
  renderNow(); renderClips(); renderChart();
  const t = clip.start_ms + offsetMs;
  if (t < state.t0 || t > state.t1) resetZoom();
}
function renderNow() {
  const clip = state.clip;
  const nav = clipsWithVisible();
  const at = clip ? nav.findIndex((c) => c.file === clip.file) : -1;
  $("prev-clip").disabled = !nav.length || at === 0;
  $("next-clip").disabled = !nav.length || at === nav.length - 1;
  if (!clip) {
    $("now-title").textContent = "No clip selected"; $("now-sub").textContent = "Pick a clip below or a marker on the timeline.";
    $("now-events").innerHTML = ""; $("player-overlay").innerHTML = ""; return;
  }
  $("now-title").textContent = `Clip ${clip.number} · ${clock(clip.start_ms)} – ${clock(clip.end_ms)}`;
  $("now-sub").textContent = `${duration(clip.duration_ms / 1000)} · ${clip.event_indices.length} detection${clip.event_indices.length === 1 ? "" : "s"} inside, ±10 s context`;
  const all = clip.event_indices.map((k) => state.result.events[k]);
  const events = all.filter((e) => state.visible.has(e.class) && e.score >= state.minScore)
    .sort((a, b) => a.timestamp_ms - b.timestamp_ms);
  const hidden = all.length - events.length;
  $("now-events").innerHTML = events.map((e) => `
    <li><button data-index="${e.index}" class="${state.clipEvent?.index === e.index ? "current" : ""}" title="Jump to ${clock(e.timestamp_ms)}">
      <span class="ev-time">${clock(e.timestamp_ms)}</span>
      <span class="ev-class" style="--c:${color(e.class)}"><span class="sw"></span>${esc(e.class)}</span>
      ${scoreBar(e.score, e.class)}</button></li>`).join("")
    + (hidden ? `<li class="now-more">+ ${hidden} detection${hidden === 1 ? "" : "s"} of hidden classes or below the minimum score</li>` : "");
  updateOverlay();
}
function updateOverlay() {
  const clip = state.clip, player = $("player");
  if (!clip) return;
  const t = clip.start_ms + (player.currentTime || 0) * 1000;
  const near = clip.event_indices.map((k) => state.result.events[k])
    .filter((e) => state.visible.has(e.class) && Math.abs(e.timestamp_ms - t) <= 4000)
    .sort((a, b) => b.score - a.score)[0];
  $("player-overlay").innerHTML = `<span class="ov-badge">${clock(t)}</span>` +
    (near ? `<span class="ov-badge"><span class="sw" style="background:${color(near.class)}"></span>${esc(near.class)} ${near.score.toFixed(2)}</span>` : "");
}
function stepClip(direction) {
  const nav = clipsWithVisible();
  if (!nav.length) return;
  const at = state.clip ? nav.findIndex((c) => c.file === state.clip.file) : -1;
  const next = nav[Math.min(nav.length - 1, Math.max(0, at + direction))];
  if (next) {
    const offset = next.best ? Math.max(0, next.best.timestamp_ms - next.start_ms - 3000) : 0;
    playClip(next, offset, next.best);
  }
}
function renderModel() {
  const { summary, classes } = state.result;
  const timings = summary.timing_seconds || {};
  const total = TIMING.reduce((a, [key]) => a + (timings[key] || 0), 0) || 1;
  const prototype = summary.prototype ? `
    <div class="notice"><svg viewBox="0 0 20 20"><path d="M10 3l8 14H2z"/><path d="M10 8v4M10 14.5v.01"/></svg>
      <span><b>Prototype model.</b> The temporal head was trained on a small pilot set (${esc(summary.prototype.replaceAll("_", " "))}).
      Detections are candidates for review, not verified events; thresholds were tuned on pilot validation windows only.</span></div>` : "";
  if (summary.model?.live) return renderGoalModel(summary.model, summary);
  if (summary.model) return renderEvaluatedModel(summary.model);
  const gpu = summary.peak_cuda_allocated_bytes, ram = summary.peak_process_working_set_bytes;
  $("model-card").innerHTML = `
    <div>
      <h3>Model & settings</h3>
      ${prototype}
      <dl class="facts">
        <dt>Pipeline</dt><dd>Frozen ResNet-18 → temporal ${esc(summary.head_architecture || "head")} → thresholds + NMS → ±10 s clips</dd>
        <dt>Thresholds</dt><dd>${classes.map((c, i) => `${esc(c)} ${summary.thresholds?.[i]?.toFixed(2) ?? "–"}`).join(" · ")}</dd>
        <dt>Frames</dt><dd>${num(summary.decoded_frames ?? 0)} decoded · ${num(summary.extracted_frames ?? 0)} through ResNet-18 · ${num(summary.reused_frames ?? 0)} reused</dd>
        <dt>Peak memory</dt><dd>${gpu ? `${bytes(gpu)} GPU` : "CPU run"}${ram ? ` · ${bytes(ram)} RAM` : ""}</dd>
        <dt>Checkpoint</dt><dd><code>${esc((summary.checkpoint_sha256 || "").slice(0, 16))}…</code></dd>
      </dl>
    </div>
    <div>
      <h3>Where the time went</h3>
      <div class="timing-bar">${TIMING.map(([key, , c]) => `<span style="width:${((timings[key] || 0) / total) * 100}%;background:${c}" title="${key}"></span>`).join("")}</div>
      <div class="timing-legend">${TIMING.map(([key, label, c]) => `<span><i style="background:${c}"></i>${label}<b>${duration(timings[key] || 0)}</b></span>`).join("")}</div>
    </div>`;
}

function renderGoalModel(model, summary) {
  const v = model.postprocessing || {}, ref = model.reference, half = model.half_counts;
  const timings = summary.timing_seconds || {}, rows = GOAL_TIMING.filter(([key]) => timings[key] != null);
  const total = rows.reduce((a, [key]) => a + timings[key], 0) || 1;
  const gaps = Object.values(model.decode_gap_windows || {}).reduce((a, b) => Math.max(a, b), 0);
  const gpu = summary.peak_cuda_allocated_bytes, ram = summary.peak_process_working_set_bytes;
  const notes = [];
  if (!model.audio_usable_windows) notes.push("This video has no usable audio track, so the video scores are used alone.");
  if (gaps) notes.push(`${gaps} windows could not be decoded and got a video score of 0.`);
  const precision = ref && ref.tp + ref.fp ? ref.tp / (ref.tp + ref.fp) : 0, recall = ref && ref.tp + ref.fn ? ref.tp / (ref.tp + ref.fn) : 0;
  $("model-card").innerHTML = `
    <div>
      <h3>Model & settings</h3>
      <div class="notice notice-info"><svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="8"/><path d="M10 9v5M10 6v.01"/></svg>
        <span><b>Frozen system, nothing is fitted on this video.</b> ${esc(model.fitted_on)}. ${esc(notes.join(" "))}</span></div>
      <dl class="facts">
        <dt>Model</dt><dd>${esc(model.description)}</dd>
        <dt>Source</dt><dd>${esc(model.source)}</dd>
        <dt>Fusion</dt><dd>${esc(model.fusion)}${model.audio_weight != null ? ` · audio weight ${model.audio_weight}` : ""}</dd>
        <dt>Decision rule</dt><dd>Threshold ${model.threshold.toFixed(3)} (${esc(model.threshold_policy.replaceAll("_", " "))} on the fitting matches),
          smoothing over ${2 * (v.smooth_radius ?? 0) + 1} windows, one event per ${(v.radius_ms ?? 0) / 1000} s</dd>
        <dt>Audio</dt><dd>${num(model.audio_usable_windows)} of ${num(summary.windows)} windows have audio</dd>
        <dt>Device</dt><dd>${esc((summary.device || "").toUpperCase() || "–")}${gpu ? ` · peak ${bytes(gpu)} GPU memory` : ""}${ram ? ` · ${bytes(ram)} RAM` : ""}</dd>
      </dl>
    </div>
    <div>
      <h3>Measured quality · Goal, ±${(model.tolerance_ms ?? 2500) / 1000} s</h3>
      <div class="panel-stats">
        ${ref ? `<div><span>${esc(ref.panel)}</span><b>${ref.tp} TP · ${ref.fp} FP · ${ref.fn} FN</b></div>
        <div><span>F1 · precision · recall</span><b>${ref.f1.toFixed(3)} · ${Math.round(precision * 100)}% · ${Math.round(recall * 100)}%</b></div>` : ""}
        ${half ? `<div><span>This video vs SoccerNet annotations</span><b>${half.tp} TP · ${half.fp} FP · ${half.fn} FN</b></div>` : ""}
      </div>
      <h3>Where the time went</h3>
      <div class="timing-bar">${rows.map(([key, , c]) => `<span style="width:${(timings[key] / total) * 100}%;background:${c}" title="${key}"></span>`).join("")}</div>
      <div class="timing-legend">${rows.map(([key, label, c]) => `<span><i style="background:${c}"></i>${label}<b>${duration(timings[key])}</b></span>`).join("")}</div>
    </div>`;
}

function renderEvaluatedModel(model) {
  const panel = model.panel, half = model.half_counts, v = model.postprocessing || {};
  const pct = (x) => `${Math.round(x * 100)}%`;
  $("model-card").innerHTML = `
    <div>
      <h3>Model & settings</h3>
      <div class="notice notice-info"><svg viewBox="0 0 20 20"><circle cx="10" cy="10" r="8"/><path d="M10 9v5M10 6v.01"/></svg>
        <span><b>${esc(model.source)}.</b> Scores were computed once by the frozen candidate and are shown unchanged;
        clips were cut around the events above the frozen threshold. ${esc(model.selection_note || "")}</span></div>
      <dl class="facts">
        <dt>Model</dt><dd>${esc(model.description)}</dd>
        <dt>Decision rule</dt><dd>Threshold ${model.threshold.toFixed(3)} (${esc(model.threshold_policy.replaceAll("_", " "))}),
          smoothing radius ${v.smooth_radius ?? "–"}, one event per ${(v.radius_ms ?? 0) / 1000} s</dd>
        <dt>Score</dt><dd>Sigmoid score or frozen video/audio fusion; not a calibrated probability</dd>
        <dt>Report</dt><dd><code>${esc(model.report)}</code></dd>
      </dl>
    </div>
    <div>
      <h3>Confirmation panel · Goal, ±${(model.tolerance_ms ?? 2500) / 1000} s</h3>
      <div class="panel-stats">
        <div><span>This half</span><b>${half.tp} TP · ${half.fp} FP · ${half.fn} FN</b></div>
        <div><span>All ${panel.halves} halves (${panel.matches} matches)</span><b>${panel.tp} TP · ${panel.fp} FP · ${panel.fn} FN</b></div>
        <div><span>F1</span><b>${panel.f1.toFixed(2)}</b></div>
        <div><span>Precision · recall</span><b>${pct(panel.precision)} · ${pct(panel.recall)}</b></div>
      </div>
    </div>`;
}

/* ---------- events wiring ---------- */
function wire() {
  window.addEventListener("hashchange", route);
  $("source-tabs").addEventListener("click", (e) => {
    const button = e.target.closest("button"); if (!button) return;
    for (const b of $("source-tabs").children) b.setAttribute("aria-selected", b === button);
    $("source-library").hidden = button.dataset.source !== "library";
    $("source-upload").hidden = button.dataset.source !== "upload";
  });
  $("library-search").addEventListener("input", (e) => { state.libQuery = e.target.value; renderLibrary(); });
  $("split-filters").addEventListener("click", (e) => {
    const button = e.target.closest("button"); if (!button) return;
    state.libSplit = button.dataset.split;
    for (const b of $("split-filters").children) b.setAttribute("aria-pressed", b === button);
    renderLibrary();
  });
  $("library").addEventListener("click", (e) => { const b = e.target.closest("button[data-video]"); if (b) selectVideo(b.dataset.video); });
  $("systems").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-system]"); if (!b || b.disabled) return;
    state.system = b.dataset.system; renderSystems(); renderPipeline();
  });
  $("length-tabs").addEventListener("click", (e) => {
    const button = e.target.closest("button"); if (!button) return;
    state.lengthSec = Number(button.dataset.length);
    for (const b of $("length-tabs").children) b.setAttribute("aria-selected", b === button);
    updateInterval();
  });
  $("start-input").addEventListener("input", updateInterval);
  $("analyse-btn").addEventListener("click", startAnalysis);
  const drop = $("dropzone");
  $("file-input").addEventListener("change", (e) => uploadFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((name) => drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((name) => drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => uploadFile(e.dataTransfer.files[0]));
  $("cancel-btn").addEventListener("click", async () => {
    try { await api(`/api/jobs/${encodeURIComponent(state.jobId)}/cancel`, { method: "POST" }); toast("Cancelling the analysis…"); }
    catch (error) { toast(error.message, true); }
  });
  $("job-log").closest("details").addEventListener("toggle", (e) => { if (e.target.open && state.jobId) refreshLog(state.jobId, true); });

  $("class-chips").addEventListener("click", (e) => {
    const chip = e.target.closest("[data-class]"); if (!chip) return;
    const name = chip.dataset.class;
    if (state.visible.has(name) && state.visible.size > 1) {
      state.visible.delete(name);
      if (state.focus === name) state.focus = [...state.visible][0];
    } else { state.visible.add(name); state.focus = name; }
    renderResult();
  });
  $("class-chips").addEventListener("dblclick", (e) => {
    const chip = e.target.closest("[data-class]"); if (!chip) return;
    state.visible = new Set([chip.dataset.class]); state.focus = chip.dataset.class; renderResult();
  });
  $("score-min").addEventListener("input", (e) => {
    state.minScore = Number(e.target.value); $("score-out").textContent = state.minScore.toFixed(2);
    renderChips(); renderKpis(); renderChart(); renderClips(); renderEvents(); renderNow();
  });
  $("gt-switch").addEventListener("change", (e) => { state.showGT = e.target.checked; renderChart(); });
  $("zoom-reset").addEventListener("click", resetZoom);
  const chart = $("chart");
  chart.addEventListener("mousemove", onChartMove);
  chart.addEventListener("mousedown", onChartDown);
  window.addEventListener("mouseup", onChartUp);
  chart.addEventListener("mouseleave", () => { $("tooltip").hidden = true; const l = $("hover-line"); if (l) { l.setAttribute("x1", -10); l.setAttribute("x2", -10); } });
  chart.addEventListener("dblclick", resetZoom);
  $("clips").addEventListener("click", (e) => {
    const card = e.target.closest("[data-file]"); if (!card) return;
    const clip = clipsWithVisible().find((c) => c.file === card.dataset.file);
    if (clip) playClip(clip, clip.best ? Math.max(0, clip.best.timestamp_ms - clip.start_ms - 3000) : 0, clip.best);
  });
  $("clip-sort").addEventListener("click", (e) => {
    const button = e.target.closest("button"); if (!button) return;
    state.clipSort = button.dataset.sort;
    for (const b of $("clip-sort").children) b.setAttribute("aria-selected", b === button);
    renderClips();
  });
  $("events-body").addEventListener("click", (e) => {
    const row = e.target.closest("[data-index]"); if (row) { playEvent(state.result.events[Number(row.dataset.index)]); $("player").scrollIntoView({ behavior: "smooth", block: "center" }); }
  });
  $("now-events").addEventListener("click", (e) => {
    const b = e.target.closest("[data-index]"); if (!b) return;
    const event = state.result.events[Number(b.dataset.index)];
    state.clipEvent = event;
    $("player").currentTime = Math.max(0, (event.timestamp_ms - state.clip.start_ms - 3000) / 1000); $("player").play().catch(() => {});
    renderNow();
  });
  $("prev-clip").addEventListener("click", () => stepClip(-1));
  $("next-clip").addEventListener("click", () => stepClip(1));
  const player = $("player");
  player.addEventListener("timeupdate", () => { updatePlayhead(); updateOverlay(); });
  document.addEventListener("keydown", (e) => {
    if ($("view-result").hidden || e.target.closest("input, textarea, select")) return;
    if (e.key === "ArrowRight") { stepClip(1); e.preventDefault(); }
    if (e.key === "ArrowLeft") { stepClip(-1); e.preventDefault(); }
  });
  let resizeTimer;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { if (state.result && !$("view-result").hidden) renderChart(); }, 120); });
}

async function heartbeat() {
  await Promise.all([refreshInfo(), refreshJobs()]);
  const busy = state.jobs.some((job) => job.status === "running" || job.status === "queued");
  setTimeout(heartbeat, busy ? 2000 : 8000);
}

wire();
if (!location.hash) location.hash = "#/new"; else route();
heartbeat();

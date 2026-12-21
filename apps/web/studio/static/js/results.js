import { $, ACTIVE, announce, escapeHtml, isDone } from "./util.js";
import { state } from "./state.js";

const SWEEP_MS = 900;
const FALLBACK_ESTIMATE = 10;

export function estimateOf(candidate) {
  const value = Number(candidate.estimate);
  return Number.isFinite(value) && value > 0 ? value : null;
}

export function progressAt(elapsed, estimate) {
  const expected = Number.isFinite(estimate) && estimate > 0 ? estimate : FALLBACK_ESTIMATE;
  const spent = Number.isFinite(elapsed) && elapsed > 0 ? elapsed : 0;
  const knee = 0.85 * expected;
  if (spent <= knee) return 0.85 * spent / knee;
  return 0.85 + 0.14 * (1 - Math.exp(-(spent - knee) / (0.6 * expected)));
}
export function elapsedNow(candidate) {
  return (candidate.elapsed || 0) + (performance.now() - state.polledAt) / 1000;
}

export function renderRouteBox(understood) {
  const models = (state.job?.candidates || []).map((candidate, index) => `<span class="intent" style="--k:${index}">${escapeHtml(candidate.name)}</span>`).join("");
  $("route-box").innerHTML = `<div class="fade">
    <div class="row"><span class="label">Task</span><b>${escapeHtml(understood.task_label)}</b></div>
    <div class="row"><span class="label">Sent</span><span class="sent">${escapeHtml(understood.english)}</span></div>
    ${understood.target ? `<div class="row"><span class="label">Target</span><b>${escapeHtml(understood.target)}</b></div>` : ""}
    <div class="row"><span class="label">Models</span>${models}</div></div>`;
  $("route-box").classList.remove("hidden");
}

export function updateOverall() {
  const job = state.job;
  if (!job) return;
  const all = job.candidates;
  const finished = all.filter(isDone).length;
  const weight = (candidate) => estimateOf(candidate) ?? FALLBACK_ESTIMATE;
  const total = all.reduce((sum, candidate) => sum + weight(candidate), 0) || 1;
  const doneTime = all.reduce((sum, candidate) => sum + (isDone(candidate) ? weight(candidate) : candidate.status === "running" ? weight(candidate) * (state.bars[candidate.model]?.progress || 0) : 0), 0);
  $("progress").classList.toggle("hidden", !ACTIVE.includes(job.status));
  $("progress-bar").style.width = `${Math.min(100, 100 * doneTime / total)}%`;
  $("progress-count").textContent = `${finished} / ${all.length}`;
  const current = all.find((candidate) => candidate.status === "running");
  $("progress-text").textContent = job.status === "waiting" ? "Waiting for another request"
    : job.stage === "reading" ? "Reading the request" : current ? `Running ${current.name}` : "Starting";
}

function rankText(candidate) {
  const done = state.job.candidates.filter((candidate) => candidate.status === "ok").length;
  return candidate.rank ? `${candidate.rank} / ${done}` : "-";
}
export function renderHero() {
  const hero = $("hero");
  hero.classList.add("solo");
  if (!state.image) {
    hero.innerHTML = `<div class="hero-media"><div class="hero-empty">Upload a photo or pick a sample on the left.</div></div>`;
    state.heroModel = null;
    return;
  }
  const ratio = state.image.width && state.image.height ? state.image.width / state.image.height : 1.5;
  const sizing = `aspect-ratio:${ratio};max-height:50vh;max-width:calc(50vh * ${ratio})`;
  const candidate = state.job?.candidates.find((candidate) => candidate.model === state.selected && candidate.status === "ok");
  if (!candidate) {
    hero.innerHTML = `<div class="hero-media"><div class="compare" style="${sizing}"><img class="only" src="${escapeHtml(state.image.url)}" alt="Original photo"><span class="tag l">Original</span></div></div>`;
    state.heroModel = null;
    return;
  }
  const original = state.job.original?.url || state.image.url;
  hero.innerHTML = `
    <div class="hero-media">
      <div class="compare${candidate.transparent ? " checker" : ""}" style="${sizing}">
        <img src="${escapeHtml(candidate.image_url)}" alt="${escapeHtml(candidate.name)} edit">
        <img class="before" src="${escapeHtml(original)}" alt="Original">
        <div class="handle"></div>
        <span class="tag l">Original</span><span class="tag r">Edited</span>
        <input type="range" min="0" max="100" value="50" aria-label="Before and after">
      </div>
      <div class="hero-line"><span>Model <b>${escapeHtml(candidate.name)}</b></span><span>Score <b class="g">${candidate.score.toFixed(2)}</b></span><span>Latency <b>${candidate.seconds.toFixed(1)} s</b></span><span>Rank <b class="hero-rank">${rankText(candidate)}</b></span></div>
    </div>`;
  const box = hero.querySelector(".compare");
  const range = hero.querySelector("input[type=range]");
  range.addEventListener("input", () => box.style.setProperty("--pos", `${range.value}%`));
  if (state.heroModel !== candidate.model) {
    const start = performance.now();
    const sweep = (now) => {
      const progress = Math.min(1, (now - start) / SWEEP_MS);
      const position = 100 - 50 * (1 - Math.pow(1 - progress, 3));
      box.style.setProperty("--pos", `${position}%`);
      range.value = position;
      if (progress < 1 && box.isConnected) requestAnimationFrame(sweep);
    };
    requestAnimationFrame(sweep);
  }
  state.heroModel = candidate.model;
}
export function updateHeroRank() {
  const label = $("hero").querySelector(".hero-rank");
  const candidate = state.job?.candidates.find((candidate) => candidate.model === state.heroModel && candidate.status === "ok");
  if (label && candidate) label.textContent = rankText(candidate);
}

function displayOrder(candidates) {
  if (!state.ranked) return candidates;
  return [...candidates].sort((first, second) => (first.rank || 999) - (second.rank || 999));
}
function failedLine(candidate) {
  if (candidate.stopped && !candidate.seconds) return "not run";
  return `${candidate.stopped ? "stopped" : "failed"} after ${(candidate.seconds || 0).toFixed(1)} s`;
}
export function renderGrid() {
  const grid = $("grid");
  const job = state.job;
  const focused = document.activeElement;
  const focusedCard = focused && grid.contains(focused) ? focused.closest(".card") : null;
  const focusedId = focusedCard?.id || null;
  const focusedLink = Boolean(focused && focused.classList?.contains("dl"));
  grid.innerHTML = "";
  if (!job) return;
  displayOrder(job.candidates).forEach((candidate) => {
    const bar = state.bars[candidate.model] || { progress: 0 };
    const settled = isDone(candidate) && (bar.shown || bar.finishedAt === null);
    const shown = settled ? candidate.status : candidate.status === "queued" ? "queued" : "running";
    const estimate = estimateOf(candidate);
    const element = document.createElement("div");
    element.id = `card-${candidate.model}`;
    element.className = `card ${shown === "ok" ? "done" : shown}${candidate.best && state.ranked ? " winner" : ""}${state.selected === candidate.model ? " selected" : ""}${state.appeared.has(candidate.model) ? "" : " fresh"}`;
    state.appeared.add(candidate.model);
    let media;
    let body;
    if (shown === "ok") {
      const reveal = state.revealed.has(candidate.model) ? "" : "reveal";
      state.revealed.add(candidate.model);
      media = `<div class="media${candidate.transparent ? " checker" : ""}"><span class="rank r${candidate.rank}">#${candidate.rank}</span><img class="${reveal}" src="${escapeHtml(candidate.thumb_url)}" alt="">
        <a class="dl" href="${escapeHtml(candidate.image_url)}" download title="Download" aria-label="Download the ${escapeHtml(candidate.name)} edit"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11m0 0-4.5-4.5M12 15l4.5-4.5"/><path d="M5 19h14"/></svg></a></div>`;
      body = `<div class="line"><b>${escapeHtml(candidate.name)}</b><span class="t">${candidate.seconds.toFixed(1)} s</span><span class="g">${candidate.score.toFixed(2)}</span></div>`;
      element.setAttribute("role", "button");
      element.tabIndex = 0;
      element.setAttribute("aria-label", `Compare ${candidate.name} with the original`);
      element.addEventListener("click", (event) => {
        if (event.target.closest(".dl")) return;
        state.selected = candidate.model;
        renderHero(); renderGrid();
        $("hero").scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      element.addEventListener("keydown", (event) => {
        if (event.target !== element || (event.key !== "Enter" && event.key !== " ")) return;
        event.preventDefault();
        element.click();
      });
    } else if (shown === "failed") {
      media = `<div class="media"><div class="err">${escapeHtml(candidate.error || "no image")}</div></div>`;
      body = `<div class="line"><b>${escapeHtml(candidate.name)}</b><span class="t">${failedLine(candidate)}</span></div>`;
    } else if (shown === "queued") {
      media = `<div class="media"><span class="wait">waiting</span></div>`;
      body = `<div class="title"><b>${escapeHtml(candidate.name)}</b></div>${estimate ? `<div class="note-line">Usually about ${estimate.toFixed(1)} s.</div>` : ""}`;
    } else {
      media = `<div class="media loading-bg"></div>`;
      body = `<div class="title"><b>${escapeHtml(candidate.name)}</b></div><div class="cbar"><i></i></div><div class="cstatus"><span class="el"></span><span class="pc"></span></div>`;
    }
    element.innerHTML = media + `<div class="body">${body}</div>`;
    grid.appendChild(element);
    if (shown === "running") updateCard(candidate, bar);
  });
  if (focusedId) {
    const card = document.getElementById(focusedId);
    const target = card && (focusedLink ? card.querySelector(".dl") : null) || card;
    if (target && target.tabIndex >= 0) target.focus({ preventScroll: true });
  }
}
export function updateCard(candidate, bar) {
  const element = $(`card-${candidate.model}`);
  if (!element) return;
  const fill = element.querySelector(".cbar i");
  if (fill) fill.style.transform = `scaleX(${bar.progress})`;
  const elapsedText = element.querySelector(".el");
  const percent = element.querySelector(".pc");
  if (elapsedText) {
    const elapsed = candidate.status === "running" ? elapsedNow(candidate) : candidate.seconds || 0;
    const estimate = estimateOf(candidate);
    const slow = estimate !== null && elapsed > estimate * 1.15;
    const expected = estimate !== null ? ` of about ${estimate.toFixed(1)} s` : "";
    elapsedText.innerHTML = `${elapsed.toFixed(1)} s${expected}${slow ? ' <span class="slow">slower than usual</span>' : ""}`;
    percent.textContent = `${Math.floor(bar.progress * 100)}%`;
  }
}

export function finishRun() {
  const best = state.job.candidates.find((candidate) => candidate.best);
  if (best && !state.selected) state.selected = best.model;
  updateOverall();
  renderHero();
  const before = new Map([...document.querySelectorAll("#grid .card")].map((element) => [element.id, element.getBoundingClientRect()]));
  state.ranked = true;
  renderGrid();
  document.querySelectorAll("#grid .card").forEach((element, index) => {
    const old = before.get(element.id);
    if (!old) return;
    const now = element.getBoundingClientRect();
    const shiftX = old.left - now.left;
    const shiftY = old.top - now.top;
    if (!shiftX && !shiftY) return;
    element.animate([{ transform: `translate(${shiftX}px, ${shiftY}px)` }, { transform: "none" }],
      { duration: 700, delay: index * 40, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)", fill: "backwards" });
  });
  if (state.job.status === "error") {
    announce(`The request failed: ${state.job.error || "unknown error"}.`);
  } else if (best) {
    announce(`All models finished. Best edit: ${best.name}, score ${best.score.toFixed(2)}.`);
  } else {
    announce("All models finished. No model returned an edit.");
  }
}

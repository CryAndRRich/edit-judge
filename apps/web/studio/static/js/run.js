import { $, ACTIVE, announce, api, isDone, sleep, toast } from "./util.js";
import { resetRun, state } from "./state.js";
import { setRunning, updateRunButton } from "./source.js";
import {
  elapsedNow, finishRun, progressAt, renderGrid, renderHero, renderRouteBox, updateCard, updateHeroRank, updateOverall,
} from "./results.js";

const POLL_MS = 300;
const FINISH_MS = 250;
const MAX_POLL_FAILURES = 5;
const MAX_BACKOFF_MS = 4000;

export async function processRequest() {
  const instruction = $("instruction").value.trim();
  if (!state.image || !instruction || state.running) return;
  const body = { instruction, ...(state.image.kind === "upload" ? { image_id: state.image.id } : { sample_id: state.image.id }) };
  resetRun();
  state.runCount += 1;
  const runNumber = state.runCount;
  setRunning(true);
  renderHero(); renderGrid();
  $("route-box").classList.remove("hidden");
  $("route-box").innerHTML = '<div class="thinking"><span class="spinner"></span>Reading your request</div>';
  $("progress").classList.add("hidden");
  let jobId = null;
  try {
    jobId = await followJob(body);
  } finally {
    setRunning(false);
  }
  if (jobId === null || state.jobId !== jobId) return;
  if (state.job.status === "error") toast(state.job.error || "the job failed");
  await sleep(FINISH_MS + 60);
  if (state.runCount !== runNumber || state.jobId !== jobId) return;
  finishRun();
}

async function followJob(body) {
  let job;
  try {
    job = await api("/api/jobs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (error) {
    $("route-box").classList.add("hidden");
    toast(error.message);
    return null;
  }
  const jobId = job.job_id;
  state.jobId = jobId;
  acceptJob(job);
  renderRouteBox(job.understood);
  $("progress").classList.remove("hidden");
  startTick();
  let failures = 0;
  while (state.jobId === jobId && ACTIVE.includes(state.job.status)) {
    await sleep(failures ? Math.min(MAX_BACKOFF_MS, POLL_MS * 2 ** failures) : POLL_MS);
    if (state.jobId !== jobId) return null;
    try {
      acceptJob(await api(`/api/jobs/${jobId}`));
      failures = 0;
    } catch (error) {
      failures += 1;
      if (failures >= MAX_POLL_FAILURES) {
        acceptJob({ ...state.job, status: "error", error: `lost contact with the server (${error.message})` });
        break;
      }
    }
  }
  return state.jobId === jobId ? jobId : null;
}

function settleStopped(job) {
  if (ACTIVE.includes(job.status) || job.candidates.every(isDone)) return job;
  const stoppedAt = performance.now();
  const candidates = job.candidates.map((candidate) => {
    if (isDone(candidate)) return candidate;
    const bar = state.bars[candidate.model] || (state.bars[candidate.model] = { progress: 0, finishedAt: null });
    bar.finishedAt = stoppedAt;
    bar.shown = true;
    const wasRunning = candidate.status === "running";
    return {
      ...candidate, status: "failed", stopped: true, rank: null, best: false,
      seconds: wasRunning ? elapsedNow(candidate) : 0,
      error: wasRunning ? "stopped: the request failed" : "not run: the request failed",
    };
  });
  return { ...job, candidates };
}

const cardSignature = (candidate) => [candidate.model, candidate.status, candidate.rank, candidate.best, candidate.estimate].join("|");

function acceptJob(incoming) {
  const before = state.job;
  const job = settleStopped(incoming);
  state.job = job;
  state.polledAt = performance.now();
  const changed = !before || before.candidates.length !== job.candidates.length
    || job.candidates.some((candidate, index) => cardSignature(before.candidates[index]) !== cardSignature(candidate));
  const finishedNow = [];
  job.candidates.forEach((candidate) => {
    const bar = state.bars[candidate.model] || (state.bars[candidate.model] = { progress: 0, finishedAt: null });
    if (isDone(candidate) && bar.finishedAt === null) {
      bar.finishedAt = performance.now();
      finishedNow.push(candidate.status === "ok" ? `${candidate.name} finished, score ${candidate.score.toFixed(2)}.` : `${candidate.name} failed.`);
    }
  });
  if (changed) {
    renderGrid();
    updateHeroRank();
  }
  if (finishedNow.length && ACTIVE.includes(job.status)) announce(finishedNow.join(" "));
  if (before && (before.understood.english !== job.understood.english || before.understood.target !== job.understood.target)) {
    renderRouteBox(job.understood);
  }
  updateOverall();
  if (state.tickHandle === null) startTick();
}

function startTick() {
  if (state.tickHandle !== null) cancelAnimationFrame(state.tickHandle);
  state.tickHandle = requestAnimationFrame(tick);
}
function tick() {
  state.tickHandle = null;
  const job = state.job;
  if (!job) return;
  let active = ACTIVE.includes(job.status);
  job.candidates.forEach((candidate) => {
    const bar = state.bars[candidate.model];
    if (!bar) return;
    if (candidate.status === "running") {
      bar.progress = progressAt(elapsedNow(candidate), candidate.estimate);
      updateCard(candidate, bar);
    } else if (bar.finishedAt !== null && !bar.shown) {
      const progress = Math.min(1, (performance.now() - bar.finishedAt) / FINISH_MS);
      const from = bar.from ?? (bar.from = bar.progress);
      bar.progress = from + (1 - from) * (1 - Math.pow(1 - progress, 3));
      updateCard(candidate, bar);
      active = true;
      if (progress >= 1) { bar.shown = true; renderGrid(); }
    }
  });
  if (active) state.tickHandle = requestAnimationFrame(tick);
}

export function initRun() {
  $("instruction").addEventListener("keydown", (event) => { if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); processRequest(); } });
  $("run-btn").addEventListener("click", () => processRequest());
  updateRunButton();
}

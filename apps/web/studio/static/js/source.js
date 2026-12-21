import { $, api, escapeHtml, toast } from "./util.js";
import { resetRun, state } from "./state.js";
import { renderGrid, renderHero } from "./results.js";

const MAX_REQUEST = 100;

function setImage(image) {
  if (state.running) return false;
  state.image = image;
  resetRun();
  document.querySelectorAll(".sample").forEach((element) => element.classList.toggle("active", image.kind === "sample" && element.dataset.id === image.id));
  $("route-box").classList.add("hidden");
  $("progress").classList.add("hidden");
  updateRunButton();
  renderHero(); renderGrid();
  return true;
}

async function uploadFile(file) {
  if (!file) return;
  if (state.running) { toast("wait until the current request finishes"); return; }
  state.uploadToken += 1;
  const token = state.uploadToken;
  const runCount = state.runCount;
  const form = new FormData();
  form.append("file", file);
  state.uploadsPending += 1;
  $("dropzone").classList.add("uploading");
  try {
    const meta = await api("/api/upload", { method: "POST", body: form });
    if (token !== state.uploadToken) return;
    if (state.running || runCount !== state.runCount) {
      toast("the photo arrived while a request was running: add it again to use it");
      return;
    }
    setImage({ kind: "upload", id: meta.image_id, url: meta.url, width: meta.width, height: meta.height, name: meta.filename });
  } catch (error) {
    if (token === state.uploadToken) toast(error.message);
  } finally {
    state.uploadsPending -= 1;
    if (state.uploadsPending === 0) $("dropzone").classList.remove("uploading");
  }
}

export async function loadSamples() {
  try {
    state.samples = (await api("/api/samples")).samples;
  } catch (error) {
    state.samples = [];
  }
  $("samples").innerHTML = state.samples.map((sample) =>
    `<button class="sample" type="button" data-id="${escapeHtml(sample.id)}" title="${escapeHtml(sample.instruction)}"><img src="${escapeHtml(sample.url)}" alt="${escapeHtml(sample.instruction)}" loading="lazy"></button>`).join("");
  if (!state.image && state.samples.length) {
    const first = state.samples[0];
    const requestEmpty = !state.requestTouched && !$("instruction").value.trim();
    pickSample(first, requestEmpty);
  }
}
function pickSample(sample, withInstruction = true) {
  const applied = setImage({ kind: "sample", id: sample.id, url: sample.url, width: sample.width, height: sample.height, name: sample.file });
  if (applied && withInstruction) setInstruction(sample.instruction);
}

export function fitRequest() {
  const box = $("instruction");
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight}px`;
  $("char-count").textContent = `${box.value.length} / ${MAX_REQUEST}`;
  updateRunButton();
}
function setInstruction(text) {
  $("instruction").value = text.slice(0, MAX_REQUEST);
  fitRequest();
}
export function updateRunButton() {
  $("run-btn").disabled = state.running || !state.image || !$("instruction").value.trim();
}
export function setRunning(running) {
  state.running = running;
  $("run-btn").classList.toggle("loading", running);
  $("run-label").textContent = running ? "Processing" : "Process";
  updateRunButton();
}

export function initSource() {
  $("dropzone").addEventListener("click", () => $("file-input").click());
  $("dropzone").addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); $("file-input").click(); } });
  $("file-input").addEventListener("change", (event) => { uploadFile(event.target.files[0]); event.target.value = ""; });
  ["dragenter", "dragover"].forEach((name) => $("dropzone").addEventListener(name, (event) => { event.preventDefault(); $("dropzone").classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((name) => $("dropzone").addEventListener(name, () => $("dropzone").classList.remove("dragover")));
  $("dropzone").addEventListener("drop", (event) => { event.preventDefault(); uploadFile(event.dataTransfer.files[0]); });
  document.addEventListener("paste", (event) => {
    const item = [...(event.clipboardData?.items || [])].find((entry) => entry.type.startsWith("image/"));
    if (item) uploadFile(item.getAsFile());
  });
  $("samples").addEventListener("click", (event) => {
    const button = event.target.closest(".sample");
    if (!button || state.running) return;
    const sample = state.samples.find((row) => row.id === button.dataset.id);
    if (sample) pickSample(sample);
  });
  $("instruction").addEventListener("input", () => { state.requestTouched = true; fitRequest(); });
}

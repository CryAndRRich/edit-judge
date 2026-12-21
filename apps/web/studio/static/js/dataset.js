import { $, api, formatNumber, toast } from "./util.js";
import { accuracy, agreement, columns, donut, heatmap, pipeline, scatter, share } from "./charts.js";

let datasetLoad = null;
let renderCount = 0;

function loadDataset() {
  if (!datasetLoad) datasetLoad = api("/api/dataset").catch((error) => { datasetLoad = null; throw error; });
  return datasetLoad;
}

export async function showDataset() {
  renderCount += 1;
  const call = renderCount;
  let data;
  try {
    data = await loadDataset();
  } catch (error) {
    if (call === renderCount) toast(error.message);
    return;
  }
  if (call !== renderCount) return;
  const stat = (label, value, small = "", decimals = 0) => `<div class="stat"><div class="k">${label}</div><div class="v"><span data-to="${value}" data-dec="${decimals}">0</span>${small ? ` <small>${small}</small>` : ""}</div></div>`;
  const categories = data.categories;
  const editsTotal = data.edits_per_sample.reduce((sum, row) => sum + row[1], 0);
  $("view-dataset").innerHTML = `
    <section class="stats stats6 anim">${stat("Websites", data.stats.websites)}${stat("Languages", data.stats.languages)}${stat("Images", data.stats.images)}${stat("Tasks", data.stats.tasks)}${stat("Models", data.stats.models)}${stat("Size", data.stats.size_gb, "GB", 1)}</section>
    <div class="ds-grid">
      <section class="surface ds-card ds-full anim"><h3>From community posts to the edit assistant</h3>${pipeline(data.pipeline)}</section>
      <div class="ds-split">
        <section class="surface ds-card anim"><h3>What people ask for: operation x subject</h3>${heatmap(categories)}
          <p class="caption">${formatNumber(categories.labels)} labels of the ${formatNumber(categories.samples)} samples. Removing is the most common request (<b>${share(categories, "Remove")}%</b>), most requests are about people (<b>${share(categories, null, "Person")}%</b>) or the background (<b>${share(categories, null, "Background")}%</b>).</p></section>
        <div class="ds-stack">
          <section class="surface ds-card anim"><h3>Image filters</h3>${donut(data.filters, ["#10b981", "#f59e0b", "#e11d48"], "images")}</section>
          <section class="surface ds-card anim"><h3>Splits (pairs, by sample)</h3>${donut(data.splits_pairs, ["#2563eb", "#f59e0b", "#db2777"], "pairs")}</section>
        </div>
      </div>
      <section class="surface ds-card anim"><h3>Request length</h3>${columns(data.request_words.bins)}
        <p class="caption">Words per request, in steps of 10, median <b>${data.request_words.median}</b>.</p></section>
      <section class="surface ds-card anim"><h3>Edits per sample</h3>${columns(data.edits_per_sample)}
        <p class="caption">Two thirds of the samples (<b>${Math.round(100 * data.edits_per_sample[0][1] / editsTotal)}%</b>) have exactly two edits.</p></section>
      <section class="surface ds-card anim"><h3>Team ranking: how often members agree</h3>${agreement(data.agreement)}</section>
      <section class="surface ds-card ds-wide anim"><h3>The scorer: pairwise accuracy on ${formatNumber(data.scorer_accuracy.test_pairs)} test pairs</h3>${accuracy(data.scorer_accuracy)}
        <p class="caption">Red dashed line: a random ranking (${data.scorer_accuracy.chance}). A small head on frozen SigLIP features is level with the 7B editing judges.</p></section>
      <section class="surface ds-card anim"><h3>Accuracy against speed</h3>${scatter(data.scorer_speed)}
        <p class="caption">Up is more accurate, left is faster. Ours needs 1.9 GB of GPU memory, the 7B judges 18 to 20 GB.</p></section>
    </div>`;
  blockWatcher.disconnect();
  $("view-dataset").querySelectorAll(".anim").forEach((element) => blockWatcher.observe(element));
}

function countUp(element) {
  const target = Number(element.dataset.to);
  const decimals = Number(element.dataset.dec || 0);
  const start = performance.now();
  const step = (now) => {
    const progress = Math.min(1, (now - start) / 1200);
    element.textContent = (target * (1 - Math.pow(1 - progress, 3))).toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals });
    if (progress < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
const blockWatcher = new IntersectionObserver((entries) => entries.forEach((entry) => {
  if (!entry.isIntersecting) return;
  entry.target.classList.add("in");
  entry.target.querySelectorAll("[data-to]").forEach(countUp);
  blockWatcher.unobserve(entry.target);
}), { threshold: 0.12 });

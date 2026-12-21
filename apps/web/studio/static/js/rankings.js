import { $, api, escapeHtml, toast } from "./util.js";

let rankingsLoad = null;
let renderCount = 0;

function loadRankings() {
  if (!rankingsLoad) rankingsLoad = api("/api/rankings").catch((error) => { rankingsLoad = null; throw error; });
  return rankingsLoad;
}

export async function showRankings() {
  renderCount += 1;
  const call = renderCount;
  let rankings;
  try {
    rankings = await loadRankings();
  } catch (error) {
    if (call === renderCount) toast(error.message);
    return;
  }
  if (call !== renderCount) return;
  $("rank-grid").innerHTML = rankings.tasks.map((task, card) => {
    const rows = task.rows.map((row, index) => `<tr class="${row.place === 1 ? "p1" : ""}" style="--r:${index}">
      <td><span class="pos">${row.place}</span><b>${escapeHtml(row.name)}</b>${row.live ? '<span class="live-dot" title="Runs in the live demo" aria-label="Runs in the live demo"></span>' : ""}</td>
      <td class="num">${row.score.toFixed(2)}</td><td class="num">${row.estimate.toFixed(1)}</td></tr>`).join("");
    return `<section class="surface rank-card" style="--i:${card}"><h3>${escapeHtml(task.label)}</h3><div class="table-scroll"><table class="lb">
      <thead><tr><th>Model</th><th class="num">Score</th><th class="num" title="one photo on the demo GPU, the model's load from disk included">s/image</th></tr></thead><tbody>${rows}</tbody></table></div></section>`;
  }).join("");
}

import { $ } from "./util.js";
import { showRankings } from "./rankings.js";
import { showDataset } from "./dataset.js";

const VIEWS = ["assistant", "rankings", "dataset"];

function movePill() {
  const active = document.querySelector(".view-switch button.active");
  const pill = document.querySelector(".tab-pill");
  if (!active || !pill) return;
  pill.style.width = `${active.offsetWidth}px`;
  pill.style.transform = `translateX(${active.offsetLeft}px)`;
}

function showView(name) {
  VIEWS.forEach((view) => {
    $("tab-" + view).classList.toggle("active", view === name);
    $("tab-" + view).setAttribute("aria-selected", String(view === name));
    $("view-" + view).classList.toggle("hidden", view !== name);
  });
  $("layout").classList.toggle("wide", name !== "assistant");
  movePill();
  const layout = $("layout");
  layout.classList.remove("enter");
  void layout.offsetWidth;
  layout.classList.add("enter");
  if (name === "rankings") showRankings();
  if (name === "dataset") showDataset();
}

const viewOfHash = () => (VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "assistant");

export function initViews() {
  VIEWS.forEach((view) => $("tab-" + view).addEventListener("click", () => { showView(view); history.replaceState(null, "", "#" + view); }));
  window.addEventListener("hashchange", () => showView(viewOfHash()));
  window.addEventListener("resize", movePill);
  if (document.fonts) document.fonts.ready.then(movePill);
  showView(viewOfHash());
}

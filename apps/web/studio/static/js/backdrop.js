import { $, api, escapeHtml } from "./util.js";

const COLUMNS = 6;

export async function loadBackdrop() {
  try {
    fillCollage((await api("/api/backdrop")).photos);
  } catch (error) {
    fillCollage([]);
  }
}

function fillCollage(urls) {
  if (!urls.length) return;
  const perColumn = Math.ceil(urls.length / COLUMNS);
  $("collage").innerHTML = Array.from({ length: COLUMNS }, (_, column) => {
    const photos = urls.slice(column * perColumn, (column + 1) * perColumn);
    const tiles = photos.map((url, row) => {
      const tilt = ((column * 7 + row * 5) % 9) - 4;
      return `<figure class="collage-tile" style="--rot:${tilt}deg"><img src="${escapeHtml(url)}" alt="" decoding="async"></figure>`;
    }).join("");
    return `<div class="fall" style="--speed:${11 + column * 2}s;--delay:-${column * 3.5}s">${tiles}${tiles}</div>`;
  }).join("");
  const images = [...$("collage").querySelectorAll("img")];
  Promise.all(images.map((image) => image.decode().catch(() => null))).then(spaceColumns);
  window.addEventListener("resize", spaceColumns);
}

function spaceColumns() {
  const GAP = 28;
  $("collage").querySelectorAll(".fall").forEach((fall) => {
    const tiles = [...fall.children].slice(0, fall.children.length / 2);
    const photos = tiles.reduce((sum, tile) => sum + tile.querySelector("img").offsetHeight, 0);
    const tallest = Math.max(...tiles.map((tile) => tile.offsetHeight));
    const needed = window.innerHeight + 120 + tallest;
    fall.style.setProperty("--gap", `${Math.max(GAP, Math.ceil((needed - photos) / tiles.length))}px`);
  });
}

const IDLE_MS = 30000;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let idleTimer = null;

function setBackgroundMoving(moving) {
  document.body.classList.toggle("still", !moving);
}
function wake() {
  if (reducedMotion.matches || document.hidden || !document.hasFocus()) return;
  setBackgroundMoving(true);
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => setBackgroundMoving(false), IDLE_MS);
}
function rest() {
  clearTimeout(idleTimer);
  setBackgroundMoving(false);
}

export function initBackgroundMotion() {
  ["pointermove", "pointerdown", "keydown", "wheel", "touchstart"].forEach((type) =>
    window.addEventListener(type, wake, { passive: true }));
  window.addEventListener("focus", wake);
  window.addEventListener("blur", rest);
  document.addEventListener("visibilitychange", () => (document.hidden ? rest() : wake()));
  const onMotionChange = () => (reducedMotion.matches ? rest() : wake());
  if (reducedMotion.addEventListener) reducedMotion.addEventListener("change", onMotionChange);
  else if (reducedMotion.addListener) reducedMotion.addListener(onMotionChange);
  setBackgroundMoving(false);
  wake();
}

export const $ = (id) => document.getElementById(id);
export const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char]));
export const sleep = (millis) => new Promise((resolve) => setTimeout(resolve, millis));
export const formatNumber = (value) => value.toLocaleString("en-US");
export const compact = (value) => (value >= 1000 ? `${(value / 1000).toFixed(1)}k` : String(value));

export const ACTIVE = ["waiting", "running"];
export const isDone = (candidate) => candidate.status === "ok" || candidate.status === "failed";

export async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch (error) { body = null; }
  if (!response.ok) throw new Error((body && body.detail) || `${response.status} ${response.statusText}`);
  return body;
}

export function toast(message) {
  const element = document.createElement("div");
  element.className = "toast error";
  element.innerHTML = `<b>Something went wrong</b> <span>${escapeHtml(message)}</span>`;
  $("toasts").appendChild(element);
  setTimeout(() => element.remove(), 6000);
}

export function announce(message) {
  const region = $("announcer");
  if (!region) return;
  region.textContent = "";
  requestAnimationFrame(() => { region.textContent = message; });
}

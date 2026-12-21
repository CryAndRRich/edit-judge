import { $ } from "./util.js";

export function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const next = theme === "dark" ? "light" : "dark";
  $("theme-btn").setAttribute("aria-label", `Switch to ${next} mode`);
  $("theme-btn").title = `Switch to ${next} mode`;
  try { localStorage.setItem("ej-theme", theme); } catch (error) {  }
}

export function initTheme() {
  $("theme-btn").addEventListener("click", () => setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark"));
  let savedTheme = null;
  try { savedTheme = localStorage.getItem("ej-theme"); } catch (error) { savedTheme = null; }
  setTheme(savedTheme === "dark" ? "dark" : "light");
}

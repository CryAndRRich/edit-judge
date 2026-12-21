import { initTheme } from "./theme.js";
import { renderHero } from "./results.js";
import { fitRequest, initSource, loadSamples } from "./source.js";
import { initRun } from "./run.js";
import { initViews } from "./views.js";
import { initBackgroundMotion, loadBackdrop } from "./backdrop.js";

initTheme();
initSource();
initRun();
fitRequest();
renderHero();
loadSamples();
loadBackdrop();
initViews();
initBackgroundMotion();

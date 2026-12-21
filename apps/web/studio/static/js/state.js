export const state = {
  image: null,
  samples: [],
  job: null,
  jobId: null,
  polledAt: 0,
  bars: {},
  selected: null,
  heroModel: null,
  ranked: false,
  appeared: new Set(),
  revealed: new Set(),
  running: false,
  runCount: 0,
  uploadToken: 0,
  uploadsPending: 0,
  requestTouched: false,
  tickHandle: null,
};

export function resetRun() {
  if (state.tickHandle !== null) cancelAnimationFrame(state.tickHandle);
  state.tickHandle = null;
  state.job = null; state.jobId = null; state.selected = null; state.heroModel = null; state.bars = {};
  state.ranked = false; state.appeared = new Set(); state.revealed = new Set();
}

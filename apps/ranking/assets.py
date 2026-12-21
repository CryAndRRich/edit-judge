RANK_COLORS = ["#d4af37", "#a8a9ad", "#8c5a2b", "#16a34a", "#2563eb",
               "#9333ea", "#db2777", "#0891b2", "#ea580c", "#84cc16", "#64748b"]
RANK_NAMES = ["gold", "silver", "bronze", "green", "blue", "purple", "pink", "cyan", "orange", "lime"]

GUIDE = {
    "What you do": """
For every sample you see **the original photo** (red frame), **the edit request** written by the
person who posted it, and **2 to 14 edits** made by other people. Rank the edits from best to worst.

Your work is saved to `results/<chunk>__<your name>.json` (the name in lower case, without accents) every time
you move to another sample. You can close the app at any time: open the same chunk with the same name (case and
accents do not matter) and you continue where you stopped.
The sample on screen is saved when you leave it (Previous, Next, a number under Detail, or Back to chunk
list), so move on before closing the app. When a chunk is finished, send that file to the coordinator.
""",
    "How to rank": f"""
- **Click an edit** without a rank: it gets the best rank still free (the first click is rank 1).
- **Click a ranked edit again**: it loses its rank, and the edits ranked below it move up one place.
- Every rank has its own frame colour: {", ".join(f"{index + 1} = {colour}" for index, colour in enumerate(RANK_NAMES))},
  and slate for rank 11 and lower. The rank is also written above the image.
- When two edits are left, clicking one of them ranks the other one last, so a sample with two edits
  needs one click.
- **Zoom** (top right of an image, or a click on the original) shows the full-size image. Inside it, the left
  and right arrow keys move between the images of the sample, and Esc or a click closes it.
- Move with **< Previous** and **Next >**, the left and right arrow keys, or by clicking a number under
  **Detail**. Leaving a sample saves its ranking. A sample left with no complete ranking and no skipping
  reason stays unranked, and you can come back to it later.
- **Detail** shows every sample of the chunk: grey = not done yet, green = ranked, yellow = skipped.
- **Back to chunk list** saves the sample on screen and lets you open another chunk.
- Ties are not allowed: always decide which edit is better, even when they are close.
""",
    "What \"better\" means, in order of importance": """
1. **Does what was asked.** Read the request carefully; an edit that ignores it loses, even if it looks nice.
2. **Looks natural and well made.** No visible artefacts, halos, smudges, odd colours, or distorted faces.
3. **Keeps the rest of the photo.** Parts the request did not mention should stay as they were.
""",
    "Skipping a sample": """
Skip only when a sample cannot be ranked fairly: the request is unclear or is not an edit request,
the edits are jokes or unrelated, images are broken or the original is wrong, or the content is
inappropriate.

Write the reason in **Skipping reason** and move on. While a reason is written, edits cannot be
ranked; while any edit is ranked, no reason can be written (click the ranked edits again to clear them).
""",
}

CSS = """
.progress-wrap {height: 10px; background: var(--border-color-primary); border-radius: 999px; overflow: hidden;}
.progress-wrap {display: flex;}
.pg-ranked {height: 100%; background: #22c55e;}
.pg-skipped {height: 100%; background: #eab308;}
.sq-grid {display: flex; flex-wrap: wrap; gap: 6px; padding: 4px 0;}
.sq {width: 44px; height: 32px; border-radius: 8px; border: 1px solid rgba(0, 0, 0, 0.15); font-size: 0.8rem;
     font-weight: 600; cursor: pointer; color: #1f2937; display: inline-flex; align-items: center;
     justify-content: center; padding: 0 !important; margin: 0; line-height: 1; text-align: center;}
.sq.todo {background: #e5e7eb;}
.sq.ranked {background: #22c55e; color: #ffffff;}
.sq.skipped {background: #eab308; color: #1f2937;}
.sq.here {outline: 3px solid #4f46e5; outline-offset: 1px;}
.sq:hover {filter: brightness(0.92);}
.progress-text {font-size: 0.9rem; margin-top: 6px; color: var(--body-text-color-subdued);}
.sample-header {align-self: center;}
.status-line p {color: var(--body-text-color-subdued);}
.inline-row {align-items: center !important; flex-wrap: nowrap !important;}
.inline-label {flex-grow: 0 !important; min-width: max-content !important;}
.inline-label p {margin: 0 !important; font-weight: 600; white-space: nowrap;}
.guide-acc {padding: 0 !important; overflow: hidden; border: none !important; margin-bottom: 6px;}
.guide-acc > .label-wrap {background: #2563eb !important; color: #ffffff !important; padding: 12px 16px !important;
                          font-weight: 600; margin: 0 !important;}
.guide-acc > .label-wrap * {color: #ffffff !important;}
.guide-acc > .label-wrap + div {background: #1e293b; padding: 6px 18px 10px;}
.guide-acc > .label-wrap + div * {color: #e2e8f0 !important; background: transparent !important; border-color: transparent !important;}
.guide-acc > .label-wrap + div code {background: #334155 !important; padding: 1px 5px; border-radius: 4px;}

.gal {position: relative;}
.gal-hint {font-size: 0.9rem; min-height: 1.4em; margin: 0 0 8px 2px; color: var(--body-text-color-subdued);}
.gal-hint.warn {color: #dc2626; font-weight: 600;}
.gal-grid {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px;}
@media (max-width: 900px) {.gal-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.gal.loading .gal-grid {opacity: 0.25; pointer-events: none;}
.gal.loading::after {content: "Loading the next sample..."; position: absolute; top: 40px; left: 0; right: 0;
                     text-align: center; font-weight: 600; color: var(--body-text-color);}
.card {cursor: pointer; user-select: none; min-width: 0;}
.card.original {cursor: zoom-in;}
.card-label {font-size: 0.85rem; font-weight: 600; margin: 0 0 4px 2px; color: var(--body-text-color-subdued);
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.frame {position: relative; height: 320px; border: 5px solid var(--border-color-primary); border-radius: 12px;
        overflow: hidden; background: var(--background-fill-secondary); display: flex; align-items: center;
        justify-content: center;}
.frame::before {content: "Loading..."; position: absolute; font-size: 0.85rem; color: var(--body-text-color-subdued);}
.frame.broken::before {content: "This image could not be loaded";}
.frame img {position: relative; width: 100%; height: 100%; object-fit: contain; margin: 0 !important;
            border-radius: 0 !important; opacity: 0; transition: opacity 0.12s;}
.frame img.ready {opacity: 1;}
.card.original .frame {border-color: #dc2626;}
.card.unranked:hover .frame {border-color: #94a3b8;}
.zoom {position: absolute; top: 8px; right: 8px; z-index: 2; padding: 3px 9px !important; border-radius: 6px;
       border: none; background: rgba(15, 23, 42, 0.72); color: #ffffff; font-size: 0.75rem; cursor: zoom-in;}
.zoom:hover {background: rgba(15, 23, 42, 0.92);}
.preload {display: none;}
""" + "".join(
    f".card.rank-{rank} .frame {{border-color: {colour};}}\n"
    for rank, colour in zip([*map(str, range(1, 11)), "x"], RANK_COLORS))


HEAD = """
<style>
.lightbox {position: fixed; inset: 0; z-index: 10000; background: rgba(0, 0, 0, 0.9); display: none;
           flex-direction: column; align-items: center; justify-content: center; cursor: zoom-out;}
.lightbox.open {display: flex;}
.lightbox img {max-width: 96vw; max-height: 88vh; object-fit: contain;}
.lightbox .lb-cap {color: #e5e7eb; margin-top: 12px; font: 600 0.95rem system-ui, sans-serif;}
</style>
<script>
(() => {
  const ER = window.editRank = {};
  const gal = () => document.querySelector('#gallery .gal');
  const reasonBox = () => document.querySelector('#reason-box textarea');
  const orderOf = (g) => JSON.parse(g.dataset.order || '[]');

  function hint(g, text, warn) {
    const h = g.querySelector('.gal-hint');
    if (h) { h.textContent = text; h.classList.toggle('warn', !!warn); }
  }

  function paint(g) {
    const o = orderOf(g), n = +g.dataset.n;
    g.querySelectorAll('.card.edit').forEach((c) => {
      const r = o.indexOf(+c.dataset.i) + 1;
      c.className = 'card edit ' + (r ? 'ranked rank-' + (r <= 10 ? r : 'x') : 'unranked');
      c.querySelector('.card-label').textContent = r ? 'Rank ' + r : 'Not ranked (click to rank)';
    });
    const box = reasonBox();
    if (box) box.disabled = o.length > 0;
    hint(g, o.length === n ? 'Ranking complete. Move to another sample to save it.'
         : o.length ? 'Ranked ' + o.length + ' of ' + n + '. Click the next best edit.'
         : 'Click the edits from best to worst.');
  }

  function init() {
    document.querySelectorAll('.gal:not([data-ready])').forEach((g) => {
      g.dataset.ready = '1';
      g.querySelectorAll('img').forEach((im) => { if (im.complete && im.naturalWidth) im.classList.add('ready'); });
      paint(g);
    });
  }
  new MutationObserver(init).observe(document.documentElement, {childList: true, subtree: true});
  document.addEventListener('load', (e) => {
    if (e.target.tagName === 'IMG') e.target.classList.add('ready');
  }, true);
  document.addEventListener('error', (e) => {
    const f = e.target.tagName === 'IMG' && e.target.closest('.frame');
    if (f) f.classList.add('broken');
  }, true);

  let lb = null, items = [], at = 0;
  function show() {
    if (!lb) {
      lb = document.createElement('div');
      lb.className = 'lightbox';
      lb.innerHTML = '<img alt=""><div class="lb-cap"></div>';
      lb.addEventListener('click', () => lb.classList.remove('open'));
      document.body.appendChild(lb);
    }
    const c = items[at], img = lb.querySelector('img');
    img.src = c.querySelector('.frame img').src;           // the smaller copy shows at once
    if (c.dataset.full && c.dataset.full !== img.src) {
      const full = new Image();
      full.onload = () => { if (items[at] === c && lb.classList.contains('open')) img.src = full.src; };
      full.src = c.dataset.full;
    }
    lb.querySelector('.lb-cap').textContent = c.querySelector('.card-label').textContent + '   (' + (at + 1)
      + ' of ' + items.length + ', left and right arrows to browse, Esc or click to close)';
    lb.classList.add('open');
  }
  function openViewer(card) {
    items = [...card.closest('.gal').querySelectorAll('.card')];
    at = items.indexOf(card);
    show();
  }

  document.addEventListener('click', (e) => {
    const card = e.target.closest && e.target.closest('#gallery .card');
    if (!card) return;
    const g = card.closest('.gal');
    if (e.target.closest('.zoom') || card.classList.contains('original')) { openViewer(card); return; }
    if (g.classList.contains('loading')) return;
    const box = reasonBox();
    if (box && box.value.trim()) { hint(g, 'Clear the skipping reason before ranking edits.', true); return; }
    const o = orderOf(g), i = +card.dataset.i, n = +g.dataset.n, k = o.indexOf(i);
    if (k >= 0) {
      o.splice(k, 1);                                       // lower ranks move up by one
    } else {
      o.push(i);
      if (o.length === n - 1) for (let j = 0; j < n; j++) if (!o.includes(j)) o.push(j);  // the last one left
    }
    g.dataset.order = JSON.stringify(o);
    paint(g);
  });

  ER.leave = () => {
    const g = gal();
    if (!g) return JSON.stringify({token: null, order: []});
    g.classList.add('loading');
    return JSON.stringify({token: g.dataset.token || null, order: orderOf(g)});
  };
  ER.nav = (...args) => [args[0], args[1], ER.leave()];

  document.addEventListener('keydown', (e) => {
    if (lb && lb.classList.contains('open')) {
      const step = {ArrowLeft: -1, ArrowRight: 1}[e.key];
      if (e.key === 'Escape') lb.classList.remove('open');
      else if (step) { at = (at + step + items.length) % items.length; show(); }
      else return;
      e.preventDefault();
      return;
    }
    const t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const id = {ArrowLeft: 'prev-btn', ArrowRight: 'next-btn'}[e.key];
    if (!id) return;
    let el = document.getElementById(id);
    if (el && el.tagName !== 'BUTTON') el = el.querySelector('button') || el;
    if (el && el.offsetParent !== null) { e.preventDefault(); el.click(); }
  });
})();
</script>
"""

NAV_JS = "(...args) => window.editRank.nav(...args)"

GRID_JS = """
element.addEventListener('click', (e) => {
  const b = e.target.closest('[data-idx]');
  if (b) trigger('click', {idx: parseInt(b.dataset.idx, 10), order: window.editRank.leave()});
});
"""

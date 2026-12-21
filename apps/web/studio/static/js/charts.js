import { compact, escapeHtml, formatNumber } from "./util.js";

export function columns(rows) {
  const top = Math.max(...rows.map((row) => row[1]));
  return `<div class="vbars">${rows.map(([label, count], index) => `<div class="vbar" style="--i:${index}"><span class="v">${compact(count)}</span><span class="col"><i style="--h:${(100 * count / top).toFixed(1)}%"></i></span><span class="k">${escapeHtml(label)}</span></div>`).join("")}</div>`;
}
export function donut(parts, colors, unit) {
  const total = parts.reduce((sum, part) => sum + part[1], 0);
  const circle = 2 * Math.PI * 42;
  let offset = 0;
  const segments = parts.map(([, count], index) => {
    const length = circle * count / total;
    const svg = `<circle class="seg" r="42" cx="60" cy="60" style="--len:${length.toFixed(2)};--off:${(-offset).toFixed(2)};--i:${index};stroke:${colors[index]}"/>`;
    offset += length;
    return svg;
  }).join("");
  return `<div class="donut-row"><div class="donut"><svg viewBox="0 0 120 120"><circle class="ring" r="42" cx="60" cy="60"/>${segments}</svg>
    <div class="donut-c"><b data-to="${total}">0</b><span>${escapeHtml(unit)}</span></div></div>
    <div class="legend">${parts.map(([label, count], index) => `<span><i style="background:${colors[index]}"></i>${escapeHtml(label)}<b>${formatNumber(count)}</b></span>`).join("")}</div></div>`;
}
export function pipeline(groups) {
  let index = 0;
  const group = (block, number) => `<div class="pipe-group" style="--g:${number}"><div class="pipe-title">${escapeHtml(block.group)}</div><div class="pipe-row">${block.steps.map(([title, detail]) =>
    `<div class="pipe-step" style="--i:${index++}"><b>${escapeHtml(title)}</b><span>${escapeHtml(detail)}</span></div>`).join("")}</div></div>`;
  return `<div class="pipe2">${groups.map((block, number) => group(block, number)).join('<div class="pipe-link" aria-hidden="true"></div>')}</div>`;
}
export function heatmap(categories) {
  const counts = categories.counts;
  const max = Math.max(...Object.values(counts).flat());
  const strength = (count) => (count ? Math.log(count + 1) / Math.log(max + 1) : 0);
  const head = `<span></span>${categories.operations.map(([, short]) => `<span class="hd">${escapeHtml(short)}</span>`).join("")}<span class="hd">All</span>`;
  const rows = categories.subjects.map((subject, row) => {
    const cells = categories.operations.map(([operation], column) => {
      const count = counts[operation][row];
      const alpha = strength(count);
      return `<span class="cell${count ? "" : " zero"}${alpha > 0.62 ? " dark" : ""}" style="--a:${(0.08 + 0.92 * alpha).toFixed(2)};--d:${row + column}" title="${escapeHtml(operation)}, ${escapeHtml(subject)}: ${formatNumber(count)}">${count || ""}</span>`;
    }).join("");
    const total = categories.operations.reduce((sum, [operation]) => sum + counts[operation][row], 0);
    return `<span class="rk">${escapeHtml(subject.replace("/", ", ").replace("-", " "))}</span>${cells}<span class="tot">${formatNumber(total)}</span>`;
  }).join("");
  const totals = `<span class="rk"><b>All</b></span>${categories.operations.map(([operation]) => `<span class="tot col-total">${compact(counts[operation].reduce((sum, count) => sum + count, 0))}</span>`).join("")}<span class="tot">${compact(categories.labels)}</span>`;
  return `<div class="heat">${head}${rows}${totals}</div>`;
}
export function share(categories, operation, subject) {
  const counts = categories.counts;
  const total = operation ? counts[operation].reduce((sum, count) => sum + count, 0)
    : Object.values(counts).reduce((sum, row) => sum + row[categories.subjects.indexOf(subject)], 0);
  return Math.round(100 * total / categories.labels);
}
export function agreement(rows) {
  return rows.map(([label, team, chance], index) => `<div class="agree"><div class="agree-k">${escapeHtml(label)}</div>
    <div class="pair"><span class="track"><i class="gx" style="--w:${team}%;--i:${index}"></i><u style="left:${chance}%" title="chance ${chance}%"></u></span><b>${team.toFixed(1)}%</b></div></div>`).join("")
    + `<div class="agree-note"><u></u>agreement if everyone ranked at random</div>`;
}
export function accuracy(data) {
  const high = 0.7;
  const toPercent = (value) => `${(100 * value / high).toFixed(1)}%`;
  const ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7].map((value) => `<span style="left:${toPercent(value)}">${value.toFixed(1)}</span>`).join("");
  return `<div class="acc"><span></span><span class="ticks">${ticks}</span><span></span>${data.rows.map(([label, value, kind], index) => `<span class="k ${kind}">${escapeHtml(label)}</span>
    <span class="plot"><i class="gx ${kind}" style="--w:${toPercent(value)};--i:${index}"></i><u style="left:${toPercent(data.chance)}"></u></span>
    <span class="n ${kind}">${value.toFixed(3)}</span>`).join("")}</div>`;
}
export function scatter(points) {
  const toX = (millis) => 46 + (Math.log10(millis) - 1.7) / 2.78 * 334;
  const toY = (value) => 200 - (value - 0.475) / 0.11 * 182;
  const ticksX = [[100, "0.1 s"], [300, "0.3 s"], [1000, "1 s"], [3000, "3 s"], [10000, "10 s"], [30000, "30 s"]].map(([millis, label]) =>
    `<line class="grid-line" x1="${toX(millis)}" x2="${toX(millis)}" y1="12" y2="200"/><text class="axis" x="${toX(millis)}" y="213" text-anchor="middle">${label}</text>`).join("");
  const ticksY = [0.50, 0.55].map((value) => `<line class="grid-line" x1="46" x2="380" y1="${toY(value)}" y2="${toY(value)}"/><text class="axis" x="40" y="${toY(value) + 3}" text-anchor="end">${value.toFixed(2)}</text>`).join("");
  const dots = points.map((point, index) => {
    const ours = point.ours ? " ours" : "";
    const labelShift = point.label_left ? -8 : 8;
    return `<circle class="pt${ours}" cx="${toX(point.ms).toFixed(1)}" cy="${toY(point.accuracy).toFixed(1)}" r="${point.ours ? 6 : 4.5}" style="--i:${index}"/>
      <text class="lbl${ours}" x="${(toX(point.ms) + labelShift).toFixed(1)}" y="${(toY(point.accuracy) + 3).toFixed(1)}" text-anchor="${point.label_left ? "end" : "start"}" style="--i:${index}">${escapeHtml(point.name)}</text>`;
  }).join("");
  return `<svg class="scatter" viewBox="0 0 400 232" role="img" aria-label="Test accuracy against seconds to score one pair">${ticksX}${ticksY}${dots}
    <text class="axis-title" x="213" y="229" text-anchor="middle">Seconds to score one pair</text>
    <text class="axis-title" transform="translate(10 106) rotate(-90)" text-anchor="middle">Test accuracy</text></svg>`;
}

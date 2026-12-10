"use strict";

const grid = document.querySelector("#joint-grid");
const template = document.querySelector("#joint-template");
const frameInput = document.querySelector("#frame");
const playhead = document.querySelector("#playhead");
const timeRange = document.querySelector("#time-range");
const expand = document.querySelector("#expand");
const plotPadding = { left: 35, right: 10, top: 6, bottom: 15 };
const measuredColor = "#276cbb";
const targetColor = "#008575";
const limitColor = "#b23d46";

let cards = [];
let currentWindow;
let requestedWindow;
let state;
let socket;

function readableName(name) {
  const words = name.replace(/_joint$/, "").replaceAll("_", " ");
  return words[0].toUpperCase() + words.slice(1);
}

function format(value) {
  return Number.isFinite(value) ? value.toFixed(2) : "—";
}

function renderCard(name) {
  const node = template.content.firstElementChild.cloneNode(true);
  const title = readableName(name);
  node.querySelector("h2").textContent = title;
  node.title = name;
  const plots = [...node.querySelectorAll(".joint-plot")].map((plot) => {
    const canvas = plot.querySelector("canvas");
    const label = plot.querySelector(".plot-label span").textContent;
    canvas.setAttribute("aria-label", `${title} · ${label} with joint limits`);
    canvas.addEventListener("click", seekFromPlot);
    return { canvas, value: plot.querySelector(".value"), cursor: plot.querySelector(".cursor") };
  });
  grid.append(node);
  return { node, plots, alert: node.querySelector(".exceeded") };
}

function drawPlot(canvas, times, series, bounds) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const { left, right, top, bottom } = plotPadding;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const first = times[0];
  const last = times.at(-1);
  const x = (time) => left + (last === first ? 0.5 : (time - first) / (last - first)) * plotWidth;

  let low = Infinity;
  let high = -Infinity;
  for (const values of [bounds, ...series.map(({ values }) => values)]) {
    for (const value of values) {
      if (Number.isFinite(value)) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }
  }
  if (!Number.isFinite(low)) return;
  const padding = Math.max((high - low) * 0.10, 0.05);
  low -= padding;
  high += padding;
  const y = (value) => top + (high - value) / (high - low) * plotHeight;

  ctx.font = "10px system-ui";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#536277";
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (const fraction of [0, 0.5, 1]) {
    const height = top + fraction * plotHeight;
    ctx.beginPath();
    ctx.moveTo(left, height);
    ctx.lineTo(left + plotWidth, height);
    ctx.stroke();
    ctx.fillText(format(high - fraction * (high - low)), left - 4, height);
  }
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`${first.toFixed(1)} s`, left, height - 1);
  if (first !== last) {
    ctx.textAlign = "right";
    ctx.fillText(`${last.toFixed(1)} s`, left + plotWidth, height - 1);
  }

  ctx.strokeStyle = limitColor;
  ctx.setLineDash([4, 3]);
  for (const bound of bounds) {
    if (!Number.isFinite(bound)) continue;
    ctx.beginPath();
    ctx.moveTo(left, y(bound));
    ctx.lineTo(left + plotWidth, y(bound));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  for (const { values, color } of series) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    let previous = false;
    for (let index = 0; index < values.length; index++) {
      const value = values[index];
      if (Number.isFinite(value)) {
        const px = x(times[index]);
        const py = y(value);
        if (previous) ctx.lineTo(px, py);
        else ctx.moveTo(px, py);
        if (!previous && !Number.isFinite(values[index + 1])) ctx.fillRect(px - 1, py - 1, 2, 2);
      }
      previous = Number.isFinite(value);
    }
    ctx.stroke();
  }
}

function redraw() {
  if (!currentWindow) return;
  const { time, limits, q, dq, target } = currentWindow;
  for (const [index, card] of cards.entries()) {
    const [lo, hi, speed] = limits[index];
    drawPlot(card.plots[0].canvas, time, [
      { values: target[index], color: targetColor },
      { values: q[index], color: measuredColor },
    ], [lo, hi]);
    drawPlot(card.plots[1].canvas, time, [{ values: dq[index], color: measuredColor }],
      speed === null ? [] : [-speed, speed]);
  }
}

function showFrame() {
  frameInput.max = state.total - 1;
  frameInput.value = state.index;
  frameInput.disabled = state.total <= 1;
  playhead.textContent = `${state.time.toFixed(3)} s · #${state.index}`;
  if (!currentWindow || currentWindow.start !== state.window) return;
  const { time, start, limits, q, dq } = currentWindow;
  const t0 = time[0];
  const description = `${t0.toFixed(2)}–${time.at(-1).toFixed(2)} s shown`;
  if (timeRange.textContent !== description) timeRange.textContent = description;
  const duration = time.at(-1) - t0;
  const relative = duration > 0 ? Math.min(1, Math.max(0, (state.time - t0) / duration)) : 0.5;
  const left = `calc(${plotPadding.left}px + ${relative * 100}% - ${relative * (plotPadding.left + plotPadding.right)}px)`;
  const offset = state.index - start;
  for (const [joint, card] of cards.entries()) {
    const [lo, hi, speed] = limits[joint];
    const position = q[joint][offset];
    const velocity = dq[joint][offset];
    card.plots[0].value.textContent = `${format(position)} · [${format(lo)}, ${format(hi)}]`;
    card.plots[1].value.textContent = `${format(velocity)} · ±${format(speed)}`;
    for (const plot of card.plots) plot.cursor.style.left = left;
    const positionHit = Number.isFinite(position) &&
      ((Number.isFinite(lo) && position < lo) || (Number.isFinite(hi) && position > hi));
    const velocityHit = Number.isFinite(velocity) && Number.isFinite(speed) && Math.abs(velocity) > speed;
    card.node.classList.toggle("alert", positionHit || velocityHit);
    card.alert.hidden = !positionHit && !velocityHit;
    card.alert.textContent = positionHit && velocityHit ? "q + dq over" : positionHit ? "q over" : "dq over";
  }
}

function sendSeek(index) {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(index));
}

function seekFromPlot(event) {
  if (!currentWindow) return;
  const { time, start } = currentWindow;
  const rect = event.currentTarget.getBoundingClientRect();
  const width = rect.width - plotPadding.left - plotPadding.right;
  const fraction = Math.min(1, Math.max(0, (event.clientX - rect.left - plotPadding.left) / width));
  const target = time[0] + fraction * (time.at(-1) - time[0]);
  let index = time.findIndex((value) => value >= target);
  if (index === -1) index = time.length - 1;
  if (index > 0 && target - time[index - 1] < time[index] - target) index--;
  sendSeek(start + index);
}

async function loadWindow(frame) {
  requestedWindow = frame.window;
  try {
    const response = await fetch(`/joints.json?frame=${frame.index}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (state.window !== data.start) return;
    currentWindow = data;
    if (!cards.length) {
      cards = currentWindow.joints.map(renderCard);
      document.querySelector("#joint-count").textContent = `${cards.length} joints`;
      document.querySelector("#limit-source").textContent = currentWindow.limitSource;
    }
    redraw();
    showFrame();
  } catch (error) {
    timeRange.textContent = "Unable to load joint trajectories";
  } finally {
    if (requestedWindow === frame.window) requestedWindow = undefined;
  }
}

function listen() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${protocol}://${location.host}/playhead`);
  socket.addEventListener("message", (event) => {
    state = JSON.parse(event.data);
    showFrame();
    if ((!currentWindow || currentWindow.start !== state.window) && requestedWindow !== state.window) loadWindow(state);
  });
  socket.addEventListener("close", () => {
    timeRange.textContent = "Reconnecting to replay…";
    frameInput.disabled = true;
    setTimeout(listen, 700);
  });
}

frameInput.addEventListener("input", () => sendSeek(Number(frameInput.value)));
expand.addEventListener("click", () => {
  const expanded = document.querySelector("#replay").classList.toggle("expanded");
  expand.setAttribute("aria-pressed", expanded);
  expand.textContent = expanded ? "Restore layout" : "Expand charts";
});
new ResizeObserver(redraw).observe(grid);
listen();

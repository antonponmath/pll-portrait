// Draws the phase portrait as SVG

import { NO_EXIT, ONE_SEPARATRIX, TWO_SEPARATRICES } from "./portrait.js";

// ---------- Layout ----------

const PLOT = { left: 55, right: 630, top: 10, bottom: 505 }; // in SVG units
const X_LIM = 4;
export const MIN_Y_LIM = 2.4; // as in Fig. 4a-b, grows if the curves need more room

// Arrows are placed where a separatrix passes β = ±SEPARATRIX_ARROW...
const SEPARATRIX_ARROW = 2.6;
// ...or, on the trajectory, at this distance from the starting point, in SVG units
const TRAJECTORY_ARROW = 80;

// Separatrices that never leave the strip spiral around the origin. They are drawn up to this
// number of turns and vanish during the second half.
const MAX_TURNS = 2;
const FADING_STEPS = 40;

const LOCKIN_LABEL_DISTANCE = 32; // from the top of the lock-in domain, in SVG units

// Label with the outcome of the trajectory, in SVG units
const OUTCOME_DISTANCE = 18; // from the starting point
const OUTCOME_WIDTH = 80;
const OUTCOME_HEIGHT = 26;
const OUTCOME_CLEARANCE = 60; // the label avoids the trajectory within this distance

// ---------- SVG building blocks ----------

// Functions that turn points (β, ζ) into SVG markup for the given range of ζ
function createPen(yLim) {
  const { left, right, top, bottom } = PLOT;
  const toX = (b) => left + (b + X_LIM) / (2 * X_LIM) * (right - left);
  const toY = (z) => bottom - (z + yLim) / (2 * yLim) * (bottom - top);
  const period = toX(2 * Math.PI) - toX(0);

  const path = (points) => "M" + points.map(([b, z]) => `${toX(b).toFixed(2)},${toY(z).toFixed(2)}`).join("L");
  const text = (x, y, content, cls = "") => `<text class="${cls}" x="${x}" y="${y}">${content}</text>`;

  return {
    yLim,
    toX,
    toY,
    fromXY: (x, y) => [
      (x - left) / (right - left) * 2 * X_LIM - X_LIM,
      (bottom - y) / (bottom - top) * 2 * yLim - yLim,
    ],
    text,
    line: (points, cls, attributes = "") => `<path class="${cls}" ${attributes} d="${path(points)}"/>`,
    area: (points, cls) => `<path class="${cls}" d="${path(points)}Z"/>`,
    dot: ([b, z], cls, radius) => `<circle class="${cls}" cx="${toX(b)}" cy="${toY(z)}" r="${radius}"/>`,
    label: ([b, z], content, cls) => text(toX(b), toY(z), content, cls),
    // Repeats the content on the neighboring periods of β
    tile: (content) => [-period, 0, period].map((dx) => `<g transform="translate(${dx} 0)">${content}</g>`).join(""),
    // Arrowhead at the given point, in the direction from one point to another
    arrow: ([b, z], from, to, cls) => {
      const angle = Math.atan2(toY(to[1]) - toY(from[1]), toX(to[0]) - toX(from[0])) * 180 / Math.PI;
      return `<path class="${cls} arrow" d="M8,0L-7,5L-3,0L-7,-5Z" transform="translate(${toX(b)} ${toY(z)}) rotate(${angle})"/>`;
    },
  };
}

const range = (values) => [Math.min(...values), Math.max(...values)];

// Cuts a curve where it slips over β = ±π, ±3π, ... and shifts the pieces to |β| < π.
// Neighboring pieces share the step that crosses the line, so that no gap is visible.
export function splitIntoPeriods(points) {
  const periodOf = ([b]) => Math.round(b / (2 * Math.PI));
  const pieces = [];
  let first = 0;
  for (let i = 1; i <= points.length; i++) {
    const period = periodOf(points[i - 1]);
    if (i < points.length && periodOf(points[i]) === period) continue;
    pieces.push(points.slice(Math.max(first - 1, 0), i + 1).map(([b, z]) => [b - period * 2 * Math.PI, z]));
    first = i;
  }
  return pieces;
}

// ---------- Layers of the portrait ----------

function drawRegions(pen, { slipRegions, domain }) {
  return slipRegions.map((region) => pen.area(region, "slip-fill")).join("")
    + (domain ? pen.area(domain, "lockin-fill") : "");
}

function drawSeparatrices(pen, portrait) {
  // Without unbalance, the separatrices of both kinds coincide
  const balanced = portrait.zPlus === portrait.zMinus;
  return (balanced ? "" : drawSlipSeparatrices(pen, portrait)) + drawLockinSeparatrices(pen, portrait);
}

// Arrow where the separatrix passes the given value of β while going in the given direction:
// +1 to the right, -1 to the left. The separatrix is traced in reverse time, so the arrow points back.
function separatrixArrow(pen, { points }, value, direction, cls) {
  const i = points.findIndex(([b], j) =>
    j > 0 && direction * (points[j - 1][0] - value) < 0 && direction * (b - value) >= 0);
  if (i < 0) return "";
  const [previous, next] = [points[i - 1], points[i]];
  const share = (value - previous[0]) / (next[0] - previous[0]);
  return pen.arrow([value, previous[1] + share * (next[1] - previous[1])], next, previous, cls);
}

function drawSlipSeparatrices(pen, { slipUpper, slipLower }) {
  const cls = "slip-line";
  return pen.line(slipUpper.points, cls)
    + pen.line(slipLower.points, cls)
    + separatrixArrow(pen, slipUpper, SEPARATRIX_ARROW, -1, cls)
    + separatrixArrow(pen, slipUpper, -SEPARATRIX_ARROW, -1, cls)
    + separatrixArrow(pen, slipLower, -SEPARATRIX_ARROW, +1, cls)
    + separatrixArrow(pen, slipLower, SEPARATRIX_ARROW, +1, cls);
}

function drawLockinSeparatrix(pen, { points, exit }, cls) {
  if (exit !== NO_EXIT) return pen.line(points, cls);
  let length = 0; // in SVG units, continues the dots from piece to piece
  return fadeSpiral(points).map(({ piece, opacity }) => {
    const svg = pen.line(piece, cls, `stroke-opacity="${opacity.toFixed(3)}" stroke-dashoffset="${length.toFixed(2)}"`);
    for (let i = 1; i < piece.length; i++) {
      length += Math.hypot(pen.toX(piece[i][0]) - pen.toX(piece[i - 1][0]), pen.toY(piece[i][1]) - pen.toY(piece[i - 1][1]));
    }
    return svg;
  }).join("");
}

// Cuts a spiral around the origin into pieces of decreasing opacity
export function fadeSpiral(points) {
  const turns = [0]; // at each point
  for (let i = 1; i < points.length; i++) {
    const [[b1, z1], [b2, z2]] = [points[i - 1], points[i]];
    turns.push(turns[i - 1] + Math.atan2(b1 * z2 - z1 * b2, b1 * b2 + z1 * z2) / (2 * Math.PI));
  }
  const end = Math.min(Math.max(...turns.map(Math.abs)), MAX_TURNS);
  const stepAt = (i) => Math.max(0, Math.ceil((Math.abs(turns[i]) / end * 2 - 1) * FADING_STEPS));
  const pieces = [];
  let step = 0;
  let first = 0;
  for (let i = 1; i <= points.length; i++) {
    if (i < points.length && stepAt(i) <= step) continue;
    if (i - first > 1) pieces.push({ piece: points.slice(first, i), opacity: 1 - step / FADING_STEPS });
    if (i === points.length || stepAt(i) >= FADING_STEPS) break; // invisible from here on
    step = stepAt(i);
    first = i - 1; // the pieces touch
  }
  return pieces;
}

function drawLockinSeparatrices(pen, { lockinUpper, lockinLower, lockinCase }) {
  const cls = "lockin-line";
  const upperIsBound = lockinCase === TWO_SEPARATRICES;
  let svg = drawLockinSeparatrix(pen, lockinUpper, upperIsBound ? cls : `${cls} dotted`)
    + drawLockinSeparatrix(pen, lockinLower, cls);
  if (upperIsBound) {
    svg += separatrixArrow(pen, lockinUpper, SEPARATRIX_ARROW, -1, cls)
      + separatrixArrow(pen, lockinUpper, -SEPARATRIX_ARROW, -1, cls);
  }
  svg += separatrixArrow(pen, lockinLower, -SEPARATRIX_ARROW, +1, cls);
  if (lockinCase === TWO_SEPARATRICES) {
    svg += separatrixArrow(pen, lockinLower, SEPARATRIX_ARROW, +1, cls);
  } else if (lockinCase === ONE_SEPARATRIX) { // the curve turns back
    svg += separatrixArrow(pen, lockinLower, -SEPARATRIX_ARROW, -1, cls);
  }
  return svg;
}

function drawTrajectory(pen, trajectory) {
  return splitIntoPeriods(trajectory).map((piece) => pen.line(piece, "trajectory")).join("")
    + trajectoryArrow(pen, trajectory)
    + pen.dot(trajectory[0], "start-copy", 3.5); // visible on the neighboring periods
}

function trajectoryArrow(pen, trajectory) {
  const tail = pointAtDistance(pen, trajectory, TRAJECTORY_ARROW - 7);
  const middle = pointAtDistance(pen, trajectory, TRAJECTORY_ARROW);
  const tip = pointAtDistance(pen, trajectory, TRAJECTORY_ARROW + 8);
  if (!tip) return ""; // starts and stays near the origin
  const shift = 2 * Math.PI * Math.round(middle[0] / (2 * Math.PI)); // to |β| < π
  return pen.arrow([middle[0] - shift, middle[1]], tail, tip, "trajectory");
}

// First point of the trajectory at the given distance from its start, in SVG units.
// It is interpolated, so that it moves smoothly with the start.
function pointAtDistance(pen, trajectory, distance) {
  const [b0, z0] = trajectory[0];
  const distanceTo = ([b, z]) => Math.hypot(pen.toX(b) - pen.toX(b0), pen.toY(z) - pen.toY(z0));
  const i = trajectory.findIndex((point) => distanceTo(point) >= distance);
  if (i < 0) return null;
  const [previous, next] = [trajectory[i - 1], trajectory[i]];
  const share = (distance - distanceTo(previous)) / (distanceTo(next) - distanceTo(previous));
  return previous.map((value, k) => value + share * (next[k] - value));
}

function drawOscillation(pen, oscillation) {
  return splitIntoPeriods(oscillation).map((piece) => pen.line(piece, "oscillation")).join("");
}

function drawSaddles(pen, { zPlus, zMinus }) {
  return [-Math.PI, Math.PI].map((b) => pen.dot([b, zPlus], "saddle", 5) + pen.dot([b, zMinus], "saddle", 5)).join("");
}

function drawLabels(pen, { slipUpper, domain }) {
  const top = (points) => range(points.map(([, z]) => z))[1];
  let svg = pen.label([0, (top(slipUpper.points) + pen.yLim) / 2], "guaranteed slipping", "slip-text");
  if (domain) svg += pen.text(pen.toX(0), pen.toY(top(domain)) + LOCKIN_LABEL_DISTANCE, "guaranteed lock-in", "lockin-text");
  return svg;
}

function drawGrid({ toX, toY, yLim }) {
  const { left, right, top, bottom } = PLOT;
  const vertical = (b, cls) => `<line class="${cls}" x1="${toX(b)}" x2="${toX(b)}" y1="${top}" y2="${bottom}"/>`;
  const horizontal = (z, cls) => `<line class="${cls}" x1="${left}" x2="${right}" y1="${toY(z)}" y2="${toY(z)}"/>`;
  let svg = "";
  for (let i = -6; i <= 6; i++) svg += vertical(i * Math.PI / 5, i % 5 ? "grid-minor" : "grid-major");
  for (let i = -Math.floor(2 * yLim); i <= 2 * yLim; i++) svg += horizontal(i / 2, i % 4 ? "grid-minor" : "grid-major");
  return svg;
}

function drawAxisLabels({ toX, toY, text }) {
  const { left, right, top, bottom } = PLOT;
  return [[-Math.PI, "−π"], [0, "0"], [Math.PI, "π"]].map(([b, label]) => text(toX(b), bottom + 18, label)).join("")
    + [[-2, "−2"], [0, "0"], [2, "2"]].map(([z, label]) => text(left - 18, toY(z), label)).join("")
    + text((left + right) / 2, bottom + 40, "β", "symbol")
    + text(12, (top + bottom) / 2, "ζ", "symbol");
}

// Returns the pen, to convert between the plot and SVG coordinates
export function render(portrait, oscillation, trajectory) {
  const slipPoints = [...portrait.slipUpper.points, ...portrait.slipLower.points];
  const peak = Math.max(...slipPoints.map(([, z]) => Math.abs(z)));
  const pen = createPen(Math.max(MIN_Y_LIM, 1.02 * peak));

  const { left, right, top, bottom } = PLOT;
  const box = `x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"`;
  document.getElementById("portrait").innerHTML = `
    <clipPath id="clip"><rect ${box}/></clipPath>
    <g clip-path="url(#clip)">
      <rect class="background" ${box}/>
      ${pen.tile(drawRegions(pen, portrait))}
      ${drawGrid(pen)}
      ${pen.tile(drawSeparatrices(pen, portrait))}
      ${drawLabels(pen, portrait)}
      ${pen.tile(drawTrajectory(pen, trajectory))}
      ${pen.tile(drawOscillation(pen, oscillation))}
      ${drawSaddles(pen, portrait)}
    </g>
    <rect class="frame" ${box}/>
    ${drawAxisLabels(pen)}`;
  return pen;
}

// Label next to the starting point, on the side opposite to the trajectory.
// The coordinates are relative to the starting point.
export function drawOutcome(pen, trajectory, slipped) {
  const [b0] = trajectory[0];
  const [b] = pointAtDistance(pen, trajectory, OUTCOME_CLEARANCE) ?? trajectory.at(-1);
  const side = b > b0 ? -1 : 1;
  const center = side * (OUTCOME_DISTANCE + OUTCOME_WIDTH / 2);
  return `<line x2="${side * OUTCOME_DISTANCE}"/>`
    + `<rect x="${center - OUTCOME_WIDTH / 2}" y="${-OUTCOME_HEIGHT / 2}" width="${OUTCOME_WIDTH}" height="${OUTCOME_HEIGHT}" rx="4"/>`
    + pen.text(center, 1, slipped ? "slipped" : "locked in", slipped ? "slipped" : "locked-in");
}

// Draws the phase portrait as SVG

import { NO_ESTIMATE, ONE_SEPARATRIX, TWO_SEPARATRICES } from "./portrait.js";

// ---------- Layout ----------

const PLOT = { left: 55, right: 630, top: 10, bottom: 505 }; // in SVG units
const X_LIM = 4;
const HEADROOM = 1.15; // for the label above the curves

const SHOW_OSCILLATION = false; // draws the steady oscillation as a thick line

const ARROWHEAD = "M8,0L-7,5L-3,0L-7,-5Z"; // points to the right, turns around (0, 0)

// Arrows are placed where a separatrix passes β = ±SEPARATRIX_ARROW...
const SEPARATRIX_ARROW = 2.6;
// ...or, on the trajectory, at this length from the initial point, in SVG units
const TRAJECTORY_ARROW = 40;

// A separatrix that never leaves the strip spirals. It is drawn until it comes close to a separatrix
// (itself or the other one) and passes β = 0 there, which is this passage counted from its start.
const LAST_PASSAGE_UPPER = 2;
const LAST_PASSAGE_LOWER = 3;

const SADDLE_RADIUS = 5; // in SVG units
const START_COPY_RADIUS = 3.5; // of the initial point on the neighboring periods

const GRID_STEP_BETA = Math.PI / 5;
const GRID_STEP_ZETA = 0.1;
const LINES_PER_MAJOR = 5; // every fifth grid line is darker
const ALL_LABELS_LIMIT = 1; // all lines of ζ have labels if the plot ends below this ζ, otherwise the darker ones

// Distances of the axis labels from the plot, in SVG units
const TICK_LABEL_BELOW = 18;
const TICK_LABEL_LEFT = 20;
const AXIS_NAME_BELOW = 40;
const AXIS_NAME_LEFT = 51;

const LOCKIN_LABEL_DISTANCE = 32; // from the top of the lock-in domain, in SVG units
const MIN_LABEL_SPACE = 24; // height of a region that has room for a label, in SVG units

// Label with the outcome of the trajectory, in SVG units
const OUTCOME_DISTANCE = 15; // from the initial point, both horizontally and vertically
const OUTCOME_CHARACTER = 8; // approximate width
const OUTCOME_PADDING = 14;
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
    line: (points, cls) => `<path class="${cls}" d="${path(points)}"/>`,
    area: (points, cls) => `<path class="${cls}" d="${path(points)}Z"/>`,
    dot: ([b, z], cls, radius) => `<circle class="${cls}" cx="${toX(b)}" cy="${toY(z)}" r="${radius}"/>`,
    // Repeats the content on the neighboring periods of β. The copies refer to it by its unique id.
    tile: (id, content) =>
      `<g id="${id}">${content}</g><use href="#${id}" x="${-period}"/><use href="#${id}" x="${period}"/>`,
    // Arrowhead at the given point, in the direction from one point to another
    arrow: ([b, z], from, to, cls) => {
      const angle = Math.atan2(toY(to[1]) - toY(from[1]), toX(to[0]) - toX(from[0])) * 180 / Math.PI;
      return `<path class="${cls} arrow" d="${ARROWHEAD}" transform="translate(${toX(b)} ${toY(z)}) rotate(${angle})"/>`;
    },
  };
}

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

// Ends the curve where it passes β = 0 for the given time, if it does
export function cutAtPassage(points, passage) {
  let passages = 0;
  const i = points.findIndex(([b], j) => j > 0 && b * points[j - 1][0] < 0 && ++passages === passage);
  if (i < 0) return points;
  const [[b1, z1], [b2, z2]] = [points[i - 1], points[i]];
  return [...points.slice(0, i), [0, z1 - b1 * (z2 - z1) / (b2 - b1)]];
}

function drawLockinSeparatrices(pen, { lockinUpper, lockinLower, lockinCase }) {
  const cls = "lockin-line";
  const arrow = (curve, value, direction) => separatrixArrow(pen, curve, value, direction, cls);
  const line = (points, isBound) => pen.line(points, isBound ? cls : `${cls} dotted`);
  const svg = line(cutAtPassage(lockinUpper.points, LAST_PASSAGE_UPPER), lockinCase === TWO_SEPARATRICES)
    + line(cutAtPassage(lockinLower.points, LAST_PASSAGE_LOWER), lockinCase !== NO_ESTIMATE);
  if (lockinCase === NO_ESTIMATE) return svg;
  const lowerArrow = arrow(lockinLower, -SEPARATRIX_ARROW, +1);
  if (lockinCase === ONE_SEPARATRIX) return svg + lowerArrow + arrow(lockinLower, -SEPARATRIX_ARROW, -1); // it turns back
  return svg
    + lowerArrow
    + arrow(lockinLower, SEPARATRIX_ARROW, +1)
    + arrow(lockinUpper, SEPARATRIX_ARROW, -1)
    + arrow(lockinUpper, -SEPARATRIX_ARROW, -1);
}

function drawTrajectory(pen, trajectory) {
  return splitIntoPeriods(trajectory).map((piece) => pen.line(piece, "trajectory")).join("")
    + trajectoryArrow(pen, trajectory)
    + pen.dot(trajectory[0], "start-copy", START_COPY_RADIUS); // visible on the neighboring periods
}

function trajectoryArrow(pen, trajectory) {
  if (!pointAtDistance(pen, trajectory, TRAJECTORY_ARROW)) return ""; // starts and stays near the origin
  // Along the curve, so that the arrow follows it in sharp turns
  const [tail, middle, tip] = [-3, 0, 3].map((offset) => pointAtLength(pen, trajectory, TRAJECTORY_ARROW + offset));
  if (!tip) return "";
  const shift = 2 * Math.PI * Math.round(middle[0] / (2 * Math.PI)); // to |β| < π
  return pen.arrow([middle[0] - shift, middle[1]], tail, tip, "trajectory");
}

const interpolate = (from, to, share) => from.map((value, k) => value + share * (to[k] - value));

// Point of the trajectory at the given length along the curve from its start, in SVG units
function pointAtLength(pen, trajectory, length) {
  let rest = length;
  for (let i = 1; i < trajectory.length; i++) {
    const [previous, next] = [trajectory[i - 1], trajectory[i]];
    const step = Math.hypot(pen.toX(next[0]) - pen.toX(previous[0]), pen.toY(next[1]) - pen.toY(previous[1]));
    if (step >= rest) return interpolate(previous, next, rest / step);
    rest -= step;
  }
  return null;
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
  return interpolate(previous, next, share);
}

function drawSaddles(pen, { zPlus, zMinus }) {
  const saddles = [-Math.PI, Math.PI].flatMap((b) => [[b, zPlus], [b, zMinus]]);
  return saddles.map((saddle) => pen.dot(saddle, "saddle", SADDLE_RADIUS)).join("");
}

function drawLabels(pen, { slipUpper, domain }) {
  const topOf = (points) => Math.max(PLOT.top, pen.toY(Math.max(...points.map(([, z]) => z)))); // visible part
  let svg = "";
  const slipBottom = topOf(slipUpper.points);
  if (slipBottom - PLOT.top > MIN_LABEL_SPACE) {
    svg += pen.text(pen.toX(0), (PLOT.top + slipBottom) / 2, "guaranteed slippage", "slip-text");
  }
  if (domain) {
    const top = topOf(domain);
    const y = Math.min(top + LOCKIN_LABEL_DISTANCE, (top + pen.toY(0)) / 2); // above the oscillation
    if (pen.toY(0) - top > MIN_LABEL_SPACE) svg += pen.text(pen.toX(0), y, "guaranteed lock-in", "lockin-text");
  }
  return svg;
}

// Integers i such that i * step is within the limits
function multiples(limit, step) {
  const last = Math.floor(limit / step + 1e-9);
  return Array.from({ length: 2 * last + 1 }, (_, i) => i - last);
}

// The lines stay at the same ζ when the scale changes
function drawGrid({ toX, toY, yLim }) {
  const { left, right, top, bottom } = PLOT;
  const vertical = (b, cls) => `<line class="${cls}" x1="${toX(b)}" x2="${toX(b)}" y1="${top}" y2="${bottom}"/>`;
  const horizontal = (z, cls) => `<line class="${cls}" x1="${left}" x2="${right}" y1="${toY(z)}" y2="${toY(z)}"/>`;
  const cls = (i) => (i % LINES_PER_MAJOR ? "grid-minor" : "grid-major");
  return multiples(X_LIM, GRID_STEP_BETA).map((i) => vertical(i * GRID_STEP_BETA, cls(i))).join("")
    + multiples(yLim, GRID_STEP_ZETA).map((i) => horizontal(i * GRID_STEP_ZETA, cls(i))).join("");
}

function drawAxisLabels({ toX, toY, text, yLim }) {
  // Mathematical italic letters, as in the equations
  const [beta, zeta, pi] = ["\u{1D6FD}", "\u{1D701}", '<tspan class="symbol">\u{1D70B}</tspan>'];
  const { left, right, top, bottom } = PLOT;
  const step = yLim < ALL_LABELS_LIMIT ? GRID_STEP_ZETA : LINES_PER_MAJOR * GRID_STEP_ZETA;
  const number = (value) => `${value < 0 ? "−" : ""}${Number(Math.abs(value).toFixed(1))}`;
  return [[-Math.PI, `−${pi}`], [0, "0"], [Math.PI, pi]].map(([b, label]) => text(toX(b), bottom + TICK_LABEL_BELOW, label)).join("")
    + multiples(yLim, step).map((i) => text(left - TICK_LABEL_LEFT, toY(i * step), number(i * step))).join("")
    + text((left + right) / 2, bottom + AXIS_NAME_BELOW, beta, "symbol")
    + text(left - AXIS_NAME_LEFT, (top + bottom) / 2, zeta, "symbol");
}

// Range of ζ that shows the curves
export function verticalLimit({ slipUpper, slipLower }) {
  const peak = Math.max(...[...slipUpper.points, ...slipLower.points].map(([, z]) => Math.abs(z)));
  return HEADROOM * peak;
}

// Returns the pen, to convert between the plot and SVG coordinates
export function render(portrait, oscillation, trajectory, yLim = verticalLimit(portrait)) {
  const pen = createPen(yLim);

  const { left, right, top, bottom } = PLOT;
  const box = `x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"`;
  document.getElementById("portrait").innerHTML = `
    <clipPath id="clip"><rect ${box}/></clipPath>
    <g clip-path="url(#clip)">
      <rect class="background" ${box}/>
      ${pen.tile("regions", drawRegions(pen, portrait))}
      ${drawGrid(pen)}
      ${pen.tile("separatrices", drawSeparatrices(pen, portrait))}
      ${drawLabels(pen, portrait)}
      ${pen.tile("trajectory", drawTrajectory(pen, trajectory))}
      ${SHOW_OSCILLATION ? pen.tile("oscillation", pen.line(oscillation, "oscillation")) : ""}
      ${drawSaddles(pen, portrait)}
    </g>
    <rect class="frame" ${box}/>
    ${drawAxisLabels(pen)}`;
  return pen;
}

function describeOutcome(slips) {
  if (slips === 0) return "locked in";
  if (slips === 1) return "slipped";
  if (slips === 2) return "slipped twice";
  if (slips === 3) return "slipped 3 times";
  return "slips a lot";
}

// Label next to the initial point, diagonally opposite to where the trajectory goes.
// The coordinates are relative to the initial point.
export function drawOutcome(pen, trajectory, slips) {
  const [b0, z0] = trajectory[0];
  const [b, z] = pointAtDistance(pen, trajectory, OUTCOME_CLEARANCE) ?? trajectory.at(-1);
  const sideX = b > b0 ? -1 : 1;
  let sideY = z > z0 ? 1 : -1; // +1 is below
  const farEdge = pen.toY(z0) + sideY * (OUTCOME_DISTANCE + OUTCOME_HEIGHT);
  if (farEdge < PLOT.top || farEdge > PLOT.bottom) sideY = -sideY; // stays in the plot
  const outcome = describeOutcome(slips);
  const width = outcome.length * OUTCOME_CHARACTER + OUTCOME_PADDING;
  const x = sideX * (OUTCOME_DISTANCE + width / 2);
  const y = sideY * (OUTCOME_DISTANCE + OUTCOME_HEIGHT / 2);
  const stemEnd = OUTCOME_DISTANCE + 1; // at the rounded corner
  return `<line x2="${sideX * stemEnd}" y2="${sideY * stemEnd}"/>`
    + `<rect x="${x - width / 2}" y="${y - OUTCOME_HEIGHT / 2}" width="${width}" height="${OUTCOME_HEIGHT}" rx="4"/>`
    + pen.text(x, y + 1, outcome, slips ? "slipped" : "locked-in");
}

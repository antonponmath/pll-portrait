// Draws the phase portrait as SVG

import { NO_ESTIMATE, ONE_SEPARATRIX, TWO_SEPARATRICES } from "./portrait.js";

// ---------- Layout ----------

const PLOT = { left: 55, right: 630, top: 10, bottom: 505 }; // in SVG units
const X_LIM = 4;
const MIN_Y_LIM = 2.4; // as in Fig. 4a-b, grows if the curves need more room
const LINE_HEIGHT = 14; // in SVG units
const FAR = 100; // ζ far outside of the plot, to close the slipping regions

// Arrows are placed where a curve passes these values of β...
const SEPARATRIX_ARROW_NEAR_SADDLE = 2.5;
const SEPARATRIX_ARROW_FAR_END = 2.7;
const SLIP_ARROW_NEAR_SADDLE = 2.7;
const SLIP_ARROW_FAR_END = 2.5;
const SAMPLE_ARROW = 1.5;
// ...or, on the limit cycle, these values of ζ
const CYCLE_ARROW_UP = 0.1;
const CYCLE_ARROW_DOWN = 0;

// Smallest width of the limit cycle, in SVG units, that has room for arrows and for the label
const MIN_WIDTH_FOR_ARROWS = 50;
const MIN_WIDTH_FOR_LABEL = 70;
const NO_ESTIMATE_LABEL = [0, -1.4]; // [β, ζ]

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
    text,
    line: (points, cls) => `<path class="${cls}" d="${path(points)}"/>`,
    area: (points, cls) => `<path class="${cls}" d="${path(points)}Z"/>`,
    dot: ([b, z], cls) => `<circle class="${cls}" cx="${toX(b)}" cy="${toY(z)}" r="5"/>`,
// Lines of text centered at the point
    label: ([b, z], lines, cls) => lines.map((content, i) =>
      text(toX(b), toY(z) + (i - (lines.length - 1) / 2) * LINE_HEIGHT, content, cls)).join(""),
    // Repeats the content on the neighboring periods of β
    tile: (content) => [-period, 0, period].map((dx) => `<g transform="translate(${dx} 0)">${content}</g>`).join(""),
    // Arrowhead at the first point where condition(point, previousPoint) holds. Set reversed for
    // curves traced in reverse time, so that the arrow points forward in time.
    arrow: (points, cls, condition, { reversed = false } = {}) => {
      const i = points.findIndex((point, j) => j > 0 && condition(point, points[j - 1]));
      if (i < 0) return "";
      const [from, to] = reversed ? [points[i], points[i - 1]] : [points[i - 1], points[i]];
      const angle = Math.atan2(toY(to[1]) - toY(from[1]), toX(to[0]) - toX(from[0])) * 180 / Math.PI;
      return `<path class="${cls} arrow" d="M8,0L-7,5L-3,0L-7,-5Z" transform="translate(${toX(to[0])} ${toY(to[1])}) rotate(${angle})"/>`;
    },
  };
}

const range = (values) => [Math.min(...values), Math.max(...values)];

// Condition for pen.arrow: the curve passes the given value of β
const passes = (value) => ([b], [previous]) => (b - value) * (previous - value) <= 0;

// ---------- Layers of the portrait ----------

function drawRegions(pen, { slipUpper, slipLower, domain }) {
  return pen.area([...slipUpper.points, [-Math.PI, FAR], [Math.PI, FAR]], "slip-fill")
    + pen.area([...slipLower.points, [Math.PI, -FAR], [-Math.PI, -FAR]], "slip-fill")
    + (domain ? pen.area(domain, "lockin-fill") : "");
}

function drawSeparatrices(pen, { slipUpper, slipLower, lockinUpper, lockinLower, lockinCase }) {
  const arrow = (separatrix, cls, condition) => pen.arrow(separatrix.points, cls, condition, { reversed: true });
  const upperIsBound = lockinCase === TWO_SEPARATRICES;

  let svg = pen.line(slipUpper.points, "slip-line")
    + pen.line(slipLower.points, "slip-line")
    + pen.line(lockinUpper.points, upperIsBound ? "lockin-line" : "lockin-line dotted")
    + pen.line(lockinLower.points, "lockin-line")
    + arrow(slipUpper, "slip-line", passes(SLIP_ARROW_NEAR_SADDLE))
    + arrow(slipUpper, "slip-line", passes(-SLIP_ARROW_FAR_END))
    + arrow(slipLower, "slip-line", passes(-SLIP_ARROW_NEAR_SADDLE))
    + arrow(slipLower, "slip-line", passes(SLIP_ARROW_FAR_END));
  if (upperIsBound) {
    svg += arrow(lockinUpper, "lockin-line", passes(SEPARATRIX_ARROW_NEAR_SADDLE))
      + arrow(lockinUpper, "lockin-line", passes(-SEPARATRIX_ARROW_FAR_END));
  }
  svg += arrow(lockinLower, "lockin-line", passes(-SEPARATRIX_ARROW_NEAR_SADDLE));
  if (lockinCase === TWO_SEPARATRICES) {
    svg += arrow(lockinLower, "lockin-line", ([b]) => b > SEPARATRIX_ARROW_FAR_END);
  } else if (lockinCase === ONE_SEPARATRIX) {
    // the curve starts and ends at β = -π, the arrow goes to the end
    svg += arrow(lockinLower, "lockin-line", ([b], [previous]) => b < -SEPARATRIX_ARROW_FAR_END && b < previous);
  }
  return svg;
}

function drawSamples(pen, { samples }) {
  return samples.map((points) => pen.line(points, "sample-line")
    + pen.arrow(points, "sample-line", passes(-SAMPLE_ARROW))
    + pen.arrow(points, "sample-line", passes(SAMPLE_ARROW))).join("");
}

function drawCycle(pen, { cycle }) {
  if (!cycle) return "";
  let svg = pen.area(cycle, "cycle");
  const [bMin, bMax] = range(cycle.map(([b]) => b));
  const [zMin, zMax] = range(cycle.map(([, z]) => z));
  const width = pen.toX(bMax) - pen.toX(bMin);
  if (width > MIN_WIDTH_FOR_ARROWS) {
    svg += pen.arrow(cycle, "cycle", ([, z], [, previous]) => z >= CYCLE_ARROW_UP && previous < CYCLE_ARROW_UP)
      + pen.arrow(cycle, "cycle", ([, z], [, previous]) => z <= CYCLE_ARROW_DOWN && previous > CYCLE_ARROW_DOWN);
  }
  if (width > MIN_WIDTH_FOR_LABEL) {
    svg += pen.label([(bMin + bMax) / 2, (zMin + zMax) / 2], ["steady", "oscillation"], "cycle-text");
  }
  return svg;
}

function drawSaddles(pen, { zPlus, zMinus }) {
  return [-Math.PI, Math.PI].map((b) => pen.dot([b, zPlus], "saddle") + pen.dot([b, zMinus], "saddle")).join("");
}

function drawLabels(pen, { slipUpper, domain, cycle, lockinCase }) {
  const top = (points) => range(points.map(([, z]) => z))[1];
  let svg = pen.label([0, (top(slipUpper.points) + pen.yLim) / 2], ["guaranteed slipping"], "slip-text");
  if (domain) {
    const bottom = cycle ? top(cycle) : 0;
    svg += pen.label([0, (bottom + top(domain)) / 2], ["guaranteed lock-in"], "lockin-text");
  }
  if (lockinCase === NO_ESTIMATE) {
    svg += pen.label(NO_ESTIMATE_LABEL, ["phase lock may be lost"], "lost-text");
  }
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

export function render(portrait) {
  const slipPoints = [...portrait.slipUpper.points, ...portrait.slipLower.points];
  const peak = Math.max(...slipPoints.map(([, z]) => Math.abs(z)));
  const pen = createPen(Math.max(MIN_Y_LIM, 1.02 * peak));

  const { left, right, top, bottom } = PLOT;
  const box = `x="${left}" y="${top}" width="${right - left}" height="${bottom - top}"`;
  document.getElementById("plot").innerHTML = `
    <clipPath id="clip"><rect ${box}/></clipPath>
    <g clip-path="url(#clip)">
      <rect class="background" ${box}/>
      ${pen.tile(drawRegions(pen, portrait))}
      ${drawGrid(pen)}
      ${pen.tile(drawSeparatrices(pen, portrait))}
      ${drawSamples(pen, portrait)}
      ${drawCycle(pen, portrait)}
      ${drawSaddles(pen, portrait)}
      ${drawLabels(pen, portrait)}
    </g>
    <rect class="frame" ${box}/>
    ${drawAxisLabels(pen)}`;
}

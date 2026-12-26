// Curves and regions of the phase portrait

import { integrate } from "./integrator.js";
import { LEFT, RIGHT, coefficients, comparisonSystem, zetaMinus, zetaPlus } from "./model.js";

const SADDLE_OFFSET = 1e-3;
const SLIDING_OFFSET = 1e-5;
const T_SEPARATRIX = 200;
const T_CYCLE = 1000;
const CYCLE_TOLERANCE = 1e-5;
const MIN_CYCLE_SIZE = 1e-3;

// Side on which a separatrix leaves the strip |β| < π in reverse time
const EXIT_LEFT = "exit left";
const EXIT_RIGHT = "exit right";
const NO_EXIT = "no exit";

// What bounds the estimate of the lock-in domain
export const TWO_SEPARATRICES = "two separatrices"; // Fig. 4a
export const ONE_SEPARATRIX = "one separatrix"; // Fig. 4b: the lower one turns back and closes the domain
export const NO_ESTIMATE = "no estimate"; // the lower separatrix never leaves the strip

// The case depends on where the lower separatrix, which starts at β = -π, leaves the strip
const LOCKIN_CASE_BY_EXIT = {
  [EXIT_RIGHT]: TWO_SEPARATRICES,
  [EXIT_LEFT]: ONE_SEPARATRIX,
  [NO_EXIT]: NO_ESTIMATE,
};

// Stable separatrix of a saddle at (±π, zeta), traced in reverse time.
// exit: EXIT_LEFT, EXIT_RIGHT or NO_EXIT
function separatrix(system, saddle, kappa) {
  const inward = -Math.sign(saddle[0]);
  const start = [saddle[0] + inward * SADDLE_OFFSET, saddle[1] - inward * SADDLE_OFFSET];
  let exit = NO_EXIT;
  const events = [
    {
      value: ([b]) => Math.abs(b) - Math.PI,
      direction: +1,
      onCrossing: ([b]) => { exit = b < 0 ? EXIT_LEFT : EXIT_RIGHT; return true; },
    },
    { // In reverse time, solutions get stuck on the segment between A- and A+. Stop slightly
      // before it: on the segment itself the step size would shrink to zero.
      value: ([b]) => Math.abs(b) - SLIDING_OFFSET,
      direction: -1,
      onCrossing: ([, z]) => z >= zetaMinus(kappa) && z <= zetaPlus(kappa),
    },
  ];
  const points = integrate(system, start, -T_SEPARATRIX, events);
  return { points, exit };
}

// Follows a trajectory of the left comparison system until it settles on a limit cycle.
function findCycle(system, initialState) {
  let previous = null;
  let cycleRange = null;
  let size = 0;
  const upwardCrossing = {
    value: ([, z]) => z,
    direction: +1,
    onCrossing: ([b], index) => {
      if (previous && Math.abs(b - previous.b) < CYCLE_TOLERANCE) {
        cycleRange = [previous.index, index + 1];
        size = Math.abs(b);
      }
      previous = { b, index };
      return cycleRange !== null;
    },
  };
  const points = integrate(system, initialState, T_CYCLE, [upwardCrossing]);
  const cycle = cycleRange && size > MIN_CYCLE_SIZE ? points.slice(...cycleRange) : null;
  return { points, cycle };
}

export function computePortrait(pll, kappa) {
  const C = coefficients(pll);
  const left = comparisonSystem(C, kappa, LEFT);
  const right = comparisonSystem(C, kappa, RIGHT);
  const zPlus = zetaPlus(kappa);
  const zMinus = zetaMinus(kappa);

  const slipUpper = separatrix(right, [Math.PI, zPlus], kappa);
  const slipLower = separatrix(right, [-Math.PI, zMinus], kappa);
  const lockinUpper = separatrix(left, [Math.PI, zMinus], kappa);
  const lockinLower = separatrix(left, [-Math.PI, zPlus], kappa);
  const lockinCase = LOCKIN_CASE_BY_EXIT[lockinLower.exit];

  const samples = [];
  let domain = null;
  let cycle = null;
  if (lockinCase !== NO_ESTIMATE) {
    const upperBound = lockinCase === ONE_SEPARATRIX ? lockinLower : lockinUpper;
    const upperEnd = upperBound.points.at(-1)[1];
    const first = findCycle(left, [-Math.PI + SADDLE_OFFSET, (upperEnd + zPlus) / 2]);
    cycle = first.cycle;
    samples.push(first.points);
    domain = lockinLower.points;
  }
  if (lockinCase === TWO_SEPARATRICES) {
    domain = domain.concat(lockinUpper.points);
    const lowerEnd = lockinLower.points.at(-1)[1];
    samples.push(findCycle(left, [Math.PI - SADDLE_OFFSET, (lowerEnd + zMinus) / 2]).points);
  }
  return { zPlus, zMinus, slipUpper, slipLower, lockinUpper, lockinLower, lockinCase, domain, cycle, samples };
}

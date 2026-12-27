// Curves and regions of the phase portrait

import { integrate } from "./integrator.js";
import { LEFT, RIGHT, coefficients, comparisonSystem, forcedSystem, zetaMinus, zetaPlus } from "./model.js";

const SADDLE_OFFSET = 1e-3;
const SLIDING_OFFSET = 1e-5;
const T_SEPARATRIX = 200;
export const T_TRAJECTORY = 100;
const FORCING_PERIOD = Math.PI;
const T_SETTLING = 40 * FORCING_PERIOD; // whole periods, so that the forcing restarts at t = 0
const FAR = 100; // ζ far outside of the plot, to close the slipping regions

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

  const slipRegions = [
    [...slipUpper.points, [-Math.PI, FAR], [Math.PI, FAR]],
    [...slipLower.points, [Math.PI, -FAR], [-Math.PI, -FAR]],
  ];
  const domain = {
    [TWO_SEPARATRICES]: [...lockinLower.points, ...lockinUpper.points],
    [ONE_SEPARATRIX]: lockinLower.points,
    [NO_ESTIMATE]: null,
  }[lockinCase];
  return { zPlus, zMinus, slipUpper, slipLower, lockinUpper, lockinLower, lockinCase, slipRegions, domain };
}

// One period of the oscillation on which the actual PLL settles after starting from (0, 0)
export function computeOscillation(pll, kappa) {
  const system = forcedSystem(coefficients(pll), kappa);
  const settled = integrate(system, [0, 0], T_SETTLING).at(-1);
  return integrate(system, settled, FORCING_PERIOD);
}

// How many times the trajectory slips over β = ±π, ±3π, ...
export function countSlips(trajectory) {
  let slips = 0;
  let center = 0; // of the current period
  for (const [b] of trajectory) {
    while (Math.abs(b - center) > Math.PI) {
      center += 2 * Math.PI * Math.sign(b - center);
      slips++;
    }
  }
  return slips;
}

// Trajectory of the actual time-varying PLL
export function computeTrajectory(pll, kappa, start) {
  return integrate(forcedSystem(coefficients(pll), kappa), start, T_TRAJECTORY);
}

"""Tests of the web page: runs the page's own functions in a headless browser and compares
them with SciPy, exact solutions and the reference paper."""

import json
import re
from cmath import exp
from collections.abc import Callable, Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from math import cos, pi, sin, sqrt
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest
from playwright.sync_api import Browser, Page, sync_playwright
from scipy.integrate import solve_ivp

ROOT = Path(__file__).parents[1]
MODULES = ["model", "integrator", "portrait", "drawing"]
TIMEOUT_MS = 30_000
MAX_RESULT_LENGTH = 5_000_000  # normal results are well below 1 MB

START = (-2.0, 0.8)  # in the lock-in domain for the tuning of Fig. 4a-b and kappa < 0.19
SIDES = ["left", "right"]
Gains = dict[str, float]
OSCILLATORY: Gains = {"kp": 0.483, "ki": 182}  # Fig. 4a-b
OVERDAMPED: Gains = {"kp": 0.483, "ki": 12.14}  # Fig. 4c-d
SLOW: Gains = {"kp": 0.5, "ki": 1}  # the most overdamped within the sliders
REALISTIC: Gains = {"kp": 0.3, "ki": 10}  # where the sliders start
KAPPAS = [0.0, 0.05, 0.1, 0.15, 0.3]
PHASES = [-2.5, -1.0, 1.0, 2.5]
ZETAS = np.linspace(-3.0, 5.0, 33).tolist()  # covers all branches of G

type RunJS = Callable[..., Any]
type State = tuple[float, float]
type RHS = Callable[[float, State], State]


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def url() -> Iterator[str]:
    """Serves the page, because browsers do not load JavaScript modules from files."""
    handler = partial(QuietHandler, directory=ROOT)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/"
        server.shutdown()


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def page(browser: Browser, url: str) -> Iterator[Page]:
    page = browser.new_page(viewport={"width": 1280, "height": 2400})  # the whole page is visible
    page.goto(url)
    yield page
    page.close()


@pytest.fixture
def run_js(page: Page) -> RunJS:
    """Calls a JavaScript function in the page, fails if it throws or takes too long.
    The function can use everything that the modules export, and PLL: the tuning of Fig. 4a-b."""

    def run(function: str, argument: Any = None) -> Any:
        # Started from a timer, because page.evaluate() would wait for a frozen page forever
        page.evaluate(
            """([source, argument, maxLength, modules, gains]) => {
                window.outcome = null;
                setTimeout(async () => {
                    try {
                        const imported = await Promise.all(modules.map((name) => import(`/js/${name}.js`)));
                        const names = Object.assign({}, ...imported);
                        names.PLL = { ...names.GRID, ...gains };
                        const run = Function(...Object.keys(names), `return (${source})`)(...Object.values(names));
                        const json = JSON.stringify(run(argument));
                        if (json.length > maxLength) throw Error(`Result too long: ${json.length}`);
                        window.outcome = { json };
                    } catch (error) {
                        window.outcome = { error: String(error) };
                    }
                });
            }""",
            [function, argument, MAX_RESULT_LENGTH, MODULES, OSCILLATORY],
        )
        page.wait_for_function("window.outcome", timeout=TIMEOUT_MS)
        outcome = page.evaluate("window.outcome")
        assert "error" not in outcome, outcome["error"]
        return json.loads(outcome["json"])

    return run


def reference_system(
    run_js: RunJS, kappa: float, side: str, gains: Gains = OSCILLATORY
) -> RHS:
    """Comparison system (16) or (17) from the paper, with G found directly from its definition:
    the minimum or maximum of (zeta + F(mu)) / mu over mu between 1 - kappa and 1 + kappa."""
    coefficients = run_js("(gains) => coefficients({ ...PLL, ...gains })", gains)
    C1, C2 = coefficients["C1"], coefficients["C2"]
    side_sign = 1 if side == "left" else -1

    def G(sign: float, zeta: float) -> float:
        # An extremum is either at an end of the range or where the derivative over mu is zero
        candidates = [1 - kappa, 1 + kappa]
        if zeta > -1:
            stationary = sqrt(3 * (1 - kappa**2) / (zeta + 1))
            if 1 - kappa < stationary < 1 + kappa:
                candidates.append(stationary)
        values = [(zeta + 1 - (1 - kappa**2) / mu**2) / mu for mu in candidates]
        return max(values) if sign > 0 else min(values)

    def rhs(_time: float, state: State) -> State:
        beta, zeta = state
        s = sin(beta)
        return (-C1 * s + G(side_sign * s, zeta), -C2 * s)

    return rhs


def compute_portrait(
    run_js: RunJS, kappa: float, gains: Gains = OSCILLATORY
) -> dict[str, Any]:
    return run_js(
        "([kappa, gains]) => computePortrait({ ...PLL, ...gains }, kappa)",
        [kappa, gains],
    )


def compute_trajectory(
    run_js: RunJS,
    kappa: float,
    start: State,
    gains: Gains = OSCILLATORY,
    start_time: float = 0.0,
) -> np.ndarray:
    return np.array(
        run_js(
            """([kappa, start, gains, startTime]) =>
                computeTrajectory({ ...PLL, ...gains }, kappa, start, undefined, startTime)""",
            [kappa, start, gains, start_time],
        )
    )


def compute_oscillation(
    run_js: RunJS, kappa: float, gains: Gains = OSCILLATORY
) -> np.ndarray:
    return np.array(
        run_js(
            "([kappa, gains]) => computeOscillation({ ...PLL, ...gains }, kappa)",
            [kappa, gains],
        )
    )


def start_center(page: Page) -> tuple[float, float]:
    """Center of the initial point in the window."""
    box = page.locator("#start > circle").last.bounding_box()
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


# ---------- Equations ----------


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("kappa", KAPPAS)
def test_equations_match_definition(run_js: RunJS, kappa: float, side: str) -> None:
    states = [(b, z) for b in PHASES for z in ZETAS]
    actual = run_js(
        """([kappa, side, states]) => {
            const sides = { left: LEFT, right: RIGHT };
            const system = comparisonSystem(coefficients(PLL), kappa, sides[side]);
            return states.map((state) => system(0, state));
        }""",
        [kappa, side, states],
    )
    reference = reference_system(run_js, kappa, side)
    expected = [reference(0.0, state) for state in states]
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def forced_reference(
    run_js: RunJS, kappa: float, gains: Gains = OSCILLATORY
) -> RHS:
    """The PLL under unbalanced voltage. In the frame rotating with the positive sequence, the
    voltage vector is 1 + kappa * exp(-2jt): mu is its length, and F follows from its rotation."""
    coefficients = run_js("(gains) => coefficients({ ...PLL, ...gains })", gains)
    C1, C2 = coefficients["C1"], coefficients["C2"]

    def rhs(time: float, state: State) -> State:
        beta, zeta = state
        negative_sequence = kappa * exp(-2j * time)
        voltage = 1 + negative_sequence
        F = (2 * negative_sequence / voltage).real
        error = abs(voltage) * sin(beta)
        return (-C1 * error + zeta + F, -C2 * error)

    return rhs


@pytest.mark.parametrize("kappa", KAPPAS)
def test_forced_equations_match_voltage_vector(run_js: RunJS, kappa: float) -> None:
    points = [
        (t, (b, z))
        for t in np.linspace(0.0, 4.0, 9).tolist()
        for b in PHASES
        for z in (-1.0, 0.0, 2.0)
    ]
    actual = run_js(
        """([kappa, points]) => {
            const system = forcedSystem(coefficients(PLL), kappa);
            return points.map(([time, state]) => system(time, state));
        }""",
        [kappa, points],
    )
    reference = forced_reference(run_js, kappa)
    expected = [reference(time, state) for time, state in points]
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_coefficients_match_paper(run_js: RunJS) -> None:
    """Equation (48): the oscillatory case of Fig. 4a-b."""
    coefficients = run_js("() => coefficients(PLL)")
    assert coefficients["C1"] == pytest.approx(0.5, abs=0.005)
    assert coefficients["C2"] == pytest.approx(0.6, abs=0.005)


# ---------- Portrait against SciPy ----------


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED, {"kp": 1.0, "ki": 20}])
@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
def test_separatrices_match_scipy(run_js: RunJS, kappa: float, gains: Gains) -> None:
    portrait = compute_portrait(run_js, kappa, gains)

    def leave_strip(_t: float, state: np.ndarray) -> float:
        return abs(state[0]) - pi

    leave_strip.terminal = True

    for name, side in [
        ("slipUpper", "right"),
        ("slipLower", "right"),
        ("lockinUpper", "left"),
        ("lockinLower", "left"),
    ]:
        points = portrait[name]["points"]
        solution = solve_ivp(
            reference_system(run_js, kappa, side, gains),
            t_span=(0.0, -400.0),
            y0=points[0],
            events=leave_strip,
            rtol=1e-9,
            atol=1e-11,
            max_step=0.5,
        )
        assert solution.status == 1, f"{name} does not leave the strip"
        np.testing.assert_allclose(
            points[-1], solution.y[:, -1], atol=1e-4, err_msg=name
        )


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED, {"kp": 1.0, "ki": 20}, SLOW])
@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.3])
def test_separatrices_start_along_saddle_direction(
    run_js: RunJS, kappa: float, gains: Gains
) -> None:
    """The velocity at the start of the separatrix points to the saddle."""
    portrait = compute_portrait(run_js, kappa, gains)
    for name, side, saddle in [
        ("slipUpper", "right", (pi, portrait["zPlus"])),
        ("slipLower", "right", (-pi, portrait["zMinus"])),
        ("lockinUpper", "left", (pi, portrait["zMinus"])),
        ("lockinLower", "left", (-pi, portrait["zPlus"])),
    ]:
        offset = np.array(portrait[name]["points"][0]) - saddle
        system = reference_system(run_js, kappa, side, gains)
        velocity = np.array(system(0.0, tuple(saddle + offset)))
        directions = offset / np.hypot(*offset), velocity / np.hypot(*velocity)
        np.testing.assert_allclose(directions[1], -directions[0], atol=0.01)


@pytest.mark.parametrize(
    ("gains", "kappa", "expected"),
    [
        (OSCILLATORY, 0.1, "TWO_SEPARATRICES"),  # Fig. 4a
        (OSCILLATORY, 0.15, "ONE_SEPARATRIX"),  # Fig. 4b
        (OSCILLATORY, 0.3, "NO_ESTIMATE"),
        (OVERDAMPED, 0.1, "TWO_SEPARATRICES"),  # Fig. 4c
        (OVERDAMPED, 0.15, "ONE_SEPARATRIX"),  # Fig. 4d
        (OVERDAMPED, 0.3, "NO_ESTIMATE"),
        (SLOW, 0.1, "TWO_SEPARATRICES"),
        (REALISTIC, 0.05, "TWO_SEPARATRICES"),
        ({"kp": 0.133, "ki": 2.9}, 0.04, "TWO_SEPARATRICES"),  # 10 Hz
    ],
)
def test_lockin_case(
    run_js: RunJS, gains: Gains, kappa: float, expected: str
) -> None:
    assert run_js(
        f"([gains, kappa]) => computePortrait({{ ...PLL, ...gains }}, kappa).lockinCase === {expected}",
        [gains, kappa],
    )


def test_overdamped_portrait_matches_paper(run_js: RunJS) -> None:
    """The heights of the curves above and below the origin, read off Fig. 4c."""
    portrait = compute_portrait(run_js, 0.1, OVERDAMPED)
    for name, expected in [
        ("slipUpper", 0.97),
        ("lockinUpper", 0.69),
        ("lockinLower", -0.52),
        ("slipLower", -1.05),
    ]:
        beta, zeta = np.array(portrait[name]["points"]).T
        assert zeta[np.argmin(np.abs(beta))] == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED])
@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
@pytest.mark.parametrize("start_time", [0.0, 1.0, 4.5])
def test_trajectory_matches_scipy(
    run_js: RunJS, start_time: float, kappa: float, gains: Gains
) -> None:
    """It ends after the first forcing period that brings it close to the oscillation."""
    trajectory = compute_trajectory(run_js, kappa, START, gains, start_time)
    steady = solve_ivp(
        forced_reference(run_js, kappa, gains),
        t_span=(0.0, start_time + pi),
        y0=compute_oscillation(run_js, kappa, gains)[0],
        rtol=1e-9,
        atol=1e-11,
    ).y[:, -1]
    times = start_time + pi * np.arange(301)
    solution = solve_ivp(
        forced_reference(run_js, kappa, gains),
        t_span=(times[0], times[-1]),
        y0=START,
        t_eval=times,
        rtol=1e-9,
        atol=1e-11,
    )
    beta, zeta = solution.y - steady[:, np.newaxis]
    settled = np.hypot(2 * np.sin(beta / 2), zeta) < 0.003
    assert settled.any()
    np.testing.assert_allclose(
        trajectory[-1], solution.y[:, np.argmax(settled)], atol=1e-4
    )


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED, SLOW])
@pytest.mark.parametrize("kappa", [0.05, 0.15, 0.3])
def test_oscillation_matches_scipy(run_js: RunJS, kappa: float, gains: Gains) -> None:
    """The PLL is started on the oscillation and has to follow it for many periods."""
    oscillation = compute_oscillation(run_js, kappa, gains)
    solution = solve_ivp(
        forced_reference(run_js, kappa, gains),
        t_span=(0.0, 41 * pi),
        y0=oscillation[0],
        t_eval=np.linspace(40 * pi, 41 * pi, 200),
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(oscillation[0], solution.y[:, 0], atol=1e-4)
    np.testing.assert_allclose(oscillation[-1], oscillation[0], atol=1e-6)  # closed
    for extremum in [np.min, np.max]:
        np.testing.assert_allclose(
            extremum(oscillation, axis=0), extremum(solution.y, axis=1), atol=1e-3
        )


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED])
def test_oscillation_attracts(run_js: RunJS, gains: Gains) -> None:
    solution = solve_ivp(
        forced_reference(run_js, 0.15, gains), (0.0, 100 * pi), (0.0, 0.0), rtol=1e-9, atol=1e-11
    )
    steady = compute_oscillation(run_js, 0.15, gains)[0]
    np.testing.assert_allclose(solution.y[:, -1], steady, atol=1e-4)


# ---------- Characteristics of the tuning ----------


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED, SLOW, {"kp": 0.2, "ki": 400}])
def test_characteristics(run_js: RunJS, gains: Gains) -> None:
    actual = run_js("(gains) => characteristics({ ...PLL, ...gains }, 0.1)", gains)
    pll = run_js("(gains) => ({ ...PLL, ...gains })", gains)
    K1, K2 = pll["kp"] * pll["voltage"], pll["ki"] * pll["voltage"]

    # The poles of the closed loop are -damping * w +- w * sqrt(damping^2 - 1)
    poles = np.roots([1, K1, K2])
    natural_frequency = sqrt(abs(np.prod(poles)))
    assert actual["naturalFrequency"] == pytest.approx(natural_frequency / (2 * pi))
    assert actual["damping"] == pytest.approx(-sum(poles).real / 2 / natural_frequency)

    def gain(frequency: float) -> float:
        s = 2j * pi * frequency
        return abs((K1 * s + K2) / (s**2 + K1 * s + K2))

    bandwidth = actual["bandwidth"]
    assert gain(bandwidth) == pytest.approx(1 / sqrt(2))
    assert all(gain(f) < 1 / sqrt(2) for f in np.linspace(1.01, 20, 50) * bandwidth)


@pytest.mark.parametrize("ki", [12.14, 17.0, 18.9, 21.0, 182.0])
@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.3])
def test_type_follows_definition(run_js: RunJS, ki: float, kappa: float) -> None:
    """Definition 1: the Q factor (8) is above or below 1/2 at all times."""
    gains = {"ki": ki}
    actual = run_js(
        "([gains, kappa]) => characteristics({ ...PLL, ...gains }, kappa).type",
        [gains, kappa],
    )
    C = run_js("(gains) => coefficients({ ...PLL, ...gains })", gains)
    mu = np.abs(1 + kappa * np.exp(-2j * np.linspace(0, pi, 201)))
    Q = np.sqrt(C["C2"] / (C["C1"] ** 2 * mu))
    expected = (
        "oscillatory"
        if np.all(Q > 0.5)
        else "overdamped"
        if np.all(Q < 0.5)
        else "time-varying"
    )
    assert actual == expected


# ---------- Common sense ----------


def polygon_area(points: np.ndarray) -> float:
    x, y = points.T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def is_inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Counts how many edges a ray from the point to the right crosses."""
    x, y = point
    x1, y1 = polygon.T
    x2, y2 = np.roll(polygon, -1, axis=0).T
    spans = (y1 > y) != (y2 > y)
    crossings = x1[spans] + (y - y1[spans]) * (x2 - x1)[spans] / (y2 - y1)[spans]
    return np.count_nonzero(crossings > x) % 2 == 1


def test_balanced_portrait(run_js: RunJS) -> None:
    """Without unbalance there is nothing to estimate: the bounds coincide, are symmetric about
    the origin, and the PLL settles in the origin."""
    portrait = compute_portrait(run_js, 0.0)
    curves = {
        name: np.array(portrait[name]["points"])
        for name in ["slipUpper", "slipLower", "lockinUpper", "lockinLower"]
    }
    np.testing.assert_allclose(curves["slipUpper"], curves["lockinUpper"], atol=1e-9)
    np.testing.assert_allclose(curves["slipLower"], curves["lockinLower"], atol=1e-9)
    np.testing.assert_allclose(curves["slipUpper"], -curves["slipLower"], atol=1e-9)
    np.testing.assert_allclose(compute_oscillation(run_js, 0.0), 0.0, atol=1e-6)


def test_unbalance_grows_oscillation_and_shrinks_domain(run_js: RunJS) -> None:
    kappas = np.arange(0.01, 0.19, 0.01).tolist()
    portraits = [compute_portrait(run_js, kappa) for kappa in kappas]
    oscillation_areas = [
        polygon_area(compute_oscillation(run_js, kappa)) for kappa in kappas
    ]
    domain_areas = [polygon_area(np.array(p["domain"])) for p in portraits]
    assert np.all(np.diff(oscillation_areas) > 0)
    assert np.all(np.diff(domain_areas) < 0)


@pytest.mark.parametrize("kappa", [0.02, 0.05, 0.1, 0.15, 0.18])
def test_regions_do_not_conflict(run_js: RunJS, kappa: float) -> None:
    """The oscillation is inside the lock-in domain, which is between the slipping regions."""
    portrait = compute_portrait(run_js, kappa)
    domain = np.array(portrait["domain"])
    assert all(is_inside(p, domain) for p in compute_oscillation(run_js, kappa))

    upper = np.array(portrait["slipUpper"]["points"])[::-1]  # goes from pi to -pi
    lower = np.array(portrait["slipLower"]["points"])
    assert np.all(np.diff(upper[:, 0]) > 0)
    assert np.all(np.diff(lower[:, 0]) > 0)
    beta, zeta = domain.T
    assert np.all(zeta < np.interp(beta, *upper.T))
    assert np.all(zeta > np.interp(beta, *lower.T))


@pytest.mark.parametrize("kappa", [0.02, 0.05, 0.1, 0.15, 0.18])
def test_trajectory_settles_on_oscillation(run_js: RunJS, kappa: float) -> None:
    """The PLL stays in the lock-in domain and settles on the oscillation."""
    portrait = compute_portrait(run_js, kappa)
    trajectory = compute_trajectory(run_js, kappa, START)
    domain = np.array(portrait["domain"])
    assert all(is_inside(point, domain) for point in trajectory)
    steady = compute_oscillation(run_js, kappa)[0]
    assert np.hypot(*(trajectory[-1] - steady)) < 0.003


def test_endless_slipping_is_cut(run_js: RunJS) -> None:
    trajectory = compute_trajectory(run_js, 0.1, (0.0, 2.8), {"kp": 0.2, "ki": 5})
    assert trajectory[-1][0] == pytest.approx(39 * pi)
    assert np.all(trajectory[:, 0] < 39 * pi + 1e-6)


@pytest.mark.parametrize(
    ("gains", "height"),  # of the interesting part of the portrait
    [(OSCILLATORY, 2.4), (OVERDAMPED, 1.2), (REALISTIC, 0.8)],
)
@pytest.mark.parametrize("kappa", [0.0, 0.03, 0.06, 0.09])
def test_guarantees_hold(
    run_js: RunJS, kappa: float, gains: Gains, height: float
) -> None:
    """The PLL slips from everywhere in the slipping regions, and nowhere in the domain."""
    starts = [(b, z) for b in np.linspace(-3, 3, 13) for z in np.linspace(-height, height, 13)]
    portrait = compute_portrait(run_js, kappa, gains)
    slip_regions = [np.array(region) for region in portrait["slipRegions"]]
    domain = np.array(portrait["domain"])
    slipped = run_js(
        """([kappa, starts, gains]) => {
            const pll = { ...PLL, ...gains };
            const oscillation = computeOscillation(pll, kappa);
            return starts.map((start) => countSlips(computeTrajectory(pll, kappa, start, oscillation)) > 0);
        }""",
        [kappa, starts, gains],
    )
    checked = 0
    for start, start_slipped in zip(starts, slipped):
        if any(is_inside(start, region) for region in slip_regions):
            assert start_slipped, start
            checked += 1
        elif is_inside(start, domain):
            assert not start_slipped, start
            checked += 1
    assert checked > 80


def test_only_coefficients_matter(run_js: RunJS) -> None:
    """Twice the voltage with half the gains is the same system."""
    original, rescaled = run_js(
        """() => [
            PLL,
            { ...PLL, kp: PLL.kp / 2, ki: PLL.ki / 2, voltage: PLL.voltage * 2 },
        ].map((pll) => computePortrait(pll, 0.1))"""
    )
    for name in ["slipUpper", "slipLower", "lockinUpper", "lockinLower"]:
        np.testing.assert_allclose(
            rescaled[name]["points"], original[name]["points"], atol=1e-9
        )


@pytest.mark.parametrize("ki", [1, 12.14, 40, 100])  # range of the sliders
@pytest.mark.parametrize("kp", [0.1, 0.266, 0.5])
def test_portrait_never_freezes(run_js: RunJS, kp: float, ki: float) -> None:
    """Computes and draws the portrait for the whole range of the unbalance slider."""
    count = run_js(
        """([kp, ki]) => {
            let count = 0;
            for (let permille = 0; permille <= 200; permille += 2) {
                const pll = { ...PLL, kp, ki };
                const kappa = permille / 1000;
                render(computePortrait(pll, kappa), computeOscillation(pll, kappa), computeTrajectory(pll, kappa, [3, 2.4]));
                if (document.getElementById("plot").innerHTML.includes("NaN")) throw Error(`NaN at ${permille}`);
                count++;
            }
            return count;
        }""",
        [kp, ki],
    )
    assert count == 101


# ---------- Initial point of the trajectory ----------


def test_slipping_trajectory_is_split_into_periods(run_js: RunJS) -> None:
    """From the slipping region, the trajectory leaves on the right and returns on the left."""
    trajectory = compute_trajectory(run_js, 0.1, (0.0, 2.3))
    slips = round(trajectory[-1, 0] / (2 * pi))
    assert slips >= 1

    pieces = [
        np.array(piece)
        for piece in run_js("(points) => splitIntoPeriods(points)", trajectory.tolist())
    ]
    assert len(pieces) == slips + 1
    for i, piece in enumerate(pieces):
        first = 0 if i == 0 else 1  # except for the shared steps, pieces are in |beta| < pi
        last = len(piece) if i == slips else -1
        assert np.all(np.abs(piece[first:last, 0]) <= pi)
    for before, after in zip(pieces, pieces[1:]):
        np.testing.assert_allclose(before[-2:] - after[:2], [[2 * pi, 0]] * 2, atol=1e-9)


def test_curves_repeat_on_neighboring_periods(page: Page) -> None:
    """The copies are 2 pi to the left and right of the originals."""
    boxes = page.evaluate(
        """() => ["regions", "separatrices", "trajectory"].map((id) =>
            [`[id="${id}"]`, `use[href="#${id}"]`].flatMap((selector) =>
                [...document.querySelectorAll(selector)].map((shape) => shape.getBoundingClientRect().x)))"""
    )
    ticks = page.locator("#portrait > text .symbol")  # of the labels at -pi and pi
    left, right = (tick.bounding_box()["x"] for tick in ticks.all())
    for original, *copies in boxes:
        assert copies == pytest.approx([original - (right - left), original + (right - left)], abs=5)


def test_coinciding_separatrices_are_drawn_once(page: Page) -> None:
    def count(cls: str) -> int:
        return page.locator(f"#portrait .{cls}").count()

    page.locator("#unbalance").fill("0")
    assert count("slip-line") == 0
    assert count("lockin-line") > 0
    page.locator("#unbalance").fill("0.1")
    assert count("slip-line") > 0
    assert count("lockin-line") > 0


@pytest.mark.parametrize("kappa", [0.193, 0.2, 0.22, 0.24])
def test_spiraling_separatrix_is_cut(run_js: RunJS, kappa: float) -> None:
    """It ends on the vertical axis below the origin, inside its own first turn."""
    points, drawn = run_js(
        """(kappa) => {
            const { points } = computePortrait(PLL, kappa).lockinLower;
            return [points, cutAtPassage(points, 3)];
        }""",
        kappa,
    )
    assert drawn[:-1] == points[: len(drawn) - 1]
    after = next(i for i, (b, _) in enumerate(drawn) if b > 0)
    first_passage = np.interp(0, *np.transpose(drawn[after - 1 : after + 1]))
    assert drawn[-1][0] == 0
    assert first_passage < drawn[-1][1] < 0


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        ([-2, 1, -1, 0], 0),
        ([3, 3.2, 6], 1),
        ([3, 4, 9, 10, 12], 2),
        ([-3, -4, -10, -16, -18], 3),
        ([3, 3.2, 3, 0], 2),  # slips and returns
        ([pi, 3, 0], 0),
        ([-pi, -4], 1),
        ([0, 6, 12, 5 * pi], 2),  # between two periods, should not hang
        ([0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 39 * pi / 2], 10),
    ],
)
def test_count_slips(run_js: RunJS, phases: list[float], expected: int) -> None:
    trajectory = [(phase, 0.0) for phase in phases]
    assert run_js("countSlips", trajectory) == expected


@pytest.mark.parametrize(
    ("slips", "expected"),
    [
        (0, "locked in"),
        (1, "slipped"),
        (2, "slipped twice"),
        (3, "slipped 3 times"),
        (4, "slips a lot"),
    ],
)
def test_outcome_fits_frame(run_js: RunJS, slips: int, expected: str) -> None:
    label, text_width, frame_width = run_js(
        """(slips) => {
            const trajectory = computeTrajectory(PLL, 0.1, [-2, 0.8]);
            const pen = render(computePortrait(PLL, 0.1), computeOscillation(PLL, 0.1), trajectory);
            const outcome = document.getElementById("outcome");
            outcome.innerHTML = drawOutcome(pen, trajectory, slips);
            const text = outcome.querySelector("text");
            return [text.textContent, text.getComputedTextLength(),
                    outcome.querySelector("rect").width.baseVal.value];
        }""",
        slips,
    )
    assert label == expected
    assert 6 < frame_width - text_width < 36


@pytest.mark.parametrize(
    ("start", "side_x", "side_y"),  # +1 is to the right and below
    [
        ((-2.0, 0.8), -1, 1),  # the trajectory goes up right
        ((1.0, 1.0), -1, -1),  # down right
        ((2.0, -0.8), 1, -1),  # down left
        ((-1.0, -1.0), 1, 1),  # up left
        ((1.0, 2.5), -1, 1),  # down right, but there is no room above
        ((-1.0, -2.5), 1, -1),  # up left, but there is no room below
    ],
)
def test_outcome_is_opposite_to_trajectory(
    run_js: RunJS, start: State, side_x: int, side_y: int
) -> None:
    stem, box, handle_y, frame = run_js(
        """(start) => {
            const trajectory = computeTrajectory(PLL, 0.1, start);
            const pen = render(computePortrait(PLL, 0.1), computeOscillation(PLL, 0.1), trajectory);
            const outcome = document.getElementById("outcome");
            outcome.innerHTML = drawOutcome(pen, trajectory, 0);
            const line = outcome.querySelector("line");
            const corners = (box) => [box.x, box.y, box.x + box.width, box.y + box.height];
            return [[line.x2.baseVal.value, line.y2.baseVal.value],
                    corners(outcome.querySelector("rect").getBBox()),
                    pen.toY(start[1]),
                    corners(document.querySelector("#portrait > .frame").getBBox())];
        }""",
        start,
    )
    assert np.sign(stem).tolist() == [side_x, side_y]
    assert abs(stem[0]) == abs(stem[1])  # 45 degrees
    left, top, right, bottom = box
    corner = (left if side_x > 0 else right, top if side_y > 0 else bottom)
    np.testing.assert_allclose(corner, stem, atol=1.5)
    assert frame[1] <= handle_y + top
    assert handle_y + bottom <= frame[3]


def test_initial_time_changes_only_trajectory(page: Page) -> None:
    def drawn(selector: str) -> list[str]:
        shapes = page.locator(f"#portrait {selector}")
        return shapes.evaluate_all("(shapes) => shapes.map((shape) => shape.outerHTML)")

    others = ".slip-line, .lockin-line, .oscillation, #portrait > text"
    trajectory = drawn(".trajectory")
    rest = drawn(others)
    slider = page.locator("#start-time")
    assert page.locator("#start-time-value").inner_text() == "0.0 ms"
    slider.fill("5")
    assert page.locator("#start-time-value").inner_text() == "5.0 ms"
    assert drawn(".trajectory") != trajectory
    assert drawn(others) == rest


def test_play_cycles_initial_time(page: Page) -> None:
    def shown_time() -> float:
        return float(page.locator("#start-time-value").inner_text().removesuffix(" ms"))

    def trajectory() -> str:
        return page.locator("#portrait .trajectory").first.get_attribute("d")

    slider = page.locator("#start-time")
    slider.fill("9.5")
    before = trajectory()
    page.get_by_role("button", name="Play").click()
    page.wait_for_function("Number(document.getElementById('start-time').value) < 5")  # wraps
    page.wait_for_function("Number(document.getElementById('start-time').value) > 0.3")
    assert trajectory() != before
    page.locator("#kp").fill("0.4")  # does not stop it
    page.get_by_role("button", name="Pause").click()
    paused = shown_time()
    assert paused == pytest.approx(float(slider.input_value()), abs=0.11)
    page.wait_for_timeout(200)
    assert shown_time() == paused

    page.get_by_role("button", name="Play").click()
    slider.fill("3")  # moving the slider pauses
    page.wait_for_timeout(200)
    assert shown_time() == 3.0
    assert page.get_by_role("button", name="Play").count() == 1


def test_initial_time_covers_forcing_period(page: Page, run_js: RunJS) -> None:
    period = run_js("() => 1000 * FORCING_PERIOD / GRID.frequency")  # in ms
    assert float(page.locator("#start-time").get_attribute("max")) == pytest.approx(period)
    trajectories = [
        compute_trajectory(run_js, 0.1, START, start_time=time) for time in [0.0, pi, 2 * pi]
    ]
    for trajectory in trajectories[1:]:
        np.testing.assert_allclose(trajectory[-1], trajectories[0][-1], atol=1e-5)


@pytest.mark.parametrize("ki", ["0", "0.5", "1", "1.5", "2"])
@pytest.mark.parametrize("kp", ["0.1", "0.266", "0.5"])
def test_major_grid_lines_have_labels(page: Page, kp: str, ki: str) -> None:
    page.locator("#kp").fill(kp)
    page.locator("#ki").fill(ki)
    major, labels = page.evaluate(
        """() => {
            const lines = [...document.querySelectorAll("#portrait line.grid-major")];
            const texts = [...document.querySelectorAll("#portrait > text")];
            return [
                lines.map((line) => [line.getAttribute("y1"), line.getAttribute("y2")])
                    .filter(([y1, y2]) => y1 === y2).map(([y1]) => Number(y1)),
                texts.filter((text) => text.getAttribute("x") === "35")
                    .map((text) => [Number(text.getAttribute("y")), text.textContent]),
            ];
        }"""
    )
    heights = np.array([height for height, _ in labels])
    assert all(np.abs(heights - line).min() < 0.01 for line in major)
    assert np.abs(np.diff(heights)).min() > 18  # no overlaps
    values = [float(label.replace("−", "-")) for _, label in labels]
    steps = np.diff(values)
    assert np.allclose(steps, 0.1) or np.allclose(steps, 0.5)


def test_message_appears_without_javascript(
    browser: Browser, page: Page, url: str
) -> None:
    message = "This page doesn’t work without JavaScript!"
    assert message not in page.locator("body").inner_text()
    without_javascript = browser.new_page(java_script_enabled=False)
    without_javascript.goto(url)
    assert message in without_javascript.locator("body").inner_text()
    without_javascript.close()


def test_explanation_can_be_opened(page: Page) -> None:
    equations = page.locator("details math")
    assert not equations.first.is_visible()
    assert page.get_by_role("group", name="Parameters").is_visible()
    page.locator("summary").click()
    assert equations.first.is_visible()
    page.locator("summary").click()
    assert not equations.first.is_visible()


def test_page_states_grid_of_model(page: Page, run_js: RunJS) -> None:
    page.locator("summary").click()
    voltage, frequency = run_js("() => [GRID.voltage, GRID.frequency / (2 * Math.PI)]")
    text = page.locator(".intro").inner_text().replace("\N{NO-BREAK SPACE}", " ")
    assert f"{voltage} V peak" in text
    assert f"{frequency:.0f} Hz" in text


def test_latex_becomes_equations(page: Page) -> None:
    body = page.locator("body")
    assert body.locator("math").count() > 0
    assert body.locator("merror, .temml-error").count() == 0
    assert "\\" not in body.text_content()  # an unknown command would stay as it is


def test_equations_use_latin_modern(page: Page) -> None:
    loaded = page.evaluate(
        """async () => {
            await document.fonts.ready;
            return [...document.fonts].filter((font) => font.status === "loaded").map((font) => font.family);
        }"""
    )
    assert [family.strip("'\"") for family in loaded] == ["Latin Modern Math"]


def test_notes_appear_in_popup(page: Page) -> None:
    page.locator("summary").click()
    popup = page.locator("#popup")
    links = page.locator(".note-link")
    assert links.count() > 0
    for link in links.all():
        note = page.locator(link.get_attribute("href"))  # below the text
        link.click()
        assert popup.inner_text() == note.inner_text() != ""
        box = popup.bounding_box()
        assert box["x"] >= 0
        assert box["x"] + box["width"] <= page.viewport_size["width"]
        page.keyboard.press("Escape")
        assert not popup.is_visible()


def test_sliders_update_page(page: Page) -> None:
    def shown(name: str) -> str:
        return page.locator(f"#{name}").inner_text()

    names = ["kp-value", "ki-value", "unbalance-value"]
    assert [shown(name) for name in names] == ["0.3", "10", "5.0%"]
    table = page.locator(".parameters")
    assert table.locator("> label, > span:not([id])").all_inner_texts() == [
        "Proportional gain",
        "Integral gain",
        "Unbalance factor",
        "Damping factor",
        "Natural frequency",
        "Bandwidth (−3 dB)",
    ]
    group = page.get_by_role("group", name="Parameters")
    assert group.get_by_role("slider").count() == 3
    assert group.get_by_role("button").count() == 5  # presets
    assert page.locator(".initial-time label").inner_text() == "Initial time: 0.0 ms"
    assert shown("damping") == "0.86 (oscillatory type)"
    assert shown("natural-frequency") == "9 Hz"
    assert shown("bandwidth") == "21 Hz"
    before = page.locator("#portrait").inner_html()
    page.locator("#ki").fill("0.477")
    assert shown("ki-value") == "3"
    assert shown("damping") == "1.56 (overdamped type)"
    overdamped = page.locator("#portrait").inner_html()
    assert overdamped != before
    page.locator("#kp").fill("0.1")
    assert shown("kp-value") == "0.1"
    assert shown("damping") == "0.52 (oscillatory type)"
    assert page.locator("#portrait").inner_html() != overdamped


def test_values_match_sliders_after_going_back(page: Page) -> None:
    """Browsers can restore the sliders of a page without telling the page."""
    initial = {"kp": "0.3", "ki": "1", "unbalance": "5", "start-time": "0"}
    for slider, value in {"kp": "0.5", "ki": "2", "unbalance": "20", "start-time": "5"}.items():
        page.locator(f"#{slider}").fill(value)
    page.goto("about:blank")
    page.go_back()
    page.wait_for_timeout(300)
    for slider, value in initial.items():
        assert page.locator(f"#{slider}").input_value() == value
    assert page.locator("#kp-value").inner_text() == "0.3"
    assert page.locator("#start-time-value").inner_text() == "0.0 ms"


def test_scale_follows_curves(page: Page) -> None:
    """The initial point and the grid stay at the same zeta, which the axis labels show."""

    def center(selector: str) -> float:
        box = page.locator(selector).last.bounding_box()
        return box["y"] + box["height"] / 2

    heights = []
    for logarithm in ["0.5", "1.061", "1.3"]:
        page.locator("#ki").fill(logarithm)
        zero = center("#portrait text:text-is('0')")
        unit = 5 * (zero - center("#portrait text:text-is('0.2')"))
        assert zero - start_center(page)[1] == pytest.approx(0.2 * unit, abs=1)
        lines = page.locator("#portrait line.grid-minor, #portrait line.grid-major")
        horizontal = [
            box["y"]
            for box in (line.bounding_box() for line in lines.all())
            if box["width"] > box["height"]
        ]
        np.testing.assert_allclose(np.diff(sorted(horizontal)), unit / 10, atol=1)
        heights.append(unit)
    assert heights == sorted(heights, reverse=True)
    assert heights[0] > 1.2 * heights[-1]


def test_scale_is_fixed_while_dragging_then_pushes_start(page: Page) -> None:
    def labels() -> list[str]:
        texts = page.locator("#portrait > text")
        return texts.evaluate_all("(texts) => texts.map((text) => text.outerHTML)")

    x, y = start_center(page)
    before = labels()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x, y - 5000)  # to the top edge
    assert labels() == before
    page.mouse.up()

    def height_in_frame() -> float:
        return start_center(page)[1] - page.locator("#portrait > .frame").bounding_box()["y"]

    page.locator("#ki").fill("0.1")  # the curves shrink, the point stays on the edge
    assert height_in_frame() == pytest.approx(0, abs=1)
    curve = page.locator("#portrait .slip-line:not(.arrow)").first.bounding_box()
    frame = page.locator("#portrait > .frame").bounding_box()
    assert curve["y"] - frame["y"] < 0.1 * frame["height"]  # zoomed in fully
    page.locator("#ki").fill("1.5")  # the point keeps its new coordinates
    assert height_in_frame() > 20


@pytest.mark.parametrize("gains", [OSCILLATORY, OVERDAMPED, {"kp": 0.5, "ki": 100}])
@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.2, 0.3])
def test_curves_fit_plot(run_js: RunJS, kappa: float, gains: Gains) -> None:
    portrait = compute_portrait(run_js, kappa, gains)
    y_lim = run_js(
        "([kappa, gains]) => verticalLimit(computePortrait({ ...PLL, ...gains }, kappa))",
        [kappa, gains],
    )
    for name in ["slipUpper", "slipLower", "lockinUpper", "lockinLower"]:
        assert np.abs(np.array(portrait[name]["points"])[:, 1]).max() < y_lim


@pytest.mark.parametrize("slider", ["kp", "ki", "unbalance", "start-time"])
def test_ticks_match_slider(page: Page, slider: str) -> None:
    """The thumb set to the value of a labeled tick is above this tick."""
    logarithmic = slider == "ki"
    ticks = page.locator(f"#{slider} + .ticks span:not(:empty)").all()
    control = page.locator(f"#{slider}")
    track = control.bounding_box()
    low, high = (float(control.get_attribute(name)) for name in ["min", "max"])
    for tick in ticks:
        value = float(tick.inner_text().rstrip("% ms"))
        control.fill(f"{np.log10(value) if logarithmic else value:.3f}")
        assert float(page.locator(f"#{slider}-value").inner_text().rstrip("% ms")) == value
        share = (float(control.input_value()) - low) / (high - low)
        box = tick.bounding_box()
        assert box["x"] + box["width"] / 2 == pytest.approx(
            track["x"] + 8 + share * (track["width"] - 16), abs=0.5
        )
    assert float(ticks[0].inner_text().rstrip("% ms")) == pytest.approx(
        10**low if logarithmic else low, rel=0.001
    )
    assert float(ticks[-1].inner_text().rstrip("% ms")) == pytest.approx(
        10**high if logarithmic else high, rel=0.001
    )


def test_separatrix_arrows_converge(page: Page) -> None:
    def arrows(cls: str, percent: str) -> np.ndarray:
        """Sorted rows (x, y, angle)."""
        page.locator("#unbalance").fill(percent)
        transforms = page.locator(f"#portrait .{cls}.arrow").evaluate_all(
            "(paths) => paths.map((path) => path.getAttribute('transform'))"
        )
        rows = [re.findall(r"-?[\d.]+(?:e-?\d+)?", transform) for transform in transforms]
        return np.array(sorted([float(number) for number in row] for row in rows))

    balanced = arrows("lockin-line", "0")
    assert len(balanced) == 4
    for cls in ["slip-line", "lockin-line"]:
        np.testing.assert_allclose(arrows(cls, "0.1"), balanced, atol=2)


@pytest.mark.parametrize("zeta", [-1.8, 0.8, 2.2])
def test_trajectory_arrow_moves_smoothly(run_js: RunJS, zeta: float) -> None:
    """The only arrow keeps its distance and does not jump when the initial point moves."""
    arrows = np.array(
        run_js(
            """(zeta) => {
                const portrait = computePortrait(PLL, 0.1);
                const oscillation = computeOscillation(PLL, 0.1);
                return Array.from({ length: 200 }, (_, i) => {
                    const start = [-2 + 0.005 * i, zeta];
                    const pen = render(portrait, oscillation, computeTrajectory(PLL, 0.1, start));
                    const arrows = document.querySelectorAll("#portrait .trajectory.arrow");
                    if (arrows.length !== 1) throw new Error("expected one arrow");
                    const { e, f, a, b } = arrows[0].transform.baseVal.consolidate().matrix;
                    return [e - pen.toX(start[0]), f - pen.toY(start[1]), Math.atan2(b, a)];
                });
            }""",
            zeta,
        )
    )
    distances = np.hypot(arrows[:, 0], arrows[:, 1])
    assert np.all((distances > 30) & (distances < 40.1))  # 40 along the curve
    steps = np.abs(np.diff(arrows, axis=0))
    assert np.all(steps[:, :2] < 1)  # SVG units, the start moves by 0.36
    assert np.all(steps[:, 2] < np.radians(1))


@pytest.mark.parametrize("start", [(0.4 * pi, 0.3), (-0.4 * pi, -0.3), (2.0, 0.1)])
@pytest.mark.parametrize("kappa", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("gains", [{"kp": 0.05, "ki": 56.9}, REALISTIC, SLOW])
def test_trajectory_arrow_points_along_curve(
    run_js: RunJS, gains: Gains, kappa: float, start: State
) -> None:
    arrow, curve = run_js(
        """([gains, kappa, start]) => {
            const pll = { ...PLL, ...gains };
            const trajectory = computeTrajectory(pll, kappa, start);
            const pen = render(computePortrait(pll, kappa), computeOscillation(pll, kappa), trajectory);
            const arrow = document.querySelector("#portrait .trajectory.arrow");
            const { a, b, e, f } = arrow.transform.baseVal.consolidate().matrix;
            return [[a, b, e, f], trajectory.slice(0, 400).map(([b, z]) => [pen.toX(b), pen.toY(z)])];
        }""",
        [gains, kappa, start],
    )
    points = np.array(curve)
    steps = np.diff(points, axis=0)
    lengths = np.hypot(steps[:, 0], steps[:, 1])
    i = np.searchsorted(np.cumsum(lengths), 40)
    tangent = steps[i] / lengths[i]
    assert np.dot(tangent, arrow[:2]) > np.cos(np.radians(30))
    assert np.hypot(*(points[i] - arrow[2:])) < lengths[i] + 0.01


def test_dragging_does_not_select_text(page: Page) -> None:
    page.set_viewport_size({"width": 1000, "height": 2400})  # shows the whole plot

    def drag(dx: float, dy: float) -> str:
        x, y = start_center(page)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + dx, y + dy, steps=10)
        selected = page.evaluate("getSelection().toString().trim()")
        page.mouse.up()
        return selected

    assert [drag(60, 40), drag(-30, -150), drag(100, 300), drag(0, -600)] == [""] * 4


@pytest.mark.parametrize(
    ("preset", "damping_type", "separatrices"),
    [("a", "oscillatory", 2), ("b", "oscillatory", 1), ("c", "overdamped", 2), ("d", "overdamped", 1)],
)
def test_presets_replicate_paper(
    page: Page, preset: str, damping_type: str, separatrices: int
) -> None:
    page.locator(".presets").get_by_role("button", name=preset, exact=True).click()
    assert f"({damping_type} type)" in page.locator("#damping").inner_text()
    solid = page.locator("#portrait .lockin-line:not(.arrow):not(.dotted)")
    assert solid.count() == separatrices
    assert page.locator("#portrait .lockin-fill").count() == 1
    assert page.locator("#unbalance-value").inner_text() == ("10.0%" if separatrices == 2 else "15.0%")


def test_separatrices_are_dotted_without_estimate(page: Page) -> None:
    page.locator(".presets").get_by_role("button", name="d", exact=True).click()
    page.locator("#unbalance").fill("20")
    assert page.locator("#portrait .lockin-fill").count() == 0
    assert page.locator("#portrait .lockin-line.dotted").count() == 2
    assert page.locator("#portrait .lockin-line").count() == 2  # no solid lines or arrows


def test_presets_reset_start(page: Page) -> None:
    def click(preset: str) -> None:
        page.locator(f".presets button[value=\"{preset}\"]").click()

    def start_position() -> list[float]:
        return page.evaluate(
            """() => {
                const { e, f } = document.getElementById("start").transform.baseVal.consolidate().matrix;
                return [e, f];
            }"""
        )

    click("a")
    default = start_position()
    page.locator("#start-time").fill("5")
    page.locator("#play").click()
    click("b'")
    assert page.locator("#play").get_attribute("aria-label") == "Play"  # paused
    assert page.locator("#start-time").input_value() == "0"
    assert page.locator("#start-time-value").inner_text() == "0.0 ms"
    assert page.locator("#kp-value").inner_text() == "0.5"
    assert page.locator("#ki-value").inner_text() == "100"
    assert page.locator("#unbalance-value").inner_text() == "15.0%"
    assert start_position() != pytest.approx(default, abs=10)
    # The outcome replaces the hint only after the user has dragged the point
    assert page.locator("#hint").is_visible()
    assert page.locator("#outcome").text_content() == ""
    for preset in "abcd":
        click("b'")
        page.locator("#start-time").fill("5")
        click(preset)
        assert page.locator("#start-time").input_value() == "0"
        assert page.locator("#start-time-value").inner_text() == "0.0 ms"
        assert start_position()[0] == pytest.approx(default[0])
    click("a")
    assert start_position() == pytest.approx(default)


def test_pll_can_follow_negative_sequence(run_js: RunJS) -> None:
    """Preset b' starts on a periodic solution where the PLL slips once every forcing period."""
    states = np.array(
        run_js(
            """() => {
                const system = forcedSystem(coefficients({ ...GRID, kp: 0.5, ki: 100 }), 0.15);
                const states = [[0.3144 * Math.PI, -2.0906]];
                for (let i = 0; i < 400; i++) states.push(integrate(system, states.at(-1), FORCING_PERIOD).at(-1));
                return states;
            }"""
        )
    )
    np.testing.assert_allclose(np.diff(states[:, 0]), -2 * pi, atol=1e-3)
    np.testing.assert_allclose(states[:, 1], -2.0906, atol=1e-3)


def test_preset_hints_appear_at_once(page: Page) -> None:
    def hints() -> list[str]:
        buttons = page.locator(".presets button")
        return buttons.evaluate_all(
            "(buttons) => buttons.map((button) => getComputedStyle(button, '::after').content)"
        )

    assert hints() == ["none"] * 5
    page.locator(".presets button").nth(3).hover()
    shown = hints()
    assert shown[3] == '"Overdamped type, two separatrices bound the lock-in domain"'
    assert shown[:3] + shown[4:] == ["none"] * 4
    page.mouse.move(0, 0)
    assert hints() == ["none"] * 5


def test_table_lines_are_evenly_spaced(page: Page) -> None:
    names = page.locator(".parameters > label, .parameters > span:not([id])").all()
    steps = np.diff([name.bounding_box()["y"] for name in names])
    assert len(steps) == 5
    np.testing.assert_allclose(steps[:3], steps[0], atol=0.5)  # after the sliders
    np.testing.assert_allclose(steps[3:], steps[-1], atol=0.5)
    assert steps[-1] < 0.6 * steps[0]


def test_dragging_initial_point_updates_plot(page: Page) -> None:
    def curves() -> list[str]:
        paths = page.locator("path.trajectory:not(.arrow)")
        return paths.evaluate_all("(paths) => paths.map((path) => path.outerHTML)")

    outcome = page.locator("#outcome text")
    hint = page.locator("#hint")
    x, y = start_center(page)
    before = curves()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.up()  # not moved yet
    assert hint.count() == 1
    assert outcome.count() == 0
    page.mouse.move(x + 8, y - 5)  # grabbed off center
    page.mouse.down()
    page.mouse.move(x + 68, y + 35)
    assert start_center(page) == pytest.approx((x + 60, y + 40), abs=1)
    assert hint.count() == 0
    assert outcome.text_content() == "locked in"
    during = curves()  # the mouse button is still down
    assert during != before
    page.mouse.move(x + 68, y - 5000)  # to the slipping region
    assert outcome.text_content() == "slips a lot"

    page.mouse.move(x + 5000, y)  # stays in the plot
    assert start_center(page)[0] < page.locator("#plot").bounding_box()["width"] + x
    page.mouse.move(x + 68, y + 35)
    page.mouse.up()
    page.mouse.move(x, y)
    assert curves() == during


# ---------- Integrator against exact solutions ----------

OSCILLATOR = "(_t, [x, y]) => [y, -x]"  # from (1, 0): x = cos(t), y = -sin(t)
CLOCK = "(t) => [1, Math.cos(t)]"  # from (0, 0): x = t, y = sin(t)


@pytest.mark.parametrize("t_max", [20.0, -20.0])
def test_integrator_solves_oscillator(run_js: RunJS, t_max: float) -> None:
    trajectory = np.array(
        run_js(f"(tMax) => integrate({OSCILLATOR}, [1, 0], tMax)", t_max)
    )
    np.testing.assert_allclose(trajectory[-1], [cos(t_max), -sin(t_max)], atol=1e-5)
    np.testing.assert_allclose(np.hypot(*trajectory.T), 1.0, atol=1e-5)


@pytest.mark.parametrize("t_max", [20.0, -20.0])
def test_integrator_solves_time_varying_system(run_js: RunJS, t_max: float) -> None:
    trajectory = np.array(run_js(f"(tMax) => integrate({CLOCK}, [0, 0], tMax)", t_max))
    t, y = trajectory.T
    assert t[-1] == pytest.approx(t_max, abs=1e-9)
    np.testing.assert_allclose(y, np.sin(t), atol=1e-5)


def test_integrator_error_follows_tolerance(run_js: RunJS) -> None:
    errors = []
    for rtol in [1e-3, 1e-6, 1e-9]:
        end = run_js(
            f"""(rtol) => integrate({OSCILLATOR}, [1, 0], 20, [],
                {{ rtol, atol: rtol / 1000, maxStep: 10 }}).at(-1)""",
            rtol,
        )
        errors.append(np.hypot(end[0] - cos(20.0), end[1] + sin(20.0)))
    assert errors[0] > 10 * errors[1] > 100 * errors[2]
    assert errors[2] < 1e-7


def test_integrating_back_returns_to_start(run_js: RunJS) -> None:
    end = run_js(
        """() => {
            const system = comparisonSystem(coefficients(PLL), 0.1, LEFT);
            const forward = integrate(system, [-3, 0.7], 10);
            return integrate(system, forward.at(-1), -10).at(-1);
        }"""
    )
    np.testing.assert_allclose(end, [-3.0, 0.7], atol=1e-4)


# ---------- Crossing detection against exact solutions ----------


def record_crossings(
    run_js: RunJS,
    system: str,
    start: list[float],
    t_max: float,
    value: str,
    direction: int | None = None,
    stop_after: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the crossing states and the trajectory."""
    result = run_js(
        f"""([start, tMax, direction, stopAfter]) => {{
            const crossings = [];
            const event = {{
                value: {value},
                direction: direction ?? undefined,
                onCrossing: (state, index) => {{
                    crossings.push({{ state, index }});
                    return crossings.length === stopAfter;
                }},
            }};
            const trajectory = integrate({system}, start, tMax, [event]);
            return {{ crossings, trajectory }};
        }}""",
        [start, t_max, direction, stop_after],
    )
    trajectory = np.array(result["trajectory"])
    for crossing in result["crossings"]:
        assert trajectory[crossing["index"]].tolist() == crossing["state"]
    states = [crossing["state"] for crossing in result["crossings"]]
    return np.array(states).reshape(-1, 2), trajectory


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    ("direction", "multiples"),
    [(None, [1, 2, 3, 4, 5, 6]), (1, [2, 4, 6]), (-1, [1, 3, 5])],
)
def test_crossing_times(
    run_js: RunJS, sign: int, direction: int | None, multiples: list[int]
) -> None:
    """sin(t) crosses zero at multiples of pi. The crossing at the start does not count.
    Backward in time, the direction is as seen along the integration."""
    value = "([, y]) => y" if sign > 0 else "([, y]) => -y"
    crossings, _ = record_crossings(
        run_js, CLOCK, [0, 0], sign * 20.0, value, direction
    )
    np.testing.assert_allclose(
        crossings[:, 0], sign * pi * np.array(multiples), atol=1e-5
    )
    np.testing.assert_allclose(crossings[:, 1], 0.0, atol=1e-9)


def test_crossing_states(run_js: RunJS) -> None:
    """The oscillator passes x = 0.5 downward at y = -sin(pi / 3) and upward at y = sin(pi / 3)."""
    crossings, _ = record_crossings(
        run_js, OSCILLATOR, [1, 0], 4 * pi, "([x]) => x - 0.5"
    )
    y = sqrt(3) / 2
    np.testing.assert_allclose(
        crossings, [[0.5, -y], [0.5, y], [0.5, -y], [0.5, y]], atol=1e-5
    )


def test_no_crossing_without_sign_change(run_js: RunJS) -> None:
    crossings, trajectory = record_crossings(
        run_js, OSCILLATOR, [1, 0], 20.0, "([x]) => x - 1.01"
    )
    assert len(crossings) == 0
    np.testing.assert_allclose(trajectory[-1], [cos(20.0), -sin(20.0)], atol=1e-5)


def test_integration_stops_at_crossing(run_js: RunJS) -> None:
    crossings, trajectory = record_crossings(
        run_js, CLOCK, [0, 0], 20.0, "([, y]) => y", stop_after=2
    )
    assert len(crossings) == 2
    np.testing.assert_allclose(trajectory[-1], [2 * pi, 0.0], atol=1e-5)
    assert np.all(np.diff(trajectory[:, 0]) > 0)  # nothing is recorded after the stop


def test_crossings_within_one_step_are_in_order(run_js: RunJS) -> None:
    """The first event stops the integration, even if it is listed last."""
    order = run_js(
        f"""() => {{
            const order = [];
            const event = (x, stop) => ({{
                value: ([t]) => t - x,
                onCrossing: () => {{ order.push(x); return stop; }},
            }});
            const events = [event(5.003, false), event(5.002, true), event(5.001, false)];
            integrate({CLOCK}, [0, 0], 20, events);
            return order;
        }}"""
    )
    assert order == [5.001, 5.002]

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

START = (-2.0, 0.8)  # in the lock-in domain for the default gains and kappa < 0.19
SIDES = ["left", "right"]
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
    page = browser.new_page()
    page.goto(url)
    yield page
    page.close()


@pytest.fixture
def run_js(page: Page) -> RunJS:
    """Calls a JavaScript function in the page, fails if it throws or takes too long.
    The function can use everything that the modules export."""

    def run(function: str, argument: Any = None) -> Any:
        # Started from a timer, because page.evaluate() would wait for a frozen page forever
        page.evaluate(
            """([source, argument, maxLength, modules]) => {
                window.outcome = null;
                setTimeout(async () => {
                    try {
                        const imported = await Promise.all(modules.map((name) => import(`/js/${name}.js`)));
                        const names = Object.assign({}, ...imported);
                        const run = Function(...Object.keys(names), `return (${source})`)(...Object.values(names));
                        const json = JSON.stringify(run(argument));
                        if (json.length > maxLength) throw Error(`Result too long: ${json.length}`);
                        window.outcome = { json };
                    } catch (error) {
                        window.outcome = { error: String(error) };
                    }
                });
            }""",
            [function, argument, MAX_RESULT_LENGTH, MODULES],
        )
        page.wait_for_function("window.outcome", timeout=TIMEOUT_MS)
        outcome = page.evaluate("window.outcome")
        assert "error" not in outcome, outcome["error"]
        return json.loads(outcome["json"])

    return run


def reference_system(run_js: RunJS, kappa: float, side: str) -> RHS:
    """Comparison system (16) or (17) from the paper, with G found directly from its definition:
    the minimum or maximum of (zeta + F(mu)) / mu over mu between 1 - kappa and 1 + kappa."""
    coefficients = run_js("() => coefficients(PLL)")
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


def compute_portrait(run_js: RunJS, kappa: float) -> dict[str, Any]:
    return run_js("(kappa) => computePortrait(PLL, kappa)", kappa)


def compute_trajectory(run_js: RunJS, kappa: float, start: State) -> np.ndarray:
    return np.array(
        run_js(
            "([kappa, start]) => computeTrajectory(PLL, kappa, start)", [kappa, start]
        )
    )


def compute_oscillation(run_js: RunJS, kappa: float) -> np.ndarray:
    return np.array(run_js("(kappa) => computeOscillation(PLL, kappa)", kappa))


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


def forced_reference(run_js: RunJS, kappa: float) -> RHS:
    """The PLL under unbalanced voltage. In the frame rotating with the positive sequence, the
    voltage vector is 1 + kappa * exp(-2jt): mu is its length, and F follows from its rotation."""
    coefficients = run_js("() => coefficients(PLL)")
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


@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
def test_separatrices_match_scipy(run_js: RunJS, kappa: float) -> None:
    portrait = compute_portrait(run_js, kappa)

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
            reference_system(run_js, kappa, side),
            t_span=(0.0, -60.0),
            y0=points[0],
            events=leave_strip,
            rtol=1e-9,
            atol=1e-11,
            max_step=0.1,
        )
        assert solution.status == 1, f"{name} does not leave the strip"
        np.testing.assert_allclose(
            points[-1], solution.y[:, -1], atol=1e-4, err_msg=name
        )


@pytest.mark.parametrize(
    ("kappa", "expected"),
    [
        (0.1, "TWO_SEPARATRICES"),  # Fig. 4a
        (0.15, "ONE_SEPARATRIX"),  # Fig. 4b
        (0.3, "NO_ESTIMATE"),
    ],
)
def test_lockin_case(run_js: RunJS, kappa: float, expected: str) -> None:
    assert run_js(
        f"(kappa) => computePortrait(PLL, kappa).lockinCase === {expected}", kappa
    )


@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
def test_trajectory_matches_scipy(run_js: RunJS, kappa: float) -> None:
    trajectory = compute_trajectory(run_js, kappa, START)
    solution = solve_ivp(
        forced_reference(run_js, kappa),
        t_span=(0.0, run_js("() => T_TRAJECTORY")),
        y0=START,
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(trajectory[-1], solution.y[:, -1], atol=1e-4)


@pytest.mark.parametrize("kappa", [0.05, 0.15, 0.3])
def test_oscillation_matches_scipy(run_js: RunJS, kappa: float) -> None:
    oscillation = compute_oscillation(run_js, kappa)
    solution = solve_ivp(
        forced_reference(run_js, kappa),
        t_span=(0.0, 41 * pi),
        y0=(0.0, 0.0),
        t_eval=np.linspace(40 * pi, 41 * pi, 200),
        rtol=1e-9,
        atol=1e-11,
    )
    np.testing.assert_allclose(oscillation[0], solution.y[:, 0], atol=1e-4)
    np.testing.assert_allclose(oscillation[-1], oscillation[0], atol=1e-4)  # closed
    for extremum in [np.min, np.max]:
        np.testing.assert_allclose(
            extremum(oscillation, axis=0), extremum(solution.y, axis=1), atol=1e-3
        )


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
    oscillation = compute_oscillation(run_js, kappa)
    end = trajectory[-60:]  # about one forcing period
    for extremum in [np.min, np.max]:
        np.testing.assert_allclose(
            extremum(end, axis=0), extremum(oscillation, axis=0), atol=2e-3
        )


@pytest.mark.parametrize("kappa", [0.0, 0.05, 0.1, 0.15])
def test_guarantees_hold(run_js: RunJS, kappa: float) -> None:
    """The PLL slips from everywhere in the slipping regions, and nowhere in the domain."""
    starts = [(b, z) for b in np.linspace(-3, 3, 13) for z in np.linspace(-2.4, 2.4, 13)]
    portrait = compute_portrait(run_js, kappa)
    slip_regions = [np.array(region) for region in portrait["slipRegions"]]
    domain = np.array(portrait["domain"])
    slipped = run_js(
        "([kappa, starts]) => starts.map((start) => countSlips(computeTrajectory(PLL, kappa, start)) > 0)",
        [kappa, starts],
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


@pytest.mark.parametrize("ki", [20, 100, 182, 1000])
@pytest.mark.parametrize("kp", [0.3, 0.483, 2.5])
def test_portrait_never_freezes(run_js: RunJS, kp: float, ki: float) -> None:
    """Computes and draws the portrait for the whole range of the unbalance slider."""
    count = run_js(
        """([kp, ki]) => {
            let count = 0;
            for (let permille = 0; permille <= 300; permille += 2) {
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
    assert count == 151


# ---------- Starting point of the trajectory ----------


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
    points, drawn, rest = run_js(
        """(kappa) => {
            const { points } = computePortrait(PLL, kappa).lockinLower;
            const { drawn, rest } = cutAtPassage(points, 3);
            return [points, drawn, rest];
        }""",
        kappa,
    )
    assert drawn[-1] == rest[0]
    assert drawn[:-1] + rest[1:] == points
    first_passage = next(z for b, z in drawn if b > 0)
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
def test_outcome_fits_frame(
    page: Page, run_js: RunJS, slips: int, expected: str
) -> None:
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


def test_unbalance_does_not_move_starting_point(page: Page) -> None:
    transforms = set()
    for percent in ["0", "10", "20", "30"]:
        page.locator("#unbalance").fill(percent)
        transforms.add(page.locator("#start").get_attribute("transform"))
    assert len(transforms) == 1


@pytest.mark.parametrize("kappa", [0.0, 0.1, 0.2, 0.3])
def test_curves_fit_plot(run_js: RunJS, kappa: float) -> None:
    portrait = compute_portrait(run_js, kappa)
    y_lim = run_js("() => Y_LIM")
    for name in ["slipUpper", "slipLower", "lockinUpper", "lockinLower"]:
        assert np.abs(np.array(portrait[name]["points"])[:, 1]).max() < y_lim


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
    assert len(balanced) >= 4
    for cls in ["slip-line", "lockin-line"]:
        np.testing.assert_allclose(arrows(cls, "0.1"), balanced, atol=2)


@pytest.mark.parametrize("zeta", [-1.8, 0.8, 2.2])
def test_trajectory_arrow_moves_smoothly(run_js: RunJS, zeta: float) -> None:
    """The only arrow keeps its distance and does not jump when the starting point moves."""
    arrows = np.array(
        run_js(
            """(zeta) => {
                const portrait = computePortrait(PLL, 0.1);
                const oscillation = computeOscillation(PLL, 0.1);
                return Array.from({ length: 200 }, (_, i) => {
                    const start = [-2 + 0.005 * i, zeta];
                    const pen = render(portrait, oscillation, computeTrajectory(PLL, 0.1, start));
                    const arrows = document.querySelectorAll("#portrait .trajectory.arrow");
                    if (arrows.length !== 3) throw new Error("expected one arrow per period");
                    const { e, f, a, b } = arrows[1].transform.baseVal.consolidate().matrix;
                    return [e - pen.toX(start[0]), f - pen.toY(start[1]), Math.atan2(b, a)];
                });
            }""",
            zeta,
        )
    )
    np.testing.assert_allclose(np.hypot(arrows[:, 0], arrows[:, 1]), 80, atol=0.5)
    steps = np.abs(np.diff(arrows, axis=0))
    assert np.all(steps[:, :2] < 1)  # SVG units, the start moves by 0.36
    assert np.all(steps[:, 2] < np.radians(1))


def test_dragging_starting_point_updates_plot(page: Page) -> None:
    def curves() -> list[str]:
        paths = page.locator("path.trajectory:not(.arrow)")
        return paths.evaluate_all("(paths) => paths.map((path) => path.outerHTML)")

    def handle_center() -> tuple[float, float]:
        box = page.locator("#start > circle").last.bounding_box()
        return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    outcome = page.locator("#outcome text")
    hint = page.locator("#hint")
    x, y = handle_center()
    before = curves()
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.up()  # not moved yet
    assert hint.count() == 1
    assert outcome.count() == 0
    page.mouse.move(x + 8, y - 5)  # grabbed off center
    page.mouse.down()
    page.mouse.move(x + 68, y + 35)
    assert handle_center() == pytest.approx((x + 60, y + 40), abs=1)
    assert hint.count() == 0
    assert outcome.text_content() == "locked in"
    during = curves()  # the mouse button is still down
    assert during != before
    page.mouse.move(x + 68, y - 5000)  # to the slipping region
    assert outcome.text_content() == "slips a lot"

    page.mouse.move(x + 5000, y)  # stays in the plot
    assert handle_center()[0] < page.locator("#plot").bounding_box()["width"] + x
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

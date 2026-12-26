"""Tests of web/index.html: runs the page's own functions in a headless browser and compares
them with the Python models, SciPy and the reference paper."""

from collections.abc import Callable, Iterator
from math import pi, sin
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from playwright.sync_api import Browser, sync_playwright
from scipy.integrate import solve_ivp

from pll_portrait.models import ComparisonSRFPLL

PAGE = Path(__file__).parents[1] / "web" / "index.html"
TIMEOUT_MS = 30_000

SIDES = ["left", "right"]
KAPPAS = [0.0, 0.05, 0.1, 0.15, 0.3]
PHASES = [-2.5, -1.0, 1.0, 2.5]
ZETAS = np.linspace(-3.0, 5.0, 33).tolist()  # covers all branches of G

type RunJS = Callable[..., Any]


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def run_js(browser: Browser) -> Iterator[RunJS]:
    """Calls a JavaScript function in the page, fails if it throws or takes too long."""
    page = browser.new_page()
    page.goto(PAGE.as_uri())

    def run(function: str, argument: Any = None) -> Any:
        # Started from a timer, because page.evaluate() would wait for a frozen page forever
        page.evaluate(
            """([source, argument]) => {
                window.outcome = null;
                setTimeout(() => {
                    try {
                        window.outcome = { value: eval(source)(argument) };
                    } catch (error) {
                        window.outcome = { error: String(error) };
                    }
                });
            }""",
            [function, argument],
        )
        page.wait_for_function("window.outcome", timeout=TIMEOUT_MS)
        outcome = page.evaluate("window.outcome")
        assert "error" not in outcome, outcome["error"]
        return outcome["value"]

    yield run
    page.close()


def python_system(run_js: RunJS, kappa: float, side: str) -> ComparisonSRFPLL:
    """Python comparison system with the same parameters as the page."""
    pll = run_js("() => PLL")
    return ComparisonSRFPLL(
        left_or_right=side,
        unbalance_factor=kappa,
        kp=pll["kp"],
        ki=pll["ki"],
        positive_sequence_amplitude=pll["voltage"],
        frequency=pll["frequency"],
    )


def js_derivatives(
    run_js: RunJS, kappa: float, side: str, states: list[tuple[float, float]]
) -> np.ndarray:
    return np.array(
        run_js(
            """([kappa, side, states]) => {
                const sides = { left: LEFT, right: RIGHT };
                const system = comparisonSystem(coefficients(PLL), kappa, sides[side]);
                return states.map((state) => system(0, state));
            }""",
            [kappa, side, states],
        )
    )


STATES = [(b, z) for b in PHASES for z in ZETAS]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("kappa", KAPPAS)
def test_equations_match_python(run_js: RunJS, kappa: float, side: str) -> None:
    system = python_system(run_js, kappa, side)
    expected = np.array([system(0.0, state) for state in STATES])
    actual = js_derivatives(run_js, kappa, side, STATES)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("language", ["javascript", "python"])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("kappa", KAPPAS)
def test_g_matches_its_definition(
    run_js: RunJS, kappa: float, side: str, language: str
) -> None:
    """G is the extremum of (zeta + F(mu)) / mu over mu, see (18a) and (18b) in the paper."""
    system = python_system(run_js, kappa, side)
    if language == "javascript":
        derivatives = js_derivatives(run_js, kappa, side, STATES)
    else:
        derivatives = np.array([system(0.0, state) for state in STATES])

    mu = np.linspace(1 - kappa, 1 + kappa, 10_001)
    F = 1 - (1 - kappa**2) / mu**2
    sign = 1 if side == "left" else -1
    for (b, z), (db, _) in zip(STATES, derivatives):
        extremum = np.max if sign * sin(b) > 0 else np.min
        G = db + system.C1 * sin(b)
        assert G == pytest.approx(extremum((z + F) / mu), abs=1e-6)


def test_coefficients_match_paper(run_js: RunJS) -> None:
    """Equation (48): the oscillatory case of Fig. 4a-b."""
    coefficients = run_js("() => coefficients(PLL)")
    assert coefficients["C1"] == pytest.approx(0.5, abs=0.005)
    assert coefficients["C2"] == pytest.approx(0.6, abs=0.005)


@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
def test_separatrices_match_scipy(run_js: RunJS, kappa: float) -> None:
    portrait = run_js("(kappa) => computePortrait(PLL, kappa)", kappa)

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
            python_system(run_js, kappa, side),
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


@pytest.mark.parametrize("kappa", [0.05, 0.1, 0.15])
def test_limit_cycle_matches_scipy(run_js: RunJS, kappa: float) -> None:
    portrait = run_js("(kappa) => computePortrait(PLL, kappa)", kappa)
    cycle = np.array(portrait["cycle"])
    solution = solve_ivp(
        python_system(run_js, kappa, "left"),
        t_span=(0.0, 200.0),
        y0=portrait["samples"][0][0],
        rtol=1e-9,
        atol=1e-11,
        max_step=0.05,
    )
    settled = solution.y[:, solution.t > 180.0]
    np.testing.assert_allclose(cycle.min(axis=0), settled.min(axis=1), atol=1e-3)
    np.testing.assert_allclose(cycle.max(axis=0), settled.max(axis=1), atol=1e-3)
    np.testing.assert_allclose(cycle[0], cycle[-1], atol=1e-4)  # it is closed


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


def test_no_limit_cycle_without_unbalance(run_js: RunJS) -> None:
    assert run_js("() => computePortrait(PLL, 0).cycle") is None


@pytest.mark.parametrize("ki", [20, 100, 296, 1000])
@pytest.mark.parametrize("kp", [0.3, 0.785, 2.5])
def test_portrait_never_freezes(run_js: RunJS, kp: float, ki: float) -> None:
    """Computes and draws the portrait for the whole range of the unbalance slider."""
    count = run_js(
        """([kp, ki]) => {
            let count = 0;
            for (let permille = 0; permille <= 300; permille += 2) {
                render(computePortrait({ ...PLL, kp, ki }, permille / 1000));
                if (document.getElementById("plot").innerHTML.includes("NaN")) throw Error(`NaN at ${permille}`);
                count++;
            }
            return count;
        }""",
        [kp, ki],
    )
    assert count == 151

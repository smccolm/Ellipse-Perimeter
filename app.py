from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np
import pandas as pd
import plotly.graph_objects as go


APP_TITLE = "Ellipse Perimeter Engine"
APP_SUBTITLE = "A local lab for calculating an ellipse perimeter with Ω"

DEFAULT_A = 5.0
DEFAULT_B = 3.0
DEFAULT_TERMS = 24
DEFAULT_POINTS = 900
MP_DPS = 80


# ============================================================
# Core math
# ============================================================

def clamp_semiaxes(a: float, b: float) -> Tuple[float, float]:
    a = max(float(a), 0.0)
    b = max(float(b), 0.0)
    if a == 0.0 and b == 0.0:
        a = 1.0
    return a, b


def major_minor(a: float, b: float) -> Tuple[float, float]:
    a, b = clamp_semiaxes(a, b)
    return max(a, b), min(a, b)


def shape_lambda(a: float, b: float) -> float:
    a, b = clamp_semiaxes(a, b)
    denom = a + b
    if denom <= 0:
        return 0.0
    return abs(a - b) / denom


def kappa_from_lambda(lam: float) -> float:
    denom = (1.0 + lam) ** 2
    if denom <= 0.0:
        return 0.0
    return 4.0 * lam / denom


def eccentricity_from_axes(a: float, b: float) -> float:
    A, B = major_minor(a, b)
    if A <= 0:
        return 0.0
    ratio = B / A
    value = max(0.0, 1.0 - ratio * ratio)
    return math.sqrt(value)


def complete_elliptic_e_quad(e: float) -> float:
    mp.mp.dps = MP_DPS
    k = mp.mpf(str(e))

    if abs(float(k)) < 1e-15:
        return float(mp.pi / 2)
    if abs(float(k) - 1.0) < 1e-15:
        return 1.0

    f = lambda theta: mp.sqrt(1 - k * k * mp.sin(theta) ** 2)
    return float(mp.quad(f, [0, mp.pi / 2]))


def omega_reference_original_integral(lam: float) -> float:
    """
    Stable numerical evaluation of the original Omega integral:

        Omega(lambda) = (1 + lambda) int_0^1
            sqrt(1 - kappa(lambda) t) / sqrt(t(1 - t)) dt

    The substitution t = sin(theta)^2 is used for numerical stability.
    This still evaluates the original Omega object, not a third-party
    perimeter shortcut.
    """
    mp.mp.dps = MP_DPS
    lam_mp = mp.mpf(str(lam))
    kap = mp.mpf(str(kappa_from_lambda(lam)))

    if abs(float(lam_mp)) < 1e-15:
        return float(mp.pi)
    if abs(float(lam_mp - 1)) < 1e-15:
        return 4.0

    f = lambda theta: mp.sqrt(1 - kap * mp.sin(theta) ** 2)
    return float(2 * (1 + lam_mp) * mp.quad(f, [0, mp.pi / 2]))


def perimeter_quad_reference(a: float, b: float, points: int) -> float:
    A, B = major_minor(a, b)
    points = max(int(points), 200)
    theta = np.linspace(0.0, 2.0 * np.pi, points + 1)
    speed = np.sqrt((A * np.sin(theta)) ** 2 + (B * np.cos(theta)) ** 2)
    return float(np.trapezoid(speed, theta))


def ramanujan_1(a: float, b: float) -> float:
    A, B = major_minor(a, b)
    return math.pi * (3.0 * (A + B) - math.sqrt((3.0 * A + B) * (A + 3.0 * B)))


def ramanujan_2(a: float, b: float) -> float:
    A, B = major_minor(a, b)
    if A + B == 0:
        return 0.0
    h = ((A - B) / (A + B)) ** 2
    return math.pi * (A + B) * (1.0 + (3.0 * h) / (10.0 + math.sqrt(4.0 - 3.0 * h)))


def perimeter_bounds(a: float, b: float) -> Tuple[float, float]:
    A, _ = major_minor(a, b)
    return 4.0 * A, 2.0 * math.pi * A


def elliptic_e_series_rows(e: float, n_terms: int) -> Tuple[mp.mpf, List[Dict[str, float]]]:
    """
    Sum S_N(e) = sum c_n e^(2n).

    c_n = w_n^2 / (1 - 2n)
    w_0 = 1
    w_(n+1) = ((2n + 1)/(2n + 2)) w_n
    """
    mp.mp.dps = MP_DPS
    n_terms = max(int(n_terms), 1)
    e_mp = mp.mpf(str(e))
    e2 = e_mp * e_mp

    w = mp.mpf(1)
    e_power = mp.mpf(1)
    partial = mp.mpf(0)
    rows: List[Dict[str, float]] = []

    for n in range(n_terms):
        c = (w * w) / mp.mpf(1 - 2 * n)
        term = c * e_power
        partial += term

        rows.append(
            {
                "n": n,
                "wallis_w_n": float(w),
                "c_n": float(c),
                "e_power_2n": float(e_power),
                "series_term": float(term),
                "partial_sum_S_N": float(partial),
                "E_partial": float((mp.pi / 2) * partial),
            }
        )

        w *= mp.mpf(2 * n + 1) / mp.mpf(2 * n + 2)
        e_power *= e2

    return partial, rows


def omega_series_rows(a: float, b: float, n_terms: int) -> Tuple[float, float, float, float, pd.DataFrame]:
    """
    Returns:
        omega_partial
        perimeter_partial
        complete_e_partial
        eccentricity
        rows
    """
    a, b = clamp_semiaxes(a, b)
    A, _ = major_minor(a, b)
    lam = shape_lambda(a, b)
    e = eccentricity_from_axes(a, b)

    partial_s, rows = elliptic_e_series_rows(e, n_terms)

    omega_partial = mp.pi * (1 + mp.mpf(str(lam))) * partial_s
    complete_e_partial = (mp.pi / 2) * partial_s
    perimeter_partial = mp.mpf(str(a + b)) * omega_partial

    df = pd.DataFrame(rows)
    df["omega_partial"] = [float(mp.pi * (1 + mp.mpf(str(lam))) * mp.mpf(str(x))) for x in df["partial_sum_S_N"]]
    df["partial_perimeter"] = [float(mp.mpf(str(a + b)) * mp.mpf(str(x))) for x in df["omega_partial"]]
    df["equivalent_4AE_partial"] = [float(4 * mp.mpf(str(A)) * mp.mpf(str(x))) for x in df["E_partial"]]

    return float(omega_partial), float(perimeter_partial), float(complete_e_partial), e, df


def sqrt_binomial_partial_for_integrand(e: float, theta: np.ndarray, n_terms: int) -> np.ndarray:
    """
    Partial series for sqrt(1 - e^2 sin(theta)^2), before integration.
    Uses sqrt(1-x) coefficients:
        1, -1/2, -1/8, -1/16, ...
    """
    x = (e * e) * (np.sin(theta) ** 2)
    total = np.zeros_like(theta)
    power = np.ones_like(theta)
    w = 1.0

    for n in range(max(1, int(n_terms))):
        sqrt_coeff = w / (1.0 - 2.0 * n)
        total += sqrt_coeff * power

        if n + 1 < n_terms:
            w *= (2.0 * n + 1.0) / (2.0 * n + 2.0)
            power *= x

    return total


# ============================================================
# Formatting helpers
# ============================================================

def format_float(x: float, digits: int = 12) -> str:
    try:
        x = float(x)
    except Exception:
        return "not finite"

    if not math.isfinite(x):
        return "not finite"

    if abs(x) >= 1e6 or (0 < abs(x) < 1e-5):
        return f"{x:.{digits}e}"

    return f"{x:.{digits}g}"


def omega_regime_text(lam: float, omega_ref: float) -> str:
    if abs(lam) < 1e-12:
        return "Circle case: Ω(0) = π."
    if abs(lam - 1.0) < 1e-12:
        return "Endpoint case: Ω(1) = 4."
    return f"Ellipse case: calculating perimeter through Ω(λ). Current Ω(λ) - π = {format_float(omega_ref - math.pi)}."


def pi_status_text(lam: float) -> str:
    if abs(lam) < 1e-12:
        return "circle case: Ω(0) = π"
    if abs(lam - 1.0) < 1e-12:
        return "endpoint case: Ω(1) = 4"
    return "ellipse case: perimeter through Ω(λ)"


def make_summary_markdown(
    a: float,
    b: float,
    n_terms: int,
    points: int,
    show_ref: bool,
    show_ramanujan: bool,
) -> str:
    a, b = clamp_semiaxes(a, b)
    A, B = major_minor(a, b)
    lam = shape_lambda(a, b)
    kap = kappa_from_lambda(lam)
    e = eccentricity_from_axes(a, b)

    omega_n, perimeter_n, complete_e_n, _, _ = omega_series_rows(a, b, n_terms)
    omega_ref = omega_reference_original_integral(lam)
    perimeter_ref = (a + b) * omega_ref
    complete_e_ref = complete_elliptic_e_quad(e)

    lower, upper = perimeter_bounds(a, b)
    quad_ref = perimeter_quad_reference(a, b, points) if show_ref else float("nan")

    omega_error = omega_n - omega_ref
    perimeter_error = perimeter_n - perimeter_ref
    rel_error = abs(perimeter_error) / abs(perimeter_ref) if perimeter_ref else 0.0

    lines = [
        "### Omega-first numeric state",
        "",
        f"> **{omega_regime_text(lam, omega_ref)}**",
        "",
        f"**π status:** `{pi_status_text(lam)}`",
        "",
        "#### Input",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| `a` | `{format_float(a)}` |",
        f"| `b` | `{format_float(b)}` |",
        f"| `A = max(a,b)` | `{format_float(A)}` |",
        f"| `B = min(a,b)` | `{format_float(B)}` |",
        "",
        "#### Omega coordinates",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| `λ = |a-b|/(a+b)` | `{format_float(lam)}` |",
        f"| `κ(λ)` | `{format_float(kap)}` |",
        f"| `e = sqrt(κ)` | `{format_float(e)}` |",
        "",
        "#### Ω state",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| `Ω_N(λ)` | `{format_float(omega_n)}` |",
        f"| exact reference `Ω(λ)` via original Ω integral | `{format_float(omega_ref)}` |",
        f"| `Ω_N(λ) - Ω(λ)` | `{format_float(omega_error)}` |",
        f"| `Ω_N(λ) - π` | `{format_float(omega_n - math.pi)}` |",
        f"| `Ω_N(λ) / π` | `{format_float(omega_n / math.pi)}` |",
        "",
        "#### Perimeter state",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| partial approximation `P_N = (a+b)Ω_N(λ)` | `{format_float(perimeter_n)}` |",
        f"| exact reference `P = (a+b)Ω(λ)` | `{format_float(perimeter_ref)}` |",
        f"| `P_N - P` | `{format_float(perimeter_error)}` |",
        f"| relative error | `{format_float(rel_error)}` |",
        f"| equivalent partial `E_N(e)` | `{format_float(complete_e_n)}` |",
        f"| equivalent reference `E(e)` | `{format_float(complete_e_ref)}` |",
        "",
        "#### Exact proved bounds",
        "",
        f"`{format_float(lower)} ≤ P ≤ {format_float(upper)}`",
    ]

    if show_ref:
        lines.extend(
            [
                "",
                "#### Direct geometric quadrature check",
                "",
                "| Quantity | Value |",
                "|---|---:|",
                f"| quadrature approximation | `{format_float(quad_ref)}` |",
                f"| `P_N - quadrature` | `{format_float(perimeter_n - quad_ref)}` |",
                f"| exact reference `P - quadrature` | `{format_float(perimeter_ref - quad_ref)}` |",
            ]
        )

    if show_ramanujan:
        r1 = ramanujan_1(a, b)
        r2 = ramanujan_2(a, b)
        lines.extend(
            [
                "",
                "#### Approximation comparisons",
                "",
                "| Quantity | Value |",
                "|---|---:|",
                f"| Ramanujan I | `{format_float(r1)}` |",
                f"| Ramanujan II | `{format_float(r2)}` |",
                f"| `P_N - Ramanujan I` | `{format_float(perimeter_n - r1)}` |",
                f"| `P_N - Ramanujan II` | `{format_float(perimeter_n - r2)}` |",
                f"| exact `P - Ramanujan I` | `{format_float(perimeter_ref - r1)}` |",
                f"| exact `P - Ramanujan II` | `{format_float(perimeter_ref - r2)}` |",
            ]
        )

    if e > 0.985:
        lines.extend(
            [
                "",
                "> The eccentricity is very close to `1`. The endpoint is proved, but plain partial sums converge slowly. Increase the term count or compare against the exact Ω integral reference.",
            ]
        )

    return "\n".join(lines)


def make_latex_markdown(a: float, b: float, n_terms: int) -> str:
    a, b = clamp_semiaxes(a, b)
    A, B = major_minor(a, b)
    lam = shape_lambda(a, b)
    kap = kappa_from_lambda(lam)
    e = eccentricity_from_axes(a, b)

    omega_n, perimeter_n, complete_e_n, _, _ = omega_series_rows(a, b, n_terms)
    omega_ref = omega_reference_original_integral(lam)

    a_s = format_float(a)
    b_s = format_float(b)
    A_s = format_float(A)
    B_s = format_float(B)
    lam_s = format_float(lam)
    kap_s = format_float(kap)
    e_s = format_float(e)
    omega_n_s = format_float(omega_n)
    omega_ref_s = format_float(omega_ref)
    perimeter_n_s = format_float(perimeter_n)
    complete_e_n_s = format_float(complete_e_n)
    sum_ab_s = format_float(a + b)
    N = max(int(n_terms), 1)
    last_n = N - 1

    return rf"""
### Dynamic formula panel

#### 1. Major and minor semiaxes

Symbolic:

$$
A=\max(a,b),\qquad B=\min(a,b)
$$

Live substitution:

$$
A=\max({a_s},{b_s})={A_s},\qquad
B=\min({a_s},{b_s})={B_s}
$$

#### 2. Shape parameter

Symbolic:

$$
\lambda=\frac{{|a-b|}}{{a+b}}
$$

Live substitution:

$$
\lambda
=
\frac{{|{a_s}-{b_s}|}}{{{a_s}+{b_s}}}
=
{lam_s}
$$

#### 3. Kappa

Symbolic:

$$
\kappa(\lambda)=\frac{{4\lambda}}{{(1+\lambda)^2}}
$$

Live substitution:

$$
\kappa({lam_s})
=
\frac{{4({lam_s})}}{{(1+{lam_s})^2}}
=
{kap_s}
$$

#### 4. Eccentricity

Symbolic:

$$
e=\sqrt{{\kappa(\lambda)}}=\sqrt{{1-\left(\frac{{B}}{{A}}\right)^2}}
$$

Live substitution:

$$
e
=
\sqrt{{{kap_s}}}
=
\sqrt{{1-\left(\frac{{{B_s}}}{{{A_s}}}\right)^2}}
=
{e_s}
$$

#### 5. Omega, the primary object

Symbolic:

$$
\Omega(\lambda)
=
(1+\lambda)\int_0^1
\frac{{\sqrt{{1-\kappa(\lambda)t}}}}{{\sqrt{{t(1-t)}}}}\,dt
\qquad \text{{where }}0\le t\le 1
$$

Live substitution:

$$
\Omega({lam_s})
=
(1+{lam_s})\int_0^1
\frac{{\sqrt{{1-{kap_s}t}}}}{{\sqrt{{t(1-t)}}}}\,dt
\qquad \text{{where }}0\le t\le 1
$$

Numerical reference:

$$
\Omega({lam_s})={omega_ref_s}
$$

#### 6. Omega partial series

Coefficient formula:

$$
c_n=
\left(
\frac{{(2n)!}}{{\left(2^n n!\right)^2}}
\right)^2
\frac{{1}}{{1-2n}}
$$

Symbolic partial sum:

$$
\Omega_N(\lambda)
=
\pi(1+\lambda)\sum_{{n=0}}^{{N-1}}c_n\kappa(\lambda)^n
$$

Live substitution:

$$
\Omega_{{{N}}}({lam_s})
=
\pi(1+{lam_s})
\sum_{{n=0}}^{{{last_n}}}
c_n({kap_s})^n
=
{omega_n_s}
$$

#### 7. Perimeter from Omega

Symbolic:

$$
P_N(a,b)=(a+b)\Omega_N(\lambda)
$$

Live substitution:

$$
P_N({a_s},{b_s})
=
({a_s}+{b_s})\Omega_{{{N}}}({lam_s})
=
({sum_ab_s})({omega_n_s})
=
{perimeter_n_s}
$$

#### 8. Equivalent complete elliptic translation

This is the bridge form, not the primary object.

Symbolic:

$$
E_N(e)=\frac{{\pi}}{{2}}\sum_{{n=0}}^{{N-1}}c_ne^{{2n}}
$$

Live substitution:

$$
E_{{{N}}}({e_s})
=
\frac{{\pi}}{{2}}
\sum_{{n=0}}^{{{last_n}}}
c_n({e_s})^{{2n}}
=
{complete_e_n_s}
$$

Symbolic perimeter bridge:

$$
P_N(a,b)=4AE_N(e)
$$

Live substitution:

$$
P_N({a_s},{b_s})
=
4({A_s})E_{{{N}}}({e_s})
=
4({A_s})({complete_e_n_s})
=
{perimeter_n_s}
$$

#### Named cases

Circle collapse:

$$
\lambda=0 \Rightarrow \Omega(0)=\pi
$$

Endpoint:

$$
\lambda=1 \Rightarrow \Omega(1)=4
$$
"""

def make_proof_map_markdown() -> str:
    return r"""
### Proof map inside the app

The app uses the same object chain as the formal development.

#### 1. Omega model

$$
\Omega(\lambda)
=
(1+\lambda)\int_0^1
\frac{\sqrt{1-\kappa(\lambda)t}}{\sqrt{t(1-t)}}\,dt
$$

with

$$
\kappa(\lambda)=\frac{4\lambda}{(1+\lambda)^2}.
$$

#### 2. Perimeter identity

$$
P(a,b)=(a+b)\Omega(\lambda)
$$

where

$$
\lambda=\frac{|a-b|}{a+b}.
$$

#### 3. Major/minor translation

Let

$$
A=\max(a,b),\qquad B=\min(a,b).
$$

Then

$$
e=\sqrt{1-\left(\frac{B}{A}\right)^2}
$$

and

$$
\kappa(\lambda)=e^2.
$$

#### 4. Series engine

The coefficient recurrence is

$$
w_0=1,\qquad
w_{n+1}=\frac{2n+1}{2n+2}w_n
$$

and

$$
c_n=w_n^2\frac{1}{1-2n}.
$$

The app computes

$$
\Omega_N(\lambda)=\pi(1+\lambda)\sum_{n=0}^{N-1}c_n\kappa(\lambda)^n.
$$

Then

$$
P_N(a,b)=(a+b)\Omega_N(\lambda).
$$

#### 5. Named cases

Circle collapse:

$$
\lambda=0\Rightarrow \Omega(0)=\pi.
$$

Endpoint:

$$
\lambda=1\Rightarrow \Omega(1)=4.
$$

The perimeter is calculated through Ω. The familiar circle value π appears when the semiaxes are equal, but it is only one value in the Ω family.
"""


# ============================================================
# Plotting
# ============================================================
# Keep matplotlib labels plain-text. Gradio 6 may pass plot labels through
# browser-side math rendering, and dollar-delimited plot labels can trigger
# KaTeX parse errors when tabs refresh.


def plot_ellipse(a: float, b: float, show_aux: bool, normalized: bool):
    A, B = major_minor(a, b)
    scale = A if normalized and A > 0 else 1.0

    A_plot = A / scale
    B_plot = B / scale

    theta = np.linspace(0.0, 2.0 * np.pi, 900)
    x = A_plot * np.cos(theta)
    y = B_plot * np.sin(theta)

    # Square figure and square axis window so the auxiliary circle is fully visible.
    fig, ax = plt.subplots(figsize=(7.0, 7.0))
    ax.plot(x, y, linewidth=2.4)
    ax.fill(x, y, alpha=0.08)

    ax.plot([-A_plot, A_plot], [0, 0], linewidth=1.2)
    ax.plot([0, 0], [-B_plot, B_plot], linewidth=1.2)
    ax.scatter([A_plot, -A_plot, 0, 0], [0, 0, B_plot, -B_plot], s=30)

    aux_radius = A_plot

    if show_aux:
        circle_x = aux_radius * np.cos(theta)
        circle_y = aux_radius * np.sin(theta)
        ax.plot(circle_x, circle_y, linestyle=":", linewidth=1.4)

        for t in np.linspace(0.0, 2.0 * np.pi, 13)[:-1]:
            ax.plot([0, A_plot * np.cos(t)], [0, B_plot * np.sin(t)], alpha=0.25, linewidth=0.8)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title("Ellipse geometry")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    view_radius = max(A_plot, B_plot, aux_radius, 1.0)
    pad = view_radius * 0.12
    limit = view_radius + pad
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)

    fig.tight_layout()
    return fig


def plot_integrand(a: float, b: float, n_terms: int, mode: str, show_series_integrand: bool):
    A, _ = major_minor(a, b)
    e = eccentricity_from_axes(a, b)
    theta = np.linspace(0.0, np.pi / 2.0, 900)
    exact = np.sqrt(np.maximum(0.0, 1.0 - e * e * np.sin(theta) ** 2))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    if mode == "Parametric speed":
        ax.plot(theta, A * exact, linewidth=2.2, label="v(θ) = A sqrt(1 - e² sin²θ)")
        ax.set_ylabel("speed")

        if show_series_integrand:
            partial = sqrt_binomial_partial_for_integrand(e, theta, n_terms)
            ax.plot(theta, A * partial, linestyle="--", linewidth=1.8, label="speed series partial")

    elif mode == "Trig integral":
        ax.plot(theta, exact, linewidth=2.2, label="sqrt(1 - e² sin²θ)")
        ax.set_ylabel("integrand")

        if show_series_integrand:
            partial = sqrt_binomial_partial_for_integrand(e, theta, n_terms)
            ax.plot(theta, partial, linestyle="--", linewidth=1.8, label="sqrt series partial")

    else:
        t = np.linspace(1e-5, 1.0 - 1e-5, 900)
        param = np.sqrt(np.maximum(0.0, 1.0 - e * e * t)) / np.sqrt(t * (1.0 - t))
        ax.plot(t, param, linewidth=2.2, label="sqrt(1 - e²t) / sqrt(t(1-t))")
        ax.set_xlabel("t")
        ax.set_ylabel("parameter integrand")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        return fig

    ax.set_xlabel("θ")
    ax.grid(True, alpha=0.25)
    ax.set_title("Elliptic integrand")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_convergence(a: float, b: float, n_terms: int, error_log: bool):
    a, b = clamp_semiaxes(a, b)
    n_terms = max(int(n_terms), 1)
    _, _, _, _, df = omega_series_rows(a, b, n_terms)

    omega_ref = omega_reference_original_integral(shape_lambda(a, b))
    perimeter_ref = (a + b) * omega_ref

    x = df["n"].to_numpy() + 1
    y = df["partial_perimeter"].to_numpy()
    err = np.abs(y - perimeter_ref)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    if error_log:
        safe_err = np.maximum(err, 1e-18)
        ax.plot(x, safe_err, marker="o", markersize=3, linewidth=1.5)
        ax.set_yscale("log")
        ax.set_ylabel("absolute error to exact Ω reference")
        ax.set_title("Series convergence error")
    else:
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.5, label="P_N")
        ax.axhline(perimeter_ref, linestyle="--", linewidth=1.4, label="exact reference P = (a+b)Ω")
        ax.set_ylabel("perimeter")
        ax.set_title("Partial perimeter sums")
        ax.legend(loc="best")

    ax.set_xlabel("terms used")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_omega_lab(a: float, b: float, n_terms: int, show_minus_pi: bool, overlay_circle_integrand: bool):
    lam_current = shape_lambda(a, b)
    lam_values = np.linspace(0.0, 1.0, 250)

    omega_refs = np.array([omega_reference_original_integral(float(lam)) for lam in lam_values])

    omega_partials = []
    for lam in lam_values:
        kap = kappa_from_lambda(float(lam))
        e = math.sqrt(max(0.0, kap))
        partial_s, _ = elliptic_e_series_rows(e, n_terms)
        omega_n = float(mp.pi * (1 + mp.mpf(str(lam))) * partial_s)
        omega_partials.append(omega_n)

    omega_partials = np.array(omega_partials)

    y_ref = omega_refs - math.pi if show_minus_pi else omega_refs
    y_part = omega_partials - math.pi if show_minus_pi else omega_partials

    current_ref = omega_reference_original_integral(lam_current)
    current_part, _, _, _, _ = omega_series_rows(a, b, n_terms)

    current_ref_y = current_ref - math.pi if show_minus_pi else current_ref
    current_part_y = current_part - math.pi if show_minus_pi else current_part

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(lam_values, y_ref, linewidth=2.2, label="exact reference Ω(λ)")
    ax.plot(lam_values, y_part, linestyle="--", linewidth=1.8, label=f"partial Ω_N(λ), N={int(n_terms)}")
    ax.scatter([lam_current], [current_ref_y], s=45, label="current exact reference")
    ax.scatter([lam_current], [current_part_y], s=45, marker="x", label="current partial")

    if not show_minus_pi:
        ax.axhline(math.pi, linestyle=":", linewidth=1.2, label="π")
        ax.axhline(4.0, linestyle="-.", linewidth=1.2, label="4")
    else:
        ax.axhline(0.0, linestyle=":", linewidth=1.2, label="Ω - π = 0")

    ax.set_xlabel("λ")
    ax.set_ylabel("Ω - π" if show_minus_pi else "Ω")
    ax.set_title("Omega lab")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_omega_integrand(a: float, b: float, overlay_circle_integrand: bool):
    lam = shape_lambda(a, b)
    kap = kappa_from_lambda(lam)
    t = np.linspace(1e-5, 1.0 - 1e-5, 1100)

    omega_integrand = (1.0 + lam) * np.sqrt(np.maximum(0.0, 1.0 - kap * t)) / np.sqrt(t * (1.0 - t))

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(t, omega_integrand, linewidth=2.2, label="(1+λ) sqrt(1-κt) / sqrt(t(1-t))")

    if overlay_circle_integrand:
        circle = 1.0 / np.sqrt(t * (1.0 - t))
        ax.plot(t, circle, linestyle=":", linewidth=1.5, label="circle case, λ = 0")

    ax.set_title("Original Omega integrand")
    ax.set_xlabel("t")
    ax.set_ylabel("integrand value")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return fig




def plot_omega_surface(surface_resolution: int = 55, surface_terms: int = 120):
    """
    Interactive 3D surface for Omega(lambda(a,b)) over 0 <= a,b <= 25.

    Performance design:
    - This surface is independent of the current slider values, so it is built
      separately from the main update loop.
    - The surface uses the same Omega series, evaluated vectorially over the
      whole grid, instead of recomputing thousands of quadrature integrals.
    - The a=b diagonal is painted as the Omega = pi curve.
    """
    resolution = max(25, min(int(surface_resolution), 80))
    terms = max(40, min(int(surface_terms), 220))

    a_vals = np.linspace(0.0, 25.0, resolution)
    b_vals = np.linspace(0.0, 25.0, resolution)
    A_grid, B_grid = np.meshgrid(a_vals, b_vals)

    denom = A_grid + B_grid
    mask = denom > 0.0

    lam_grid = np.full_like(denom, np.nan, dtype=float)
    lam_grid[mask] = np.abs(A_grid[mask] - B_grid[mask]) / denom[mask]

    kappa_grid = np.zeros_like(lam_grid, dtype=float)
    kappa_grid[mask] = 4.0 * lam_grid[mask] / ((1.0 + lam_grid[mask]) ** 2)

    partial = np.zeros_like(kappa_grid, dtype=float)
    power = np.ones_like(kappa_grid, dtype=float)
    w = 1.0

    for n in range(terms):
        c = (w * w) / (1.0 - 2.0 * n)
        partial += c * power

        if n + 1 < terms:
            w *= (2.0 * n + 1.0) / (2.0 * n + 2.0)
            power *= kappa_grid

    omega_grid = math.pi * (1.0 + lam_grid) * partial
    omega_grid[~mask] = np.nan

    # Exact endpoint correction for the degenerate semiaxis edges.
    omega_grid[np.isclose(lam_grid, 1.0, atol=1e-12, rtol=0.0)] = 4.0

    fig = go.Figure()

    fig.add_trace(
        go.Surface(
            x=A_grid,
            y=B_grid,
            z=omega_grid,
            colorscale="Viridis",
            showscale=True,
            colorbar={"title": "Omega"},
            opacity=0.95,
            name="Omega surface",
            hovertemplate="a=%{x:.2f}<br>b=%{y:.2f}<br>Ω=%{z:.6f}<extra></extra>",
        )
    )

    diag = np.linspace(0.001, 25.0, resolution)
    fig.add_trace(
        go.Scatter3d(
            x=diag,
            y=diag,
            z=np.full_like(diag, math.pi),
            mode="lines",
            line={"width": 10, "color": "crimson"},
            name="a = b, Ω = π",
            hovertemplate="a=%{x:.2f}<br>b=%{y:.2f}<br>Ω=π<extra></extra>",
        )
    )

    edge = np.linspace(0.001, 25.0, resolution)
    fig.add_trace(
        go.Scatter3d(
            x=edge,
            y=np.zeros_like(edge),
            z=np.full_like(edge, 4.0),
            mode="lines",
            line={"width": 7, "color": "orange"},
            name="b = 0, Ω = 4",
            hovertemplate="a=%{x:.2f}<br>b=0.00<br>Ω=4<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=np.zeros_like(edge),
            y=edge,
            z=np.full_like(edge, 4.0),
            mode="lines",
            line={"width": 7, "color": "orange"},
            name="a = 0, Ω = 4",
            hovertemplate="a=0.00<br>b=%{y:.2f}<br>Ω=4<extra></extra>",
        )
    )

    fig.update_layout(
        title="Omega surface over semiaxes",
        autosize=True,
        height=760,
        scene={
            "xaxis_title": "a",
            "yaxis_title": "b",
            "zaxis_title": "Omega",
            "xaxis": {"range": [0, 25]},
            "yaxis": {"range": [0, 25]},
            "zaxis": {"range": [math.pi * 0.98, 4.05]},
            "aspectmode": "cube",
            "camera": {
                "eye": {"x": -1.65, "y": -1.65, "z": 1.15}
            },
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 45},
        legend={"orientation": "h", "y": -0.04},
    )

    return fig


def build_omega_surface_once():
    """Build the Omega surface once, then hide the build button."""
    return plot_omega_surface(), gr.update(visible=False)


# ============================================================
# Data table and export
# ============================================================

def make_terms_dataframe(a: float, b: float, n_terms: int, decimals: int) -> pd.DataFrame:
    a, b = clamp_semiaxes(a, b)
    lam = shape_lambda(a, b)
    omega_ref = omega_reference_original_integral(lam)
    perimeter_ref = (a + b) * omega_ref

    _, _, _, _, df = omega_series_rows(a, b, n_terms)
    df["omega_error_to_exact"] = df["omega_partial"] - omega_ref
    df["perimeter_error_to_exact"] = df["partial_perimeter"] - perimeter_ref

    out = df.copy()
    for col in out.columns:
        if col != "n":
            out[col] = out[col].astype(float).round(int(decimals))

    return out


def export_csv(a: float, b: float, n_terms: int, decimals: int) -> str:
    a, b = clamp_semiaxes(a, b)
    df = make_terms_dataframe(a, b, n_terms, decimals)

    temp_dir = Path(tempfile.gettempdir()) / "ellipse_perimeter_engine_exports"
    temp_dir.mkdir(parents=True, exist_ok=True)

    out = temp_dir / f"ellipse_omega_series_a_{a:g}_b_{b:g}_N_{int(n_terms)}.csv"
    df.to_csv(out, index=False)
    return str(out)


# ============================================================
# Gradio event handlers
# ============================================================

def update_all(
    a: float,
    b: float,
    n_terms: int,
    points: int,
    decimals: int,
    show_ref: bool,
    show_ramanujan: bool,
    show_aux: bool,
    normalized: bool,
    mode: str,
    show_series_integrand: bool,
    error_log: bool,
    omega_minus_pi: bool,
    omega_overlay_circle: bool,
):
    a, b = clamp_semiaxes(a, b)

    summary = make_summary_markdown(a, b, n_terms, points, show_ref, show_ramanujan)
    latex = make_latex_markdown(a, b, n_terms)
    geom_fig = plot_ellipse(a, b, show_aux, normalized)
    integrand_fig = plot_integrand(a, b, n_terms, mode, show_series_integrand)
    convergence_fig = plot_convergence(a, b, n_terms, error_log)
    omega_fig = plot_omega_lab(a, b, n_terms, omega_minus_pi, omega_overlay_circle)
    omega_integrand_fig = plot_omega_integrand(a, b, omega_overlay_circle)
    df = make_terms_dataframe(a, b, n_terms, decimals)
    proof = make_proof_map_markdown()

    return summary, latex, omega_fig, omega_integrand_fig, geom_fig, integrand_fig, convergence_fig, df, proof


def preset_circle(a: float) -> Tuple[float, float]:
    a = max(float(a), 0.1)
    return a, a


def preset_eccentric() -> Tuple[float, float]:
    return 8.0, 1.5


def preset_endpoint() -> Tuple[float, float]:
    return 5.0, 0.0


def preset_omega_pi() -> Tuple[float, float]:
    return 5.0, 5.0


def preset_omega_four() -> Tuple[float, float]:
    return 5.0, 0.0


def swap_axes(a: float, b: float) -> Tuple[float, float]:
    return float(b), float(a)


# ============================================================
# App
# ============================================================

def build_app() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}\n{APP_SUBTITLE}")

        with gr.Row():
            with gr.Column(scale=1, min_width=330):
                gr.Markdown("## Controls")

                a_slider = gr.Slider(0.0, 25.0, value=DEFAULT_A, step=0.05, label="Semiaxis a")
                b_slider = gr.Slider(0.0, 25.0, value=DEFAULT_B, step=0.05, label="Semiaxis b")
                n_terms = gr.Slider(1, 300, value=DEFAULT_TERMS, step=1, label="Series terms N")
                points = gr.Slider(200, 8000, value=DEFAULT_POINTS, step=100, label="Quadrature sample points")
                decimals = gr.Slider(4, 16, value=10, step=1, label="Table decimals")

                show_ref = gr.Checkbox(value=True, label="Show geometric quadrature check")
                show_ramanujan = gr.Checkbox(value=True, label="Show Ramanujan comparisons")
                show_aux = gr.Checkbox(value=True, label="Show auxiliary circle and radial rays")
                normalized = gr.Checkbox(value=False, label="Normalize geometry plot by major semiaxis")
                show_series_integrand = gr.Checkbox(value=True, label="Overlay integrand series partial")
                error_log = gr.Checkbox(value=False, label="Use log error plot")
                omega_minus_pi = gr.Checkbox(value=False, label="Omega plot shows Ω - π")
                omega_overlay_circle = gr.Checkbox(value=True, label="Overlay circle integrand in Ω lab")

                mode = gr.Radio(
                    choices=["Trig integral", "Parametric speed", "Parameter t integral"],
                    value="Trig integral",
                    label="Integrand view",
                )

                with gr.Row():
                    refresh = gr.Button("Recompute", variant="primary")
                    export_btn = gr.Button("Export CSV")

                with gr.Row():
                    circle_btn = gr.Button("Circle")
                    eccentric_btn = gr.Button("Eccentric")
                    endpoint_btn = gr.Button("Endpoint")
                    swap_btn = gr.Button("Swap")

                with gr.Row():
                    omega_pi_btn = gr.Button("Ω = π")
                    omega_four_btn = gr.Button("Ω = 4")

                csv_file = gr.File(label="CSV export")

            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.Tab("Main"):
                        geom_plot = gr.Plot(label="Ellipse geometry")
                        with gr.Row():
                            with gr.Column(scale=1):
                                summary_md = gr.Markdown()
                            with gr.Column(scale=1):
                                latex_md = gr.Markdown()

                    with gr.Tab("Omega Lab"):
                        omega_plot = gr.Plot(label="Omega plot")
                        omega_integrand_plot = gr.Plot(label="Original Omega integrand")

                    with gr.Tab("Omega Surface"):
                        gr.Markdown("The 3D surface is built once on demand. After it appears, drag to rotate, scroll to zoom, and right-drag to pan.")
                        rebuild_surface_btn = gr.Button("Build Omega Surface", variant="primary")
                        omega_surface_plot = gr.Plot(label="Omega surface over a and b")

                    with gr.Tab("Integrand"):
                        integrand_plot = gr.Plot(label="Integrand plot")

                    with gr.Tab("Convergence"):
                        convergence_plot = gr.Plot(label="Convergence plot")

                    with gr.Tab("Coefficients"):
                        terms_df = gr.Dataframe(label="Series terms", interactive=False, wrap=True)

                    with gr.Tab("Proof Map"):
                        proof_md = gr.Markdown()

        inputs = [
            a_slider,
            b_slider,
            n_terms,
            points,
            decimals,
            show_ref,
            show_ramanujan,
            show_aux,
            normalized,
            mode,
            show_series_integrand,
            error_log,
            omega_minus_pi,
            omega_overlay_circle,
        ]

        outputs = [
            summary_md,
            latex_md,
            omega_plot,
            omega_integrand_plot,
            geom_plot,
            integrand_plot,
            convergence_plot,
            terms_df,
            proof_md,
        ]

        for item in inputs:
            item.change(update_all, inputs=inputs, outputs=outputs)

        refresh.click(update_all, inputs=inputs, outputs=outputs)
        export_btn.click(export_csv, inputs=[a_slider, b_slider, n_terms, decimals], outputs=csv_file)

        circle_btn.click(preset_circle, inputs=[a_slider], outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )
        eccentric_btn.click(preset_eccentric, inputs=None, outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )
        endpoint_btn.click(preset_endpoint, inputs=None, outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )
        swap_btn.click(swap_axes, inputs=[a_slider, b_slider], outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )
        omega_pi_btn.click(preset_omega_pi, inputs=None, outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )
        omega_four_btn.click(preset_omega_four, inputs=None, outputs=[a_slider, b_slider]).then(
            update_all, inputs=inputs, outputs=outputs
        )

        demo.load(update_all, inputs=inputs, outputs=outputs)
        rebuild_surface_btn.click(build_omega_surface_once, inputs=None, outputs=[omega_surface_plot, rebuild_surface_btn])

    return demo


if __name__ == "__main__":
    css = """
    .metric-box {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 12px;
    }
    .mono {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    """

    app = build_app()
    app.queue(default_concurrency_limit=8)
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True,
        theme=gr.themes.Soft(),
        css=css,
    )

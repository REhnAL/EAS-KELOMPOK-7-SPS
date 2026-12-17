"""
EAS SPS 2026/2027
Bonus 5.2 - EMA Time Constant Analysis
Requirement B.1
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

ALPHAS = [0.001, 0.01, 0.1]

for folder in [RESULTS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)


# 1. EMA TIME CONSTANT

def ema_tau(alpha, Ts=1.0):

    assert 0 < alpha < 1
    assert Ts > 0

    return -Ts / np.log1p(-alpha)


# 2. CUSTOM EMA FILTER

def ema_filter(x, alpha, initial=0.0):

    x = np.asarray(x, dtype=np.float64)

    y = np.zeros_like(x)

    previous = float(initial)

    for k in range(len(x)):

        previous = (
            (1-alpha)*previous
            + alpha*x[k]
        )

        y[k] = previous

    return y


def ema_resistance(r, alpha):

    r = np.asarray(r, dtype=np.float64)

    difference = np.diff(
        r,
        prepend=r[0]
    )

    return ema_filter(
        difference,
        alpha
    )


# 3. ANALYTICAL STEP RESPONSE

def analytic_step(alpha, n_samples):

    k = np.arange(
        1, n_samples+1
    )

    return 1-(1-alpha)**k


# 4. FREQUENCY RESPONSE

def frequency_response(alpha, frequency):

    omega = 2*np.pi*frequency

    H = alpha / (
        1-(1-alpha)*np.exp(-1j*omega)
    )

    return H


def cutoff_frequency(alpha):

    # Exact digital -3 dB frequency.
    # Unit: cycles per sample.

    cosine = (
        1-alpha**2/(2*(1-alpha))
    )

    omega = np.arccos(
        np.clip(cosine, -1, 1)
    )

    return omega/(2*np.pi)


# 5. VALIDATE CUSTOM IMPLEMENTATION

def validate_ema(alpha):

    n = 12000

    x = np.ones(n)

    calculated = ema_filter(x, alpha)

    theoretical = analytic_step(alpha, n)

    maximum_error = float(
        np.max(
            np.abs(
                calculated-theoretical
            )
        )
    )

    tau = ema_tau(alpha)

    reconstructed_pole = np.exp(
        -1/tau
    )

    pole_error = float(
        abs(
            reconstructed_pole
            - (1-alpha)
        )
    )

    dc_gain = float(
        abs(
            frequency_response(alpha, 0.0)
        )
    )

    fc = cutoff_frequency(alpha)

    cutoff_gain = float(
        abs(
            frequency_response(alpha, fc)
        )
    )

    assert maximum_error < 1e-10
    assert pole_error < 1e-12
    assert abs(dc_gain-1) < 1e-10

    assert abs(
        cutoff_gain-1/np.sqrt(2)
    ) < 1e-8

    assert 0 < (1-alpha) < 1

    print(f"\n[Alpha = {alpha}]")
    print("Tau / Ts:", tau)
    print("Pole:", 1-alpha)
    print("Step response error:", maximum_error)
    print("Pole reconstruction error:", pole_error)
    print("DC gain:", dc_gain)
    print("Cutoff gain:", cutoff_gain)
    print("EMA validation: PASS")

    return {
        "step_response_max_error": maximum_error,
        "pole_reconstruction_error": pole_error,
        "dc_gain": dc_gain,
        "cutoff_gain": cutoff_gain
    }


# 6. TIME CONSTANT TABLE

def calculate_table():

    records = []

    for alpha in ALPHAS:

        tau = ema_tau(alpha)

        n63 = int(
            np.ceil(
                -1/np.log1p(-alpha)
            )
        )

        n95 = int(
            np.ceil(
                np.log(0.05)
                / np.log1p(-alpha)
            )
        )

        n99 = int(
            np.ceil(
                np.log(0.01)
                / np.log1p(-alpha)
            )
        )

        fc = cutoff_frequency(alpha)

        records.append({
            "alpha": alpha,
            "pole": 1-alpha,
            "tau_over_Ts": tau,
            "samples_63_percent": n63,
            "samples_95_percent": n95,
            "samples_99_percent": n99,
            "cutoff_cycles_per_sample": fc
        })

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS / "bonus_ema_time_constants.csv",
        index=False
    )

    return table


# 7. FIGURE HELPER

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


# 8. STEP RESPONSE FIGURES

def plot_step_response():

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 8)
    )

    for ax, n in zip(
        axes,
        [150, 5000]
    ):

        x = np.ones(n)

        k = np.arange(1, n+1)

        ax.plot(
            k, x,
            "--",
            color="black",
            label="Unit step input"
        )

        for alpha in ALPHAS:

            y = ema_filter(x, alpha)

            ax.plot(
                k, y,
                label=f"alpha={alpha}"
            )

        ax.axhline(
            1-np.exp(-1),
            color="gray",
            linestyle=":"
        )

        ax.set_ylabel("EMA output")
        ax.set_xlabel("Sample interval")
        ax.set_title(f"First {n} samples")
        ax.legend()
        ax.grid(alpha=0.3)

    save_figure(
        fig,
        "bonus_ema_step_response.png"
    )


# 9. FREQUENCY RESPONSE FIGURES

def plot_frequency_response():

    frequency = np.geomspace(
        1e-6,
        0.5,
        4000
    )

    fig, axes = plt.subplots(
        2, 1,
        figsize=(11, 8),
        sharex=True
    )

    for alpha in ALPHAS:

        H = frequency_response(
            alpha, frequency
        )

        magnitude = (
            20*np.log10(
                np.maximum(
                    abs(H),
                    1e-15
                )
            )
        )

        phase = np.degrees(
            np.angle(H)
        )

        axes[0].semilogx(
            frequency,
            magnitude,
            label=f"alpha={alpha}"
        )

        axes[1].semilogx(
            frequency,
            phase,
            label=f"alpha={alpha}"
        )

        axes[0].axvline(
            cutoff_frequency(alpha),
            linestyle=":",
            alpha=0.5
        )

    axes[0].axhline(
        -3.0102999566,
        color="black",
        linestyle="--",
        label="-3 dB"
    )

    axes[0].set_ylabel("Magnitude (dB)")
    axes[1].set_ylabel("Phase (deg)")

    axes[1].set_xlabel(
        "Frequency (cycles/sample)"
    )

    for ax in axes:

        ax.legend()
        ax.grid(
            alpha=0.3,
            which="both"
        )

    save_figure(
        fig,
        "bonus_ema_frequency_response.png"
    )


# 10. RESPONSE TO RESISTANCE TRANSIENT

def plot_resistance_transient():

    n = 5000

    k = np.arange(n)

    resistance = np.zeros(n)

    mask = (
        (k >= 500)
        & (k < 2500)
    )

    resistance[mask] = (
        1-np.exp(
            -(k[mask]-500)/100
        )
    )

    recovery = k >= 2500

    resistance[recovery] = (
        resistance[2499]
        * np.exp(
            -(k[recovery]-2500)/180
        )
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 9),
        sharex=True
    )

    axes[0].plot(
        k,
        resistance,
        color="black"
    )

    axes[0].set_ylabel("Resistance")
    axes[0].set_title(
        "Synthetic exposure and recovery"
    )

    difference = np.diff(
        resistance,
        prepend=resistance[0]
    )

    axes[1].plot(
        k, difference
    )

    axes[1].set_ylabel("Resistance difference")

    records = []

    for alpha in ALPHAS:

        e = ema_resistance(
            resistance,
            alpha
        )

        axes[2].plot(
            k, e,
            label=f"alpha={alpha}"
        )

        records.append({
            "alpha": alpha,
            "rise_peak": float(e.max()),
            "recovery_minimum": float(e.min()),
            "final_ema": float(e[-1])
        })

    axes[2].axhline(
        0,
        color="black",
        linewidth=0.6
    )

    axes[2].set_ylabel("EMA output")
    axes[2].set_xlabel("Sample interval")
    axes[2].legend()

    for ax in axes:
        ax.grid(alpha=0.3)

    save_figure(
        fig,
        "bonus_ema_resistance_transient.png"
    )

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS / "bonus_ema_synthetic_peaks.csv",
        index=False
    )

    return records


# 11. POLE MAP

def plot_poles():

    theta = np.linspace(
        0, 2*np.pi, 500
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5)
    )

    ax = axes[0]

    ax.plot(
        np.cos(theta),
        np.sin(theta),
        "--",
        color="gray",
        label="Unit circle"
    )

    for alpha in ALPHAS:

        ax.scatter(
            1-alpha, 0,
            marker="x",
            s=90,
            label=f"alpha={alpha}"
        )

    ax.axhline(0, color="gray", linewidth=0.7)
    ax.axvline(0, color="gray", linewidth=0.7)

    ax.set_aspect("equal")
    ax.set_xlabel("Real")
    ax.set_ylabel("Imaginary")
    ax.set_title("Z-domain poles")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]

    for i, alpha in enumerate(ALPHAS):

        ax.scatter(
            1-alpha, i,
            marker="x",
            s=100
        )

        ax.text(
            1-alpha,
            i+0.15,
            f"{1-alpha:.3f}",
            ha="center"
        )

    ax.axvline(
        1,
        color="black",
        linestyle="--"
    )

    ax.set_xlim(0.88, 1.01)
    ax.set_ylim(-0.5, 2.5)

    ax.set_yticks(
        [0, 1, 2],
        [str(a) for a in ALPHAS]
    )

    ax.set_xlabel("Real pole location")
    ax.set_ylabel("Alpha")
    ax.set_title("Pole locations: zoomed")
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        "bonus_ema_poles.png"
    )


# 12. MAIN

def main():

    print("="*60)
    print("BONUS 5.2 - EMA TIME CONSTANT ANALYSIS")
    print("="*60)

    validation = {}

    for alpha in ALPHAS:

        validation[str(alpha)] = (
            validate_ema(alpha)
        )

    table = calculate_table()

    print("\n[EMA Time Constants]")

    print(
        table.round(9)
        .to_string(index=False)
    )

    plot_step_response()

    plot_frequency_response()

    synthetic = plot_resistance_transient()

    plot_poles()

    summary = {
        "alphas": ALPHAS,
        "time_constant_formula":
            "-Ts / ln(1-alpha)",
        "transfer_function":
            "alpha/(1-(1-alpha)*z^(-1))",
        "time_constant_unit": "Ts",
        "sampling_interval_verified": False,
        "time_constants":
            table.to_dict(orient="records"),
        "validation": validation,
        "synthetic_transient": synthetic,
        "fastest_ema_alpha": 0.1,
        "strongest_smoothing_alpha": 0.001,
        "all_poles_inside_unit_circle": True
    }

    with open(
        RESULTS / "bonus_ema_results.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n"+"="*60)
    print("BONUS EMA VALIDATION RESULTS")
    print("="*60)

    print("Alpha values:", ALPHAS)

    print(
        "Tau/Ts:",
        table["tau_over_Ts"].tolist()
    )

    print("Time constant unit: Ts")
    print("Analytic step response: PASS")
    print("Pole reconstruction: PASS")
    print("DC gain: PASS")
    print("Cutoff response: PASS")
    print("IIR stability: PASS")
    print("Fastest EMA: alpha=0.1")
    print("Strongest smoothing: alpha=0.001")
    print("Saved: bonus_ema_results.json")

    print("\nBONUS 5.2 COMPLETED")


if __name__ == "__main__":
    main()
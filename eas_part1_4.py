
"""
EAS SPS 2026/2027
Part 1.4 - Savitzky-Golay Differentiation

Custom polynomial least-squares derivative.
SciPy is used only for verification.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter
from eas_data import ROOT


# ==========================================
# CONFIGURATION
# ==========================================

CACHE = (
    ROOT / "data" / "cache"
    / "uci322_co_1hz.npz"
)

FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

WINDOWS = [11, 21]

POLYORDER = 3

DT = 1.0

SEED = 2026


# ==========================================
# 1. CUSTOM SAVITZKY-GOLAY COEFFICIENTS
# ==========================================

def sg_coefficients(
    window_length,
    polyorder=3,
    delta=1.0
):

    if window_length % 2 == 0:

        raise ValueError(
            "Window must be odd"
        )

    if polyorder >= window_length:

        raise ValueError(
            "Polynomial order too large"
        )

    if polyorder < 1 or delta <= 0:

        raise ValueError(
            "Invalid polynomial or delta"
        )

    half = window_length // 2

    positions = np.arange(
        -half,
        half + 1,
        dtype=np.float64
    ) * delta

    # Polynomial design matrix
    A = np.vander(
        positions,
        N=polyorder + 1,
        increasing=True
    )

    # Polynomial least-squares solution
    A_pinv = np.linalg.pinv(A)

    # First derivative at the center
    coefficients = A_pinv[1]

    return coefficients


# ==========================================
# 2. CUSTOM SAVITZKY-GOLAY DERIVATIVE
# ==========================================

def savgol_derivative(
    x,
    window_length,
    polyorder=3,
    delta=1.0
):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    if len(x) < window_length:

        raise ValueError(
            "Signal shorter than window"
        )

    if not np.all(np.isfinite(x)):

        raise ValueError(
            "Signal contains NaN or Inf"
        )

    coefficients = sg_coefficients(
        window_length,
        polyorder,
        delta
    )

    half = window_length // 2

    # Mirror boundary handling
    padded = np.pad(
        x,
        (half, half),
        mode="reflect"
    )

    derivative = np.correlate(
        padded,
        coefficients,
        mode="valid"
    )

    return derivative


# ==========================================
# 3. CENTRAL FINITE DIFFERENCE
# ==========================================

def finite_difference(x, dt=1.0):

    x = np.asarray(
        x,
        dtype=np.float64
    )

    derivative = np.empty_like(x)

    derivative[1:-1] = (
        x[2:] - x[:-2]
    ) / (2 * dt)

    derivative[0] = (
        x[1] - x[0]
    ) / dt

    derivative[-1] = (
        x[-1] - x[-2]
    ) / dt

    return derivative


# ==========================================
# 4. METRICS
# ==========================================

def rmse(x, reference):

    return float(
        np.sqrt(
            np.mean(
                (x - reference) ** 2
            )
        )
    )


def roughness(x):

    # Standard deviation of successive
    # derivative differences.
    # Proxy for rapid fluctuations,
    # not a direct ground-truth noise measure.

    return float(
        np.std(
            np.diff(x)
        )
    )


# ==========================================
# 5. SYNTHETIC VERIFICATION
# ==========================================

def synthetic_test():

    print("\n[Synthetic Test]")

    rng = np.random.default_rng(SEED)

    t = np.arange(
        0, 1200, DT
    )

    frequency = 0.02

    clean = np.sin(
        2 * np.pi * frequency * t
    )

    true_derivative = (
        2 * np.pi * frequency
        * np.cos(
            2 * np.pi * frequency * t
        )
    )

    noisy = clean + rng.normal(
        0, 0.05, len(t)
    )

    derivatives = {

        "finite_difference":
            finite_difference(noisy, DT),

        "SG11":
            savgol_derivative(
                noisy, 11, POLYORDER, DT
            ),

        "SG21":
            savgol_derivative(
                noisy, 21, POLYORDER, DT
            )
    }

    metrics = {}

    # Remove boundary region
    edge = 10

    for name, derivative in (
        derivatives.items()
    ):

        error = rmse(
            derivative[edge:-edge],
            true_derivative[edge:-edge]
        )

        metrics[name] = {
            "derivative_rmse": error
        }

        print(
            f"{name} RMSE: {error:.8f}"
        )

    mask = (t >= 100) & (t <= 300)

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    axes[0].plot(
        t[mask],
        noisy[mask],
        alpha=0.5,
        label="Noisy signal"
    )

    axes[0].plot(
        t[mask],
        clean[mask],
        label="Clean signal"
    )

    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        t[mask],
        true_derivative[mask],
        color="black",
        linewidth=2,
        label="True derivative"
    )

    for name, derivative in (
        derivatives.items()
    ):

        axes[1].plot(
            t[mask],
            derivative[mask],
            alpha=0.8,
            label=name
        )

    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Derivative")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        "Synthetic Derivative Verification"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_sg_synthetic.png",
        dpi=300
    )

    plt.close()

    return metrics


# ==========================================
# 6. MAIN EXPERIMENT
# ==========================================

def part1_4():

    print("=" * 60)
    print("PART 1.4 - SAVITZKY-GOLAY")
    print("=" * 60)

    if not CACHE.exists():

        raise FileNotFoundError(CACHE)

    with np.load(CACHE) as data:

        values = data["values"]

        columns = (
            data["columns"].tolist()
        )

        fs = int(data["fs"])

    if fs != 1:

        raise ValueError(
            "Expected 1 Hz cache"
        )

    df = pd.DataFrame(
        values,
        columns=columns
    )

    time = df["time"].to_numpy()

    channels = [
        c for c in df.columns
        if c.startswith("S")
    ]

    conductance = df[
        channels
    ].to_numpy(dtype=np.float64)

    # ======================================
    # 7. CHECK LOGARITHM VALIDITY
    # ======================================

    print("\n[Conductance Quality]")

    invalid = (
        ~np.isfinite(conductance)
        | (conductance <= 0)
    )

    invalid_count = int(
        np.sum(invalid)
    )

    print(
        "Nonpositive or invalid values:",
        invalid_count
    )

    if invalid_count > 0:

        for i, channel in enumerate(
            channels
        ):

            count = int(
                np.sum(invalid[:, i])
            )

            if count > 0:

                print(channel, count)

        raise ValueError(
            "Invalid conductance detected. "
            "Review data before logarithm."
        )

    # y = ln(G), according to physics model
    y = np.log(conductance)

    print("Log transformation: OK")
    print("Samples:", len(time))
    print("Sensors:", len(channels))

    # ======================================
    # 8. ALLOCATE DERIVATIVE ARRAYS
    # ======================================

    derivative_fd = np.empty_like(y)

    derivative_sg11 = np.empty_like(y)

    derivative_sg21 = np.empty_like(y)

    metrics = {}

    # ======================================
    # 9. ANALYZE ALL SENSOR CHANNELS
    # ======================================

    for i, channel in enumerate(channels):

        print(f"\nProcessing {channel}...")

        signal = y[:, i]

        fd = finite_difference(
            signal, DT
        )

        sg11 = savgol_derivative(
            signal, 11, POLYORDER, DT
        )

        sg21 = savgol_derivative(
            signal, 21, POLYORDER, DT
        )

        derivative_fd[:, i] = fd

        derivative_sg11[:, i] = sg11

        derivative_sg21[:, i] = sg21

        # SciPy verification
        ref11 = savgol_filter(
            signal,
            window_length=11,
            polyorder=POLYORDER,
            deriv=1,
            delta=DT,
            mode="mirror"
        )

        ref21 = savgol_filter(
            signal,
            window_length=21,
            polyorder=POLYORDER,
            deriv=1,
            delta=DT,
            mode="mirror"
        )

        error11 = float(
            np.max(
                np.abs(sg11 - ref11)
            )
        )

        error21 = float(
            np.max(
                np.abs(sg21 - ref21)
            )
        )

        # Common interior region
        edge = 10

        rough_fd = roughness(
            fd[edge:-edge]
        )

        rough11 = roughness(
            sg11[edge:-edge]
        )

        rough21 = roughness(
            sg21[edge:-edge]
        )

        reduction11 = 100 * (
            1 - rough11 / max(
                rough_fd, 1e-30
            )
        )

        reduction21 = 100 * (
            1 - rough21 / max(
                rough_fd, 1e-30
            )
        )

        metrics[channel] = {

            "finite_difference_roughness":
                rough_fd,

            "SG11_roughness":
                rough11,

            "SG21_roughness":
                rough21,

            "SG11_roughness_reduction_percent":
                float(reduction11),

            "SG21_roughness_reduction_percent":
                float(reduction21),

            "SG11_scipy_max_error":
                error11,

            "SG21_scipy_max_error":
                error21
        }

        print(
            "Finite difference roughness:",
            f"{rough_fd:.6e}"
        )

        print(
            "SG11 roughness reduction:",
            f"{reduction11:.3f}%"
        )

        print(
            "SG21 roughness reduction:",
            f"{reduction21:.3f}%"
        )

        print(
            "SG11 SciPy error:",
            f"{error11:.6e}"
        )

        print(
            "SG21 SciPy error:",
            f"{error21:.6e}"
        )

    # ======================================
    # 10. REAL SIGNAL COMPARISON
    # ======================================

    index = channels.index("S4")

    mask = (
        (time >= 14000)
        & (time <= 15200)
    )

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10),
        sharex=True
    )

    axes[0].plot(
        time[mask],
        y[mask, index],
        color="black"
    )

    axes[0].set_title(
        "S4 Log Conductance"
    )

    axes[0].set_ylabel("ln(G)")

    axes[1].plot(
        time[mask],
        derivative_fd[mask, index],
        label="Finite difference",
        alpha=0.8
    )

    axes[1].plot(
        time[mask],
        derivative_sg11[mask, index],
        label="SG window 11"
    )

    axes[1].set_ylabel("dy/dt (1/s)")
    axes[1].legend()

    axes[2].plot(
        time[mask],
        derivative_sg11[mask, index],
        label="SG window 11"
    )

    axes[2].plot(
        time[mask],
        derivative_sg21[mask, index],
        label="SG window 21"
    )

    axes[2].set_ylabel("dy/dt (1/s)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()

    for ax in axes:

        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_sg_comparison.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 11. ROUGHNESS COMPARISON
    # ======================================

    position = np.arange(
        len(channels)
    )

    width = 0.35

    reduction11 = [

        metrics[c][
            "SG11_roughness_reduction_percent"
        ]

        for c in channels
    ]

    reduction21 = [

        metrics[c][
            "SG21_roughness_reduction_percent"
        ]

        for c in channels
    ]

    plt.figure(figsize=(12, 6))

    plt.bar(
        position - width / 2,
        reduction11,
        width,
        label="SG window 11"
    )

    plt.bar(
        position + width / 2,
        reduction21,
        width,
        label="SG window 21"
    )

    plt.xticks(position, channels)

    plt.ylabel(
        "Derivative roughness reduction (%)"
    )

    plt.xlabel("Sensor channel")

    plt.title(
        "Savitzky-Golay Roughness Comparison"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_sg_noise.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 12. SYNTHETIC GROUND-TRUTH TEST
    # ======================================

    synthetic_metrics = synthetic_test()

    # ======================================
    # 13. SAVE DERIVATIVE CACHE
    # ======================================

    output = (
        ROOT / "data" / "cache"
        / "uci322_co_derivatives.npz"
    )

    np.savez_compressed(

        output,

        time=time,

        channels=np.asarray(
            channels, dtype=str
        ),

        log_conductance=y,

        derivative_fd=derivative_fd,

        derivative_sg11=derivative_sg11,

        derivative_sg21=derivative_sg21,

        fs=1
    )

    # ======================================
    # 14. SAVE JSON METRICS
    # ======================================

    metrics_path = (
        RESULTS / "part1_metrics.json"
    )

    if metrics_path.exists():

        with open(metrics_path) as file:

            existing = json.load(file)

    else:

        existing = {}

    existing["part1_4"] = {

        "sampling_rate_hz": fs,

        "delta_s": DT,

        "polynomial_order": POLYORDER,

        "window_lengths": WINDOWS,

        "invalid_conductance_count":
            invalid_count,

        "channels": metrics,

        "synthetic_verification":
            synthetic_metrics
    }

    with open(metrics_path, "w") as file:

        json.dump(
            existing,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("DERIVATIVE RESULTS")
    print("=" * 60)

    print(
        "Mean SG11 roughness reduction:",
        f"{np.mean(reduction11):.3f}%"
    )

    print(
        "Mean SG21 roughness reduction:",
        f"{np.mean(reduction21):.3f}%"
    )

    print("Derivative shape:", y.shape)

    print("Saved:", output)

    print("Updated part1_metrics.json")

    print("\nPART 1.4 COMPLETED")


if __name__ == "__main__":

    part1_4()

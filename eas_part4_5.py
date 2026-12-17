
"""
EAS SPS 2026/2027
Part 4.5 - Frequency Domain Validation

Supports configurable physics lambda.
Includes spectral residual diagnostics.
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT
from eas_part4_4 import experiment_name

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FS = 5.0
FB = 0.075

HP_CUTOFF = 0.07
HP_ORDER = 3

EXPOSURE_START = 40.0
EXPOSURE_END = 170.0


# ==========================================
# 1. CUSTOM BUTTERWORTH HIGH-PASS
# ==========================================

def butterworth_highpass(order, cutoff, fs):

    k = np.arange(order)

    poles = np.exp(
        1j * np.pi *
        (2*k + 1 + order) / (2*order)
    )

    warped = (
        2 * fs * np.tan(np.pi * cutoff / fs)
    )

    analog_poles = warped / poles

    digital_poles = (
        (2*fs + analog_poles) /
        (2*fs - analog_poles)
    )

    zeros = np.ones(order)

    a = np.poly(digital_poles).real
    b = np.poly(zeros).real

    powers = (-1.0)**np.arange(order+1)

    b *= (
        np.sum(a * powers) /
        np.sum(b * powers)
    )

    return b / a[0], a / a[0]


# ==========================================
# 2. CUSTOM IIR FILTER
# ==========================================

def iir_filter(b, a, x):

    x = np.asarray(x, dtype=np.float64)

    order = len(a) - 1
    z = np.zeros(order)
    y = np.zeros_like(x)

    for n, value in enumerate(x):

        output = b[0] * value + z[0]

        for i in range(order-1):

            z[i] = (
                z[i+1]
                + b[i+1]*value
                - a[i+1]*output
            )

        z[-1] = (
            b[-1]*value
            - a[-1]*output
        )

        y[n] = output

    return y


# ==========================================
# 3. ZERO-PHASE FILTER
# ==========================================

def zero_phase_filter(b, a, x, pad=300):

    x = np.asarray(x, dtype=np.float64)

    pad = min(pad, len(x)-1)

    left = 2*x[0] - x[1:pad+1][::-1]
    right = 2*x[-1] - x[-pad-1:-1][::-1]

    extended = np.concatenate([
        left,
        x,
        right
    ])

    forward = iir_filter(b, a, extended)

    backward = iir_filter(
        b,
        a,
        forward[::-1]
    )[::-1]

    return backward[pad:-pad]


# ==========================================
# 4. EXACT-FREQUENCY DFT
# ==========================================

def dft_at_frequency(x, fs, frequency):

    x = np.asarray(x, dtype=np.float64)

    x = x - x.mean()

    n = len(x)
    t = np.arange(n) / fs

    window = np.hanning(n)

    kernel = np.exp(
        -2j*np.pi*frequency*t
    )

    coefficient = (
        2*np.sum(x*window*kernel) /
        window.sum()
    )

    return coefficient


def spectrum(x, fs):

    x = np.asarray(x, dtype=np.float64)

    x = x - x.mean()

    window = np.hanning(len(x))

    freq = np.fft.rfftfreq(
        len(x),
        d=1/fs
    )

    amplitude = (
        2*np.abs(np.fft.rfft(x*window)) /
        window.sum()
    )

    amplitude[0] *= 0.5

    if len(x) % 2 == 0:
        amplitude[-1] *= 0.5

    return freq, amplitude


# ==========================================
# 5. THEORETICAL RESPONSE
# ==========================================

def theoretical_response(tau, fb=FB):

    omega = 2*np.pi*fb

    ratio = 1 / np.sqrt(
        1 + (omega*tau)**2
    )

    phase = -np.degrees(
        np.arctan(omega*tau)
    )

    return ratio, phase


# ==========================================
# 6. SYNTHETIC VALIDATION
# ==========================================

def synthetic_test(b, a):

    t = np.arange(0, 300, 1/FS)

    tau = 12.0
    gain = 0.8
    omega = 2*np.pi*FB

    ratio, phase = theoretical_response(tau)

    u = np.sin(omega*t)

    y = (
        gain*ratio *
        np.sin(omega*t + np.radians(phase))
    )

    uh = zero_phase_filter(b, a, u)
    yh = zero_phase_filter(b, a, y)

    mask = (t >= 40) & (t < 240)

    U = dft_at_frequency(uh[mask], FS, FB)
    Y = dft_at_frequency(yh[mask], FS, FB)

    measured = abs(Y) / (gain*abs(U))

    measured_phase = np.degrees(
        np.angle(Y/U)
    )

    ratio_error = abs(measured-ratio)
    phase_error = abs(measured_phase-phase)

    print("\n[Synthetic Frequency Test]")
    print("Theory ratio:", ratio)
    print("Measured ratio:", measured)
    print("Absolute ratio error:", ratio_error)
    print("Theory phase:", phase)
    print("Measured phase:", measured_phase)
    print("Phase error:", phase_error)

    assert ratio_error < 0.005
    assert phase_error < 1.0

    print("FREQUENCY VALIDATION TEST: PASS")

    return {
        "ratio_error": float(ratio_error),
        "phase_error_deg": float(phase_error)
    }


# ==========================================
# 7. FIGURE HELPER
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Saved:", filename)


# ==========================================
# 8. REUSABLE FREQUENCY VALIDATION
# ==========================================

def validate_frequency(
    exp=102,
    tau_min=0.5,
    lambda_phys=0.01
):

    name = experiment_name(
        exp,
        tau_min,
        lambda_phys
    )

    path = RESULTS / f"{name}_predictions.npz"

    print("\nExperiment:", name)
    print("Lambda:", lambda_phys)

    with np.load(path) as f:

        t = f["time"]
        measured = f["reference"]
        predicted = f["prediction"]
        latent = f["latent"]
        tau = f["tau"]
        K = f["K"]

        residual = f["physics_residual"]
        dy_dt = f["dy_dt"]

    assert measured.shape == (1500, 16)
    assert predicted.shape == measured.shape
    assert residual.shape == measured.shape
    assert dy_dt.shape == measured.shape

    assert np.allclose(
        np.diff(t),
        1/FS,
        atol=3e-5
    )

    assert np.all(K > 0)
    assert np.all(tau >= tau_min)

    b, a = butterworth_highpass(
        HP_ORDER,
        HP_CUTOFF,
        FS
    )

    synthetic = synthetic_test(b, a)

    u_hp = zero_phase_filter(b, a, latent)

    measured_hp = np.column_stack([
        zero_phase_filter(b, a, measured[:, i])
        for i in range(16)
    ])

    predicted_hp = np.column_stack([
        zero_phase_filter(b, a, predicted[:, i])
        for i in range(16)
    ])

    residual_hp = np.column_stack([
        zero_phase_filter(b, a, residual[:, i])
        for i in range(16)
    ])

    derivative_hp = np.column_stack([
        zero_phase_filter(b, a, dy_dt[:, i])
        for i in range(16)
    ])

    mask = (
        (t >= EXPOSURE_START) &
        (t < EXPOSURE_END)
    )

    n = int(mask.sum())
    resolution = FS/n

    U = dft_at_frequency(
        u_hp[mask],
        FS,
        FB
    )

    if abs(U) < 1e-6:
        raise RuntimeError(
            "Latent spectral amplitude too small"
        )

    theory, phase_theory = theoretical_response(tau)

    records = []

    omega = 2*np.pi*FB

    for i in range(16):

        Y = dft_at_frequency(
            measured_hp[mask, i],
            FS,
            FB
        )

        Y_hat = dft_at_frequency(
            predicted_hp[mask, i],
            FS,
            FB
        )

        R = dft_at_frequency(
            residual_hp[mask, i],
            FS,
            FB
        )

        D = dft_at_frequency(
            derivative_hp[mask, i],
            FS,
            FB
        )

        ratio_measured = (
            abs(Y) / (K[i]*abs(U))
        )

        ratio_predicted = (
            abs(Y_hat) / (K[i]*abs(U))
        )

        phase_measured = np.degrees(
            np.angle(Y/U)
        )

        phase_predicted = np.degrees(
            np.angle(Y_hat/U)
        )

        phase_error = (
            (
                phase_measured
                - phase_theory[i]
                + 180
            ) % 360
        ) - 180

        relative_error = (
            100 *
            abs(ratio_measured-theory[i]) /
            theory[i]
        )

        # Frequency-domain residual diagnostics.
        #
        # D is the spectral coefficient of
        # the actual autograd derivative.
        #
        # j*omega*Y_hat is its steady-state
        # harmonic approximation.

        spectral_closure = (
            tau[i]*D
            + Y_hat
            - K[i]*U
            - R
        )

        harmonic_defect = (
            tau[i] *
            (D - 1j*omega*Y_hat)
        )

        records.append({

            "sensor": f"S{i+1}",
            "tau_s": tau[i],
            "K": K[i],

            "amplitude_measured": abs(Y),
            "amplitude_predicted": abs(Y_hat),
            "amplitude_latent": abs(U),

            "ratio_measured": ratio_measured,
            "ratio_predicted": ratio_predicted,
            "ratio_theory": theory[i],

            "relative_ratio_error_percent":
                relative_error,

            "phase_measured_deg":
                phase_measured,

            "phase_predicted_deg":
                phase_predicted,

            "phase_theory_deg":
                phase_theory[i],

            "phase_error_deg":
                phase_error,

            "residual_amplitude_fb":
                abs(R),

            "relative_spectral_residual":
                abs(R)/(K[i]*abs(U)),

            "relative_harmonic_defect":
                abs(harmonic_defect)/(K[i]*abs(U)),

            "spectral_closure_error":
                abs(spectral_closure)
        })

    table = pd.DataFrame(records)

    numeric = table.select_dtypes(
        include=np.number
    )

    assert np.isfinite(numeric).all().all()

    table.to_csv(
        RESULTS / f"{name}_frequency.csv",
        index=False
    )

    # ======================================
    # 9. AMPLITUDE RATIO COMPARISON
    # ======================================

    fig, ax = plt.subplots(figsize=(13, 6))

    x = np.arange(16)
    width = 0.25

    ax.bar(
        x-width,
        table["ratio_measured"],
        width,
        label="Measured"
    )

    ax.bar(
        x,
        table["ratio_predicted"],
        width,
        label="PINN response"
    )

    ax.bar(
        x+width,
        table["ratio_theory"],
        width,
        label="First-order theory"
    )

    ax.set_xticks(x, table["sensor"])

    ax.set_ylabel("Normalized amplitude ratio")

    ax.set_title(
        f"Frequency validation: "
        f"fb={FB} Hz, lambda={lambda_phys:g}"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        f"{name}_frequency_ratio.png"
    )

    # ======================================
    # 10. PHASE COMPARISON
    # ======================================

    fig, ax = plt.subplots(figsize=(13, 6))

    for key, label in [
        ("phase_measured_deg", "Measured"),
        ("phase_predicted_deg", "PINN"),
        ("phase_theory_deg", "Theory")
    ]:

        ax.plot(
            table["sensor"],
            table[key],
            marker="o",
            label=label
        )

    ax.set_ylabel("Phase relative to u (degrees)")
    ax.set_title("Phase response comparison")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        f"{name}_frequency_phase.png"
    )

    # ======================================
    # 11. HIGH-PASS SPECTRA
    # ======================================

    fig, axes = plt.subplots(
        4, 1,
        figsize=(11, 10),
        sharex=True
    )

    for ax, i in zip(axes[:3], [0, 6, 8]):

        freq, amp = spectrum(
            measured_hp[mask, i],
            FS
        )

        fp, ap = spectrum(
            predicted_hp[mask, i],
            FS
        )

        ax.plot(
            freq,
            amp,
            label="Measured"
        )

        ax.plot(
            fp,
            ap,
            "--",
            label="PINN"
        )

        ax.axvline(
            FB,
            color="red",
            linestyle=":"
        )

        ax.set_ylabel(f"S{i+1}")
        ax.legend()
        ax.grid(alpha=0.3)

    freq, amp = spectrum(u_hp[mask], FS)

    axes[3].plot(
        freq,
        amp,
        label="Latent input"
    )

    axes[3].axvline(
        FB,
        color="red",
        linestyle=":"
    )

    axes[3].set_ylabel("u amplitude")
    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_xlim(0, 0.5)
    axes[3].legend()
    axes[3].grid(alpha=0.3)

    save_figure(
        fig,
        f"{name}_frequency_spectrum.png"
    )

    # ======================================
    # 12. HIGH-PASS TIME SERIES
    # ======================================

    fig, axes = plt.subplots(
        4, 1,
        figsize=(12, 9),
        sharex=True
    )

    for ax, i in zip(axes[:3], [0, 6, 8]):

        ax.plot(
            t[mask],
            measured_hp[mask, i],
            label="Measured"
        )

        ax.plot(
            t[mask],
            predicted_hp[mask, i],
            "--",
            label="PINN"
        )

        ax.set_ylabel(f"S{i+1}")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[3].plot(
        t[mask],
        u_hp[mask],
        label="High-pass latent input"
    )

    axes[3].set_ylabel("u HP")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend()
    axes[3].grid(alpha=0.3)

    save_figure(
        fig,
        f"{name}_highpass_signals.png"
    )

    # ======================================
    # 13. SPECTRAL RESIDUAL DIAGNOSTICS
    # ======================================

    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, 9)
    )

    axes[0].bar(
        table["sensor"],
        table["relative_spectral_residual"]
    )

    axes[0].set_ylabel("|R| / (K |U|)")
    axes[0].set_title(
        "Relative physics residual at fb"
    )

    axes[1].bar(
        table["sensor"],
        table["relative_harmonic_defect"]
    )

    axes[1].set_ylabel("Relative harmonic defect")
    axes[1].set_title(
        "Derivative versus harmonic approximation"
    )

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        f"{name}_spectral_diagnostics.png"
    )

    # ======================================
    # 14. NUMERICAL SUMMARY
    # ======================================

    ratio_error = (
        table["ratio_measured"]
        - table["ratio_theory"]
    )

    summary = {

        "exp": exp,
        "tau_min_s": tau_min,
        "lambda_phys": float(lambda_phys),

        "tau": tau.tolist(),
        "K": K.tolist(),

        "fb": FB,
        "fs": FS,

        "exposure_window_s": [
            EXPOSURE_START,
            EXPOSURE_END
        ],

        "exposure_samples": n,
        "dft_resolution_hz": resolution,
        "highpass_cutoff_hz": HP_CUTOFF,
        "highpass_order": HP_ORDER,

        "latent_amplitude_fb":
            float(abs(U)),

        "ratio_measured":
            table["ratio_measured"].tolist(),

        "ratio_predicted":
            table["ratio_predicted"].tolist(),

        "ratio_theory":
            table["ratio_theory"].tolist(),

        "phase_measured_deg":
            table["phase_measured_deg"].tolist(),

        "phase_theory_deg":
            table["phase_theory_deg"].tolist(),

        "mean_absolute_ratio_error": float(
            np.mean(np.abs(ratio_error))
        ),

        "ratio_rmse": float(
            np.sqrt(np.mean(ratio_error**2))
        ),

        "mean_relative_ratio_error_percent": float(
            table["relative_ratio_error_percent"].mean()
        ),

        "mean_absolute_phase_error_deg": float(
            table["phase_error_deg"].abs().mean()
        ),

        "sensors_with_ratio_above_one": int(
            (table["ratio_measured"] > 1).sum()
        ),

        "mean_relative_spectral_residual": float(
            table["relative_spectral_residual"].mean()
        ),

        "mean_relative_harmonic_defect": float(
            table["relative_harmonic_defect"].mean()
        ),

        "maximum_spectral_closure_error": float(
            table["spectral_closure_error"].max()
        ),

        "synthetic_test": synthetic
    }

    with open(
        RESULTS / f"{name}_frequency.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n[Frequency Validation Per Sensor]")

    columns = [
        "sensor",
        "tau_s",
        "ratio_measured",
        "ratio_predicted",
        "ratio_theory",
        "relative_ratio_error_percent"
    ]

    print(
        table[columns]
        .round(6)
        .to_string(index=False)
    )

    print("\n[Spectral Diagnostics]")

    columns = [
        "sensor",
        "residual_amplitude_fb",
        "relative_spectral_residual",
        "relative_harmonic_defect",
        "spectral_closure_error"
    ]

    print(
        table[columns]
        .round(8)
        .to_string(index=False)
    )

    return summary, table


# ==========================================
# 15. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp",
        type=int,
        default=102
    )

    parser.add_argument(
        "--tau-min",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--lambda-phys",
        type=float,
        default=0.01
    )

    args = parser.parse_args()

    print("="*60)
    print("PART 4.5 - FREQUENCY VALIDATION")
    print("="*60)

    summary, table = validate_frequency(
        args.exp,
        args.tau_min,
        args.lambda_phys
    )

    print("\n"+"="*60)
    print("P3 FREQUENCY VALIDATION RESULTS")
    print("="*60)

    keys = [
        "exp",
        "lambda_phys",
        "tau_min_s",
        "fb",
        "fs",
        "exposure_window_s",
        "exposure_samples",
        "dft_resolution_hz",
        "latent_amplitude_fb",
        "mean_absolute_ratio_error",
        "ratio_rmse",
        "mean_relative_ratio_error_percent",
        "mean_absolute_phase_error_deg",
        "sensors_with_ratio_above_one",
        "mean_relative_spectral_residual",
        "mean_relative_harmonic_defect",
        "maximum_spectral_closure_error"
    ]

    for key in keys:
        print(f"{key}: {summary[key]}")

    assert len(table) == 16

    print("\nSensors evaluated: 16/16")
    print("Synthetic frequency test: PASS")
    print("Custom high-pass filter: YES")
    print("Exact-frequency DFT: YES")
    print("Spectral diagnostics: INCLUDED")
    print("Neural network retrained: NO")

    print("\nPART 4.5 COMPLETED")


if __name__ == "__main__":
    main()

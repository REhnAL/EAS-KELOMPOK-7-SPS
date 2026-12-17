
"""
EAS SPS 2026/2027
Part 1.6 - UCI 308 Signal Processing

Custom Butterworth design, IIR filtering,
zero-phase filtering, DFT and feature extraction.

SciPy is used only for verification.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, filtfilt, medfilt

from eas_data import ROOT, load_308, get_308_sample


# ==========================================
# CONFIGURATION
# ==========================================

FS = 25.0

ORDER = 3

FC_LOW = 0.01
FC_HIGH = 0.07

MEDIAN_WINDOW = 3

DFT_START = 40
DFT_END = 170

N_CYCLES = 13

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


# ==========================================
# 1. CUSTOM MEDIAN FILTER
# ==========================================

def median_filter_custom(x, kernel=3):

    x = np.asarray(x, dtype=np.float64)

    if kernel % 2 == 0:
        raise ValueError("Kernel must be odd")

    half = kernel // 2

    padded = np.pad(
        x,
        (half, half),
        mode="constant"
    )

    windows = sliding_window_view(
        padded,
        kernel
    )

    return np.median(
        windows,
        axis=-1
    )


# ==========================================
# 2. CUSTOM BUTTERWORTH FILTER DESIGN
# ==========================================

def butterworth_custom(
    order,
    cutoff,
    fs,
    btype="low"
):

    if not 0 < cutoff < fs / 2:
        raise ValueError("Invalid cutoff")

    k = np.arange(order)

    # Analog Butterworth prototype poles

    poles = np.exp(
        1j * np.pi
        * (2 * k + order + 1)
        / (2 * order)
    )

    # Prewarping

    omega = (
        2 * fs
        * np.tan(np.pi * cutoff / fs)
    )

    if btype == "low":

        analog_poles = omega * poles

        digital_zeros = -np.ones(order)

    elif btype == "high":

        analog_poles = omega / poles

        digital_zeros = np.ones(order)

    else:

        raise ValueError(
            "Use low or high"
        )

    # Bilinear transformation

    digital_poles = (
        (2 * fs + analog_poles)
        / (2 * fs - analog_poles)
    )

    b = np.real_if_close(
        np.poly(digital_zeros)
    ).astype(np.float64)

    a = np.real_if_close(
        np.poly(digital_poles)
    ).astype(np.float64)

    if btype == "low":

        # Normalize at DC

        b *= np.sum(a) / np.sum(b)

    else:

        # Normalize at Nyquist

        signs = (-1.0) ** np.arange(
            len(a)
        )

        b *= (
            np.sum(a * signs)
            / np.sum(b * signs)
        )

    return b / a[0], a / a[0]


# ==========================================
# 3. CUSTOM IIR INITIAL CONDITIONS
# ==========================================

def steady_state_zi(b, a):

    b = np.asarray(b, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)

    n = max(len(a), len(b))

    b = np.pad(
        b, (0, n - len(b))
    )

    a = np.pad(
        a, (0, n - len(a))
    )

    A = np.zeros((n - 1, n - 1))

    A[:, 0] = -a[1:]

    if n > 2:

        A[:-1, 1:] = np.eye(n - 2)

    B = b[1:] - a[1:] * b[0]

    zi = np.linalg.solve(
        np.eye(n - 1) - A,
        B
    )

    return zi


# ==========================================
# 4. CUSTOM IIR FILTER
# ==========================================

def iir_filter_custom(x, b, a, zi=None):

    x = np.asarray(x, dtype=np.float64)

    n = max(len(a), len(b))

    b = np.pad(
        b, (0, n - len(b))
    )

    a = np.pad(
        a, (0, n - len(a))
    )

    if zi is None:

        state = np.zeros(n - 1)

    else:

        state = np.asarray(
            zi, dtype=np.float64
        ).copy()

    y = np.empty_like(x)

    # Direct Form II Transposed

    for i, value in enumerate(x):

        output = (
            b[0] * value + state[0]
        )

        y[i] = output

        for j in range(n - 2):

            state[j] = (
                state[j + 1]
                + b[j + 1] * value
                - a[j + 1] * output
            )

        state[-1] = (
            b[-1] * value
            - a[-1] * output
        )

    return y


# ==========================================
# 5. CUSTOM ZERO-PHASE FILTER
# ==========================================

def filtfilt_custom(
    x, b, a, padlen=1500
):

    x = np.asarray(x, dtype=np.float64)

    if len(x) <= padlen:

        raise ValueError(
            "Signal too short for padding"
        )

    # Odd extension

    left = (
        2 * x[0]
        - x[1:padlen + 1][::-1]
    )

    right = (
        2 * x[-1]
        - x[-padlen - 1:-1][::-1]
    )

    padded = np.concatenate([
        left,
        x,
        right
    ])

    zi = steady_state_zi(b, a)

    # Forward filtering

    forward = iir_filter_custom(
        padded,
        b,
        a,
        zi=zi * padded[0]
    )

    # Backward filtering

    backward = iir_filter_custom(
        forward[::-1],
        b,
        a,
        zi=zi * forward[-1]
    )[::-1]

    return backward[padlen:-padlen]


# ==========================================
# 6. FILTER FREQUENCY RESPONSE
# ==========================================

def frequency_response(b, a):

    f = np.linspace(
        0, FS / 2, 100001
    )

    omega = 2 * np.pi * f / FS

    numerator = np.sum(

        b[None, :]
        * np.exp(
            -1j * omega[:, None]
            * np.arange(len(b))
        ),

        axis=1
    )

    denominator = np.sum(

        a[None, :]
        * np.exp(
            -1j * omega[:, None]
            * np.arange(len(a))
        ),

        axis=1
    )

    H = numerator / denominator

    return f, H


# ==========================================
# 7. CUSTOM DFT ANALYSIS
# ==========================================

def dft_spectrum(x, fs):

    x = np.asarray(x, dtype=np.float64)

    n = len(x)

    index = np.arange(n)

    # Linear detrending

    A = np.column_stack([
        np.ones(n),
        index
    ])

    coefficients = np.linalg.lstsq(
        A, x, rcond=None
    )[0]

    detrended = x - A @ coefficients

    # Periodic Hann window

    window = (
        0.5
        - 0.5 * np.cos(
            2 * np.pi * index / n
        )
    )

    spectrum = np.fft.rfft(
        detrended * window
    )

    amplitude = (
        2 * np.abs(spectrum)
        / np.sum(window)
    )

    frequencies = np.fft.rfftfreq(
        n,
        d=1 / fs
    )

    return frequencies, amplitude


def detect_peak(f, amplitude, lo, hi):

    indices = np.where(
        (f >= lo) & (f <= hi)
    )[0]

    if len(indices) == 0:

        raise ValueError(
            "Empty frequency band"
        )

    k = indices[
        np.argmax(amplitude[indices])
    ]

    return float(f[k]), float(amplitude[k])


# ==========================================
# 8. SELECT EXPERIMENT
# ==========================================

def select_experiment(features):

    # Prefer an ethanol-only 1% sample,
    # following the module's example.

    candidates = features[
        np.isclose(
            features["ace_conc"], 0
        )
        & np.isclose(
            features["eth_conc"], 1
        )
    ]

    if candidates.empty:

        candidates = features[
            (features["ace_conc"] > 0)
            | (features["eth_conc"] > 0)
        ]

    if candidates.empty:

        raise RuntimeError(
            "No gas exposure sample"
        )

    return candidates.iloc[0]


# ==========================================
# 9. FEATURE RECONSTRUCTION
# ==========================================

def reconstruct_features(
    time,
    low,
    high,
    fb,
    start=0.0
):

    period = 1.0 / fb

    alf = np.zeros((16, N_CYCLES))
    ahf = np.zeros((16, N_CYCLES))

    boundaries = []

    for cycle in range(N_CYCLES):

        t0 = start + cycle * period
        t1 = t0 + period

        mask = (
            (time >= t0)
            & (time < t1)
        )

        if not np.any(mask):

            raise RuntimeError(
                "Empty respiration cycle"
            )

        low_segment = low[:, mask]
        high_segment = high[:, mask]

        # Reconstructed low-frequency
        # feature: LF magnitude at end
        # of each estimated cycle.
        #
        # Reconstructed high-frequency
        # feature: oscillation amplitude
        # using half peak-to-peak.

        alf[:, cycle] = (
            low_segment[:, -1]
        )

        ahf[:, cycle] = (
            np.max(high_segment, axis=1)
            - np.min(high_segment, axis=1)
        ) / 2.0

        boundaries.append([
            float(t0),
            float(t1)
        ])

    return alf, ahf, boundaries


def reference_features(row):

    alf = np.zeros((16, N_CYCLES))
    ahf = np.zeros((16, N_CYCLES))

    for sensor in range(16):

        for cycle in range(N_CYCLES):

            alf[sensor, cycle] = row[
                f"S{sensor + 1}"
                f"_r{cycle + 1}_Alf"
            ]

            ahf[sensor, cycle] = row[
                f"S{sensor + 1}"
                f"_r{cycle + 1}_Ahf"
            ]

    return alf, ahf


def comparison_metrics(
    estimated,
    reference
):

    x = estimated.ravel()
    y = reference.ravel()

    error = x - y

    denominator = np.sum(
        (y - np.mean(y)) ** 2
    )

    if np.std(x) > 0 and np.std(y) > 0:

        correlation = float(
            np.corrcoef(x, y)[0, 1]
        )

    else:

        correlation = None

    return {

        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),

        "mae": float(
            np.mean(np.abs(error))
        ),

        "max_absolute_error": float(
            np.max(np.abs(error))
        ),

        "r2": float(
            1 - np.sum(error ** 2)
            / denominator
        ) if denominator > 0 else None,

        "correlation": correlation
    }


# ==========================================
# 10. MAIN EXPERIMENT
# ==========================================

def part1_6():

    print("=" * 60)
    print("PART 1.6 - UCI 308 ANALYSIS")
    print("=" * 60)

    raw, features = load_308()

    row = select_experiment(features)

    exp = row["exp"]

    time, signals = get_308_sample(
        raw, exp
    )

    signals = signals.astype(
        np.float64
    )

    print("\n[Selected Experiment]")

    print("Experiment:", exp)
    print("Label:", row["lab"])
    print("Acetone:", row["ace_conc"])
    print("Ethanol:", row["eth_conc"])
    print("Signal shape:", signals.shape)
    print("Sampling rate:", FS)

    # ======================================
    # 11. MEDIAN FILTER
    # ======================================

    cleaned = np.empty_like(signals)

    median_errors = []

    for i in range(16):

        cleaned[i] = median_filter_custom(
            signals[i],
            MEDIAN_WINDOW
        )

        ref = medfilt(
            signals[i],
            MEDIAN_WINDOW
        )

        median_errors.append(
            float(
                np.max(
                    np.abs(cleaned[i] - ref)
                )
            )
        )

    print(
        "\nMedian filter max error:",
        max(median_errors)
    )

    # ======================================
    # 12. DFT AND HARMONICS
    # ======================================

    mask = (
        (time >= DFT_START)
        & (time < DFT_END)
    )

    spectra = []

    for i in range(16):

        f, amplitude = dft_spectrum(
            cleaned[i, mask],
            FS
        )

        # Normalize each sensor before
        # averaging their spectra.

        spectra.append(
            amplitude
            / max(np.max(amplitude), 1e-15)
        )

    mean_spectrum = np.mean(
        spectra,
        axis=0
    )

    df = FS / np.sum(mask)

    fb, amp = detect_peak(

        f,
        mean_spectrum,
        0.055,
        0.095
    )

    harmonics = []

    print("\n[Frequency Analysis]")

    print(
        "DFT resolution:",
        f"{df:.8f} Hz"
    )

    print(
        "Fundamental frequency:",
        f"{fb:.6f} Hz"
    )

    for order in (1, 2, 3):

        expected = order * fb

        peak, amplitude = detect_peak(

            f,
            mean_spectrum,

            max(df, expected - 2 * df),

            expected + 2 * df
        )

        if order == 1:

            peak = fb
            amplitude = amp

        harmonics.append({

            "harmonic": order,

            "expected_hz": expected,

            "measured_peak_hz": peak,

            "normalized_amplitude":
                amplitude
        })

        print(
            f"Harmonic {order}: "
            f"{peak:.6f} Hz"
        )

    # ======================================
    # 13. BUTTERWORTH DESIGN
    # ======================================

    bl, al = butterworth_custom(
        ORDER, FC_LOW, FS, "low"
    )

    bh, ah = butterworth_custom(
        ORDER, FC_HIGH, FS, "high"
    )

    # SciPy reference only

    bl_ref, al_ref = butter(

        ORDER,
        FC_LOW,

        btype="low",
        fs=FS
    )

    bh_ref, ah_ref = butter(

        ORDER,
        FC_HIGH,

        btype="high",
        fs=FS
    )

    low = np.empty_like(cleaned)
    high = np.empty_like(cleaned)

    padlen = 1500

    filter_errors = []

    print("\n[Butterworth Filtering]")

    for i in range(16):

        low[i] = filtfilt_custom(

            cleaned[i],
            bl,
            al,
            padlen
        )

        high[i] = filtfilt_custom(

            cleaned[i],
            bh,
            ah,
            padlen
        )

        low_ref = filtfilt(

            bl_ref,
            al_ref,
            cleaned[i],

            padtype="odd",
            padlen=padlen
        )

        high_ref = filtfilt(

            bh_ref,
            ah_ref,
            cleaned[i],

            padtype="odd",
            padlen=padlen
        )

        error_low = float(

            np.max(
                np.abs(low[i] - low_ref)
            )
        )

        error_high = float(

            np.max(
                np.abs(high[i] - high_ref)
            )
        )

        filter_errors.append({

            "sensor": i + 1,

            "low_max_error": error_low,

            "high_max_error": error_high
        })

        print(

            f"S{i + 1}: "
            f"LP error={error_low:.3e}, "
            f"HP error={error_high:.3e}"
        )

    # ======================================
    # 14. RECONSTRUCT 13-CYCLE FEATURES
    # ======================================

    # Approximate cycle timing.
    # The original acquisition cycle
    # markers are not available here.

    cycle_start = 0.0

    alf, ahf, boundaries = (
        reconstruct_features(

            time,
            low,
            high,
            fb,

            start=cycle_start
        )
    )

    alf_ref, ahf_ref = reference_features(
        row
    )

    alf_metrics = comparison_metrics(
        alf,
        alf_ref
    )

    ahf_metrics = comparison_metrics(
        ahf,
        ahf_ref
    )

    print("\n[Feature Reconstruction]")

    print("Alf shape:", alf.shape)
    print("Ahf shape:", ahf.shape)

    print("Alf RMSE:", alf_metrics["rmse"])
    print("Ahf RMSE:", ahf_metrics["rmse"])

    print(
        "Alf correlation:",
        alf_metrics["correlation"]
    )

    print(
        "Ahf correlation:",
        ahf_metrics["correlation"]
    )

    # ======================================
    # 15. SAVE FEATURE TABLE
    # ======================================

    records = []

    for i in range(16):

        for j in range(N_CYCLES):

            records.append({

                "sensor": f"S{i + 1}",

                "cycle": j + 1,

                "cycle_start_s":
                    boundaries[j][0],

                "cycle_end_s":
                    boundaries[j][1],

                "Alf_reconstructed":
                    alf[i, j],

                "Alf_reference":
                    alf_ref[i, j],

                "Ahf_reconstructed":
                    ahf[i, j],

                "Ahf_reference":
                    ahf_ref[i, j]
            })

    pd.DataFrame(records).to_csv(

        RESULTS / "part1_308_features.csv",

        index=False
    )

    # ======================================
    # 16. FIGURE - RAW SIGNALS
    # ======================================

    plt.figure(figsize=(11, 6))

    for i in range(16):

        plt.plot(

            time,
            signals[i],

            linewidth=0.8,

            label=f"S{i + 1}"
        )

    plt.xlabel("Time (s)")
    plt.ylabel("Delta R / R0")

    plt.title(
        f"UCI 308 - Experiment {exp}"
    )

    plt.legend(
        ncol=4,
        fontsize=8
    )

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(

        FIGURES / "part1_308_raw.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 17. FIGURE - DFT AND HARMONICS
    # ======================================

    plt.figure(figsize=(10, 6))

    plt.semilogy(

        f[1:],

        np.maximum(
            mean_spectrum[1:], 1e-15
        ),

        label="Mean normalized DFT"
    )

    for h in harmonics:

        plt.axvline(

            h["measured_peak_hz"],

            linestyle="--",

            label=(
                f'H{h["harmonic"]}: '
                f'{h["measured_peak_hz"]:.4f} Hz'
            )
        )

    plt.xlim(0, 0.6)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Normalized amplitude")

    plt.title(
        "UCI 308 - Respiration Harmonics"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(

        FIGURES / "part1_308_dft.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 18. FIGURE - BUTTERWORTH RESPONSE
    # ======================================

    fl, Hl = frequency_response(bl, al)
    fh, Hh = frequency_response(bh, ah)

    plt.figure(figsize=(10, 6))

    plt.semilogx(

        fl[1:],

        20 * np.log10(
            np.maximum(
                np.abs(Hl[1:]), 1e-12
            )
        ),

        label="LPF order 3 - 0.01 Hz"
    )

    plt.semilogx(

        fh[1:],

        20 * np.log10(
            np.maximum(
                np.abs(Hh[1:]), 1e-12
            )
        ),

        label="HPF order 3 - 0.07 Hz"
    )

    plt.axhline(

        -3,

        linestyle=":",

        color="black",

        label="-3 dB"
    )

    plt.axvline(
        FC_LOW,
        linestyle="--",
        alpha=0.6
    )

    plt.axvline(
        FC_HIGH,
        linestyle="--",
        alpha=0.6
    )

    plt.xlim(0.001, 5)
    plt.ylim(-100, 5)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")

    plt.title(
        "Custom Butterworth "
        "Single-Pass Frequency Response"
    )

    plt.legend()

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part1_308_butterworth.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 19. FIGURE - SIGNAL DECOMPOSITION
    # ======================================

    sensor = 3

    fig, axes = plt.subplots(

        3, 1,

        figsize=(11, 9),

        sharex=True
    )

    axes[0].plot(

        time,

        cleaned[sensor],

        label="Median-filtered signal"
    )

    axes[1].plot(

        time,

        low[sensor],

        label="Low-frequency component"
    )

    axes[2].plot(

        time,

        high[sensor],

        label="High-frequency component"
    )

    for ax in axes:

        ax.set_ylabel("Delta R / R0")

        ax.legend()
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(
        f"Sensor S{sensor + 1} "
        "Zero-Phase Decomposition"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part1_308_decomposition.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 20. FIGURE - FEATURE COMPARISON
    # ======================================

    cycles = np.arange(
        1, N_CYCLES + 1
    )

    fig, axes = plt.subplots(

        2, 1,

        figsize=(10, 8),

        sharex=True
    )

    axes[0].plot(

        cycles,
        alf[sensor],

        "o-",

        label="Reconstructed Alf"
    )

    axes[0].plot(

        cycles,
        alf_ref[sensor],

        "s--",

        label="Reference Alf"
    )

    axes[1].plot(

        cycles,
        ahf[sensor],

        "o-",

        label="Reconstructed Ahf"
    )

    axes[1].plot(

        cycles,
        ahf_ref[sensor],

        "s--",

        label="Reference Ahf"
    )

    axes[0].set_ylabel("Alf")
    axes[1].set_ylabel("Ahf")

    axes[1].set_xlabel(
        "Respiration cycle"
    )

    axes[1].set_xticks(cycles)

    for ax in axes:

        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"Sensor S{sensor + 1} "
        "13-Cycle Feature Comparison"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part1_308_feature_comparison.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 21. SAVE JSON METRICS
    # ======================================

    metrics = {

        "experiment": int(exp),

        "label": str(row["lab"]),

        "sampling_rate_hz": FS,

        "number_of_sensors": 16,

        "samples_per_sensor":
            int(signals.shape[1]),

        "dft_window_s":
            [DFT_START, DFT_END],

        "dft_resolution_hz": float(df),

        "fundamental_frequency_hz": fb,

        "harmonics": harmonics,

        "median_window": MEDIAN_WINDOW,

        "median_scipy_max_error":
            max(median_errors),

        "butterworth_order": ORDER,

        "lowpass_cutoff_hz": FC_LOW,

        "highpass_cutoff_hz": FC_HIGH,

        "zero_phase": True,

        "padding_samples": padlen,

        "lowpass_b": bl.tolist(),

        "lowpass_a": al.tolist(),

        "highpass_b": bh.tolist(),

        "highpass_a": ah.tolist(),

        "filter_verification":
            filter_errors,

        "number_of_cycles": N_CYCLES,

        "cycle_start_s": cycle_start,

        "cycle_period_s": 1 / fb,

        "feature_reconstruction":
            "approximate cycle alignment",

        "Alf_comparison": alf_metrics,

        "Ahf_comparison": ahf_metrics
    }

    path = RESULTS / "part1_metrics.json"

    if path.exists():

        with open(path) as file:

            existing = json.load(file)

    else:

        existing = {}

    existing["part1_6"] = metrics

    with open(path, "w") as file:

        json.dump(

            existing,

            file,

            indent=4,

            allow_nan=False
        )

    # ======================================
    # 22. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("UCI 308 RESULTS")
    print("=" * 60)

    print(
        "Fundamental:",
        f"{fb:.6f} Hz"
    )

    print(
        "Respiration period:",
        f"{1 / fb:.4f} seconds"
    )

    print(
        "Respiration cycles:", N_CYCLES
    )

    print(
        "Max LPF SciPy error:",

        max(
            e["low_max_error"]
            for e in filter_errors
        )
    )

    print(
        "Max HPF SciPy error:",

        max(
            e["high_max_error"]
            for e in filter_errors
        )
    )

    print(
        "Saved: part1_308_features.csv"
    )

    print(
        "Updated part1_metrics.json"
    )

    print("\nPART 1.6 COMPLETED")


if __name__ == "__main__":

    part1_6()

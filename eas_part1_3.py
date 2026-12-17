
"""
EAS SPS 2026/2027
Part 1.3 - FIR Anti-Aliasing and Decimation

Custom FIR design and convolution.
SciPy is used only for verification.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import decimate, resample_poly

from eas_data import ROOT, cache_322


# ==========================================
# CONFIGURATION
# ==========================================

CACHE = (
    ROOT / "data" / "cache"
    / "uci322_CO_clean_100hz.npz"
)

FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

FIGURES.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

NUM_TAPS = 401
FACTOR = 10


# ==========================================
# 1. CUSTOM HAMMING WINDOW
# ==========================================

def hamming_window(N):

    n = np.arange(N)

    return (
        0.54
        - 0.46 * np.cos(
            2 * np.pi * n / (N - 1)
        )
    )


# ==========================================
# 2. CUSTOM FIR LOW-PASS FILTER
# ==========================================

def fir_lowpass(fs, cutoff, num_taps=401):

    if num_taps % 2 == 0:
        raise ValueError(
            "Use an odd number of taps"
        )

    if not 0 < cutoff < fs / 2:
        raise ValueError(
            "Invalid cutoff frequency"
        )

    n = np.arange(num_taps)

    center = (num_taps - 1) / 2

    normalized_fc = cutoff / fs

    # Ideal impulse response
    h_ideal = (
        2 * normalized_fc
        * np.sinc(
            2 * normalized_fc
            * (n - center)
        )
    )

    # Window method
    window = hamming_window(num_taps)

    h = h_ideal * window

    # Unity DC gain
    h /= np.sum(h)

    return h


# ==========================================
# 3. FREQUENCY RESPONSE
# ==========================================

def frequency_response(
    h, fs, nfft=65536
):

    H = np.fft.rfft(h, n=nfft)

    f = np.fft.rfftfreq(
        nfft, d=1 / fs
    )

    magnitude = np.abs(H)

    magnitude_db = 20 * np.log10(
        np.maximum(magnitude, 1e-15)
    )

    return f, magnitude, magnitude_db


def filter_metrics(h, fs, cutoff, new_fs):

    f, mag, mag_db = frequency_response(
        h, fs
    )

    new_nyquist = new_fs / 2

    stopband = f >= new_nyquist
    passband = f <= 0.05

    attenuation_db = float(
        -np.max(mag_db[stopband])
    )

    return {

        "input_fs_hz": fs,

        "output_fs_hz": new_fs,

        "cutoff_hz": cutoff,

        "num_taps": len(h),

        "filter_order": len(h) - 1,

        "new_nyquist_hz": new_nyquist,

        "stopband_attenuation_db":
            attenuation_db,

        "passband_max_deviation_db":
            float(
                np.max(
                    np.abs(mag_db[passband])
                )
            ),

        "dc_gain": float(np.sum(h)),

        "group_delay_samples":
            (len(h) - 1) / 2,

        "attenuation_target_met":
            attenuation_db >= 50
    }


# ==========================================
# 4. CUSTOM FIR FILTERING AND DECIMATION
# ==========================================

def decimate_custom(x, h, factor=10):

    x = np.asarray(x, dtype=np.float64)

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Input contains NaN or Inf"
        )

    pad = (len(h) - 1) // 2

    # Reflection padding reduces
    # boundary artifacts.
    padded = np.pad(
        x,
        (pad, pad),
        mode="reflect"
    )

    # Direct FIR convolution.
    # Centered output compensates delay.
    filtered = np.convolve(
        padded,
        h,
        mode="valid"
    )

    # Downsampling after anti-aliasing
    output = filtered[::factor]

    return output


# ==========================================
# 5. FILTER DESIGN
# ==========================================

def part1_3():

    print("=" * 60)
    print("PART 1.3 - FIR AND DECIMATION")
    print("=" * 60)

    h1 = fir_lowpass(
        fs=100,
        cutoff=3.0,
        num_taps=NUM_TAPS
    )

    h2 = fir_lowpass(
        fs=10,
        cutoff=0.3,
        num_taps=NUM_TAPS
    )

    metrics1 = filter_metrics(
        h1,
        fs=100,
        cutoff=3.0,
        new_fs=10
    )

    metrics2 = filter_metrics(
        h2,
        fs=10,
        cutoff=0.3,
        new_fs=1
    )

    print("\n[Filter Design]")

    for name, m in [
        ("Stage 1", metrics1),
        ("Stage 2", metrics2)
    ]:

        print(f"\n{name}")

        print(
            "Filter order:",
            m["filter_order"]
        )

        print(
            "Stopband attenuation:",
            f'{m["stopband_attenuation_db"]:.3f} dB'
        )

        print(
            "Passband deviation:",
            f'{m["passband_max_deviation_db"]:.6f} dB'
        )

        print(
            "Attenuation target met:",
            m["attenuation_target_met"]
        )

    # ======================================
    # 6. LOAD CLEAN 100 HZ DATA
    # ======================================

    with np.load(CACHE) as data:

        time = data["time"]

        sensors = data["sensors"]

        concentrations = data[
            "concentrations"
        ]

        channels = data[
            "channels"
        ].tolist()

        fs = int(data["fs"])

    if fs != 100:
        raise ValueError(
            "Input must be 100 Hz"
        )

    print("\n[Input Data]")

    print("Samples:", len(time))
    print("Sensors:", sensors.shape[1])

    # ======================================
    # 7. TWO-STAGE DECIMATION
    # ======================================

    final_sensors = []

    verification = {}

    stage1_count = None

    for i, channel in enumerate(channels):

        print(f"\nProcessing {channel}...")

        x = sensors[:, i].astype(
            np.float64
        )

        # Stage 1: 100 -> 10 Hz
        x10 = decimate_custom(
            x, h1, FACTOR
        )

        # Stage 2: 10 -> 1 Hz
        x1 = decimate_custom(
            x10, h2, FACTOR
        )

        stage1_count = len(x10)

        final_sensors.append(
            x1.astype(np.float32)
        )

        print(
            "Stage 1 samples:", len(x10)
        )

        print(
            "Stage 2 samples:", len(x1)
        )

        # ==================================
        # SCIPY VERIFICATION
        # ==================================

        if channel in ["S4", "S5", "S9"]:

            # Reference A:
            # Identical FIR coefficients
            # with matching boundary handling.

            ref10 = resample_poly(
                x,
                up=1,
                down=10,
                window=h1,
                padtype="reflect"
            )

            ref1 = resample_poly(
                ref10,
                up=1,
                down=10,
                window=h2,
                padtype="reflect"
            )

            matched_error = float(
                np.max(
                    np.abs(x1 - ref1)
                )
            )

            # Reference B:
            # Required SciPy decimate comparison.
            # Its FIR design differs from ours.

            scipy10 = decimate(
                x,
                10,
                n=400,
                ftype="fir",
                zero_phase=True
            )

            scipy1 = decimate(
                scipy10,
                10,
                n=400,
                ftype="fir",
                zero_phase=True
            )

            error = np.abs(
                x1 - scipy1
            )

            max_error = float(
                np.max(error)
            )

            # Exclude edge effects:
            # 2 s + 20 s support, plus margin.
            edge = 30

            interior_error = float(
                np.max(
                    error[edge:-edge]
                )
            )

            rmse_interior = float(
                np.sqrt(
                    np.mean(
                        (
                            x1[edge:-edge]
                            - scipy1[edge:-edge]
                        ) ** 2
                    )
                )
            )

            verification[channel] = {

                "matched_fir_max_error":
                    matched_error,

                "scipy_decimate_max_error":
                    max_error,

                "scipy_decimate_interior_max_error":
                    interior_error,

                "scipy_decimate_interior_rmse":
                    rmse_interior
            }

            print(
                "Matched FIR error:",
                f"{matched_error:.6e}"
            )

            print(
                "SciPy decimate max error:",
                f"{max_error:.6e}"
            )

            print(
                "SciPy interior max error:",
                f"{interior_error:.6e}"
            )

    # ======================================
    # 8. CREATE FINAL 1 HZ DATASET
    # ======================================

    final_sensors = np.column_stack(
        final_sensors
    )

    time_1hz = time[::100]

    # Gas set points are not filtered.
    # Preserve their step characteristics.
    concentration_1hz = (
        concentrations[::100]
    )

    if len(time_1hz) != len(final_sensors):

        raise RuntimeError(
            "Output length mismatch"
        )

    uniform = bool(
        np.allclose(
            np.diff(time_1hz),
            1.0,
            atol=1e-8,
            rtol=0
        )
    )

    if not uniform:
        raise RuntimeError(
            "Output is not uniform 1 Hz"
        )

    data_dict = {

        "time": time_1hz,

        "CO": concentration_1hz[:, 0],

        "C2H4": concentration_1hz[:, 1]
    }

    for i, channel in enumerate(channels):

        data_dict[channel] = (
            final_sensors[:, i]
        )

    df_1hz = pd.DataFrame(data_dict)

    # Required cache function
    cache_path = cache_322(
        df_1hz,
        gas="CO"
    )

    # ======================================
    # 9. FIGURE - FILTER RESPONSES
    # ======================================

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 9)
    )

    configurations = [

        (h1, 100, 3.0, 5.0),

        (h2, 10, 0.3, 0.5)
    ]

    for i, (h, fs, fc, nyq) in enumerate(
        configurations
    ):

        f, _, mag_db = frequency_response(
            h, fs
        )

        axes[i].plot(
            f, mag_db,
            label="Custom FIR"
        )

        axes[i].axvline(
            fc,
            color="green",
            linestyle="--",
            label=f"Cutoff: {fc} Hz"
        )

        axes[i].axvline(
            nyq,
            color="red",
            linestyle="--",
            label=f"New Nyquist: {nyq} Hz"
        )

        axes[i].axhline(
            -50,
            color="black",
            linestyle=":",
            label="-50 dB target"
        )

        axes[i].set_xlim(0, fs / 2)

        axes[i].set_ylim(-120, 5)

        axes[i].set_title(
            f"Stage {i + 1}: "
            f"{fs} Hz to {fs / 10:g} Hz"
        )

        axes[i].set_xlabel(
            "Frequency (Hz)"
        )

        axes[i].set_ylabel(
            "Magnitude (dB)"
        )

        axes[i].grid(alpha=0.3)

        axes[i].legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_fir_response.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 10. FIGURE - IMPULSE RESPONSE
    # ======================================

    plt.figure(figsize=(10, 5))

    plt.plot(
        h1,
        label="FIR coefficients"
    )

    plt.xlabel("Coefficient index")
    plt.ylabel("Amplitude")

    plt.title(
        "FIR Impulse Response - Hamming Window"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_fir_impulse.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 11. FIGURE - SIGNAL COMPARISON
    # ======================================

    index = channels.index("S4")

    t0 = 14000
    t1 = 15200

    mask_raw = (
        (time >= t0)
        & (time <= t1)
    )

    mask_1hz = (
        (time_1hz >= t0)
        & (time_1hz <= t1)
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        time[mask_raw],
        sensors[mask_raw, index],
        alpha=0.45,
        linewidth=0.6,
        label="Original 100 Hz"
    )

    plt.plot(
        time_1hz[mask_1hz],
        final_sensors[mask_1hz, index],
        linewidth=1.5,
        label="Filtered and decimated 1 Hz"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Conductance")

    plt.title(
        "Sensor S4 - Before and After Decimation"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_decimation_comparison.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 12. SYNTHETIC ALIASING DEMONSTRATION
    # ======================================

    demo_time = np.arange(
        0, 500, 1 / 100
    )

    useful = np.sin(
        2 * np.pi * 0.02 * demo_time
    )

    interference = 0.5 * np.sin(
        2 * np.pi * 39.9963 * demo_time
    )

    demo_signal = useful + interference

    without_filter = demo_signal[::100]

    with_filter = decimate_custom(
        decimate_custom(
            demo_signal, h1, 10
        ),
        h2,
        10
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        demo_time[::100],
        useful[::100],
        color="black",
        linestyle="--",
        label="Desired 0.02 Hz signal"
    )

    plt.plot(
        demo_time[::100],
        without_filter,
        alpha=0.8,
        label="Without anti-aliasing"
    )

    plt.plot(
        demo_time[::100],
        with_filter,
        label="With FIR anti-aliasing"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")

    plt.title(
        "Synthetic Aliasing Demonstration"
    )

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_aliasing_demo.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # 13. SAVE METRICS
    # ======================================

    metrics = {

        "stage1": metrics1,

        "stage2": metrics2,

        "original_samples": int(len(time)),

        "stage1_samples": int(stage1_count),

        "final_samples": int(len(time_1hz)),

        "active_channels": channels,

        "uniform_1hz": uniform,

        "reduction_percent": float(
            100 * (
                1 - len(time_1hz) / len(time)
            )
        ),

        "verification": verification,

        "cache_file": str(
            cache_path.relative_to(ROOT)
        )
    }

    metrics_path = (
        RESULTS / "part1_metrics.json"
    )

    if metrics_path.exists():

        with open(metrics_path) as f:
            existing = json.load(f)

    else:

        existing = {}

    existing["part1_3"] = metrics

    with open(metrics_path, "w") as f:

        json.dump(
            existing,
            f,
            indent=4
        )

    # ======================================
    # 14. FINAL VALIDATION
    # ======================================

    print("\n" + "=" * 60)
    print("DECIMATION RESULTS")
    print("=" * 60)

    print(
        "Original samples:", len(time)
    )

    print(
        "10 Hz samples:", stage1_count
    )

    print(
        "1 Hz samples:", len(time_1hz)
    )

    print(
        "Active sensors:",
        len(channels)
    )

    print(
        "Uniform 1 Hz:", uniform
    )

    print(
        "Data reduction:",
        f'{metrics["reduction_percent"]:.4f}%'
    )

    print("Cache saved:", cache_path)

    print(
        "Updated part1_metrics.json"
    )

    if not (
        metrics1["attenuation_target_met"]
        and metrics2["attenuation_target_met"]
    ):

        print(
            "WARNING: Review stopband attenuation"
        )

    print("\nPART 1.3 COMPLETED")


if __name__ == "__main__":

    part1_3()

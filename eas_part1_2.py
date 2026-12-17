
"""
EAS SPS 2026/2027
Part 1.2 - DFT and Welch PSD

SciPy is used only for verification.
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import welch
from eas_data import ROOT


# ==========================================
# CONFIGURATION
# ==========================================

FS = 100
NPERSEG = 16384
OVERLAP = NPERSEG // 2

CHANNELS = ["S4", "S5", "S9"]

CACHE = (
    ROOT / "data" / "cache"
    / "uci322_CO_clean_100hz.npz"
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


# ==========================================
# 1. HANN WINDOW
# ==========================================

def hann_window(N):

    n = np.arange(N)

    # Periodic Hann window
    return 0.5 - 0.5 * np.cos(
        2 * np.pi * n / N
    )


# ==========================================
# 2. CUSTOM WELCH PSD
# ==========================================

def welch_custom(
    x,
    fs=100,
    nperseg=16384,
    noverlap=8192
):

    x = np.asarray(
        x, dtype=np.float64
    )

    if not np.all(np.isfinite(x)):
        raise ValueError(
            "Signal contains NaN or Inf"
        )

    if len(x) < nperseg:
        raise ValueError(
            "Signal is shorter than segment"
        )

    if not 0 <= noverlap < nperseg:
        raise ValueError(
            "Invalid overlap"
        )

    step = nperseg - noverlap

    window = hann_window(nperseg)

    window_power = np.sum(window ** 2)

    scale = fs * window_power

    frequencies = np.fft.rfftfreq(
        nperseg, d=1 / fs
    )

    psd_sum = np.zeros(
        len(frequencies),
        dtype=np.float64
    )

    count = 0

    for start in range(
        0,
        len(x) - nperseg + 1,
        step
    ):

        segment = x[
            start:start + nperseg
        ].copy()

        # Remove DC component
        segment -= np.mean(segment)

        # Apply Hann window
        segment *= window

        # Compute DFT using FFT
        spectrum = np.fft.rfft(segment)

        # Two-sided PSD scaling
        psd = (
            np.abs(spectrum) ** 2
        ) / scale

        # Convert to one-sided PSD
        if nperseg % 2 == 0:
            psd[1:-1] *= 2
        else:
            psd[1:] *= 2

        psd_sum += psd
        count += 1

    if count == 0:
        raise RuntimeError(
            "No segments processed"
        )

    return frequencies, psd_sum / count


# ==========================================
# 3. CUMULATIVE SPECTRAL POWER
# ==========================================

def cumulative_power(psd):

    cumulative = np.cumsum(psd)

    total = cumulative[-1]

    if total <= 0:
        raise ValueError(
            "Total spectral power is zero"
        )

    return cumulative / total


def frequency_99(f, psd):

    cumulative = cumulative_power(psd)

    index = np.searchsorted(
        cumulative, 0.99
    )

    return float(
        f[min(index, len(f) - 1)]
    )


# ==========================================
# 4. INTERFERENCE DETECTION
# ==========================================

def detect_interference(f, psd):

    # Search around the interference
    # mentioned in the EAS module.

    band = (f >= 35) & (f <= 45)

    band_f = f[band]
    band_psd = psd[band]

    index = np.argmax(band_psd)

    peak_f = float(band_f[index])
    peak_psd = float(band_psd[index])

    # Estimate local background PSD
    background_mask = (
        (np.abs(f - peak_f) <= 1.0)
        & (np.abs(f - peak_f) >= 0.2)
    )

    background = float(
        np.median(psd[background_mask])
    )

    prominence_db = 10 * np.log10(
        max(peak_psd, 1e-30)
        / max(background, 1e-30)
    )

    return (
        peak_f,
        peak_psd,
        float(prominence_db)
    )


# ==========================================
# 5. ALIASING FREQUENCY
# ==========================================

def alias_frequency(f, fs_new):

    return abs(
        (f + fs_new / 2) % fs_new
        - fs_new / 2
    )


# ==========================================
# 6. MAIN EXPERIMENT
# ==========================================

def part1_2():

    print("=" * 60)
    print("PART 1.2 - DFT AND WELCH PSD")
    print("=" * 60)

    if not CACHE.exists():
        raise FileNotFoundError(
            f"Cache not found: {CACHE}"
        )

    with np.load(CACHE) as data:

        sensors = data["sensors"]

        channels = (
            data["channels"].tolist()
        )

        fs = int(data["fs"])

    if fs != FS:
        raise ValueError(
            "Expected 100 Hz input"
        )

    metrics = {
        "sampling_rate_hz": fs,
        "nperseg": NPERSEG,
        "overlap_samples": OVERLAP,
        "window": "periodic Hann",
        "frequency_resolution_hz":
            fs / NPERSEG,
        "channels": {}
    }

    spectra = {}

    for channel in CHANNELS:

        print(f"\nAnalyzing {channel}...")

        index = channels.index(channel)

        x = sensors[:, index].astype(
            np.float64
        )

        # Custom implementation
        f, psd = welch_custom(
            x,
            fs=fs,
            nperseg=NPERSEG,
            noverlap=OVERLAP
        )

        # SciPy verification only
        f_ref, psd_ref = welch(
            x,
            fs=fs,
            window=hann_window(NPERSEG),
            nperseg=NPERSEG,
            noverlap=OVERLAP,
            detrend="constant",
            scaling="density",
            return_onesided=True
        )

        if not np.allclose(f, f_ref):
            raise RuntimeError(
                "Frequency grid mismatch"
            )

        # Verification error
        error = np.abs(psd - psd_ref)

        max_error = float(
            np.max(error)
        )

        relative_error = float(
            max_error
            / max(np.max(np.abs(psd_ref)), 1e-30)
        )

        # Frequency containing 99% power
        f99 = frequency_99(f, psd)

        # Percentage of power below 0.05 Hz
        low_band = f <= 0.05

        low_power_percent = float(
            100 * np.sum(psd[low_band])
            / np.sum(psd)
        )

        # Interference
        (
            interference_f,
            interference_psd,
            prominence_db
        ) = detect_interference(
            f, psd
        )

        # Alias after downsampling
        alias_10hz = alias_frequency(
            interference_f, 10
        )

        alias_1hz = alias_frequency(
            interference_f, 1
        )

        metrics["channels"][channel] = {

            "f99_hz": f99,

            "power_below_0_05hz_percent":
                low_power_percent,

            "interference_candidate_hz":
                interference_f,

            "interference_psd":
                interference_psd,

            "interference_prominence_db":
                prominence_db,

            "alias_at_10hz":
                alias_10hz,

            "alias_at_1hz":
                alias_1hz,

            "scipy_max_abs_error":
                max_error,

            "scipy_peak_normalized_error":
                relative_error
        }

        spectra[channel] = {
            "f": f,
            "psd": psd,
            "reference": psd_ref
        }

        print(
            f"99% power frequency: "
            f"{f99:.6f} Hz"
        )

        print(
            f"Power below 0.05 Hz: "
            f"{low_power_percent:.4f}%"
        )

        print(
            f"Interference candidate: "
            f"{interference_f:.4f} Hz"
        )

        print(
            f"Peak above local background: "
            f"{prominence_db:.3f} dB"
        )

        print(
            f"Alias at 1 Hz: "
            f"{alias_1hz:.4f} Hz"
        )

        print(
            f"SciPy maximum absolute error: "
            f"{max_error:.6e}"
        )

        print(
            f"SciPy peak-normalized error: "
            f"{relative_error:.6e}"
        )

    # ======================================
    # FIGURE 1 - WELCH PSD
    # ======================================

    plt.figure(figsize=(10, 6))

    for channel in CHANNELS:

        f = spectra[channel]["f"]
        psd = spectra[channel]["psd"]

        plt.loglog(
            f[1:],
            np.maximum(psd[1:], 1e-30),
            label=channel
        )

    plt.axvline(
        0.05,
        color="green",
        linestyle="--",
        label="0.05 Hz"
    )

    plt.axvline(
        0.5,
        color="black",
        linestyle="--",
        label="Nyquist after 1 Hz"
    )

    plt.axvline(
        40,
        color="red",
        linestyle=":",
        label="40 Hz reference"
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD (conductance^2/Hz)")
    plt.title("UCI 322 - Custom Welch PSD")

    plt.grid(
        True, which="both", alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_welch_psd.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # FIGURE 2 - CUMULATIVE POWER
    # ======================================

    plt.figure(figsize=(10, 6))

    for channel in CHANNELS:

        f = spectra[channel]["f"]
        psd = spectra[channel]["psd"]

        cumulative = (
            100 * cumulative_power(psd)
        )

        plt.plot(
            f,
            cumulative,
            label=channel
        )

        f99 = metrics["channels"][
            channel
        ]["f99_hz"]

        plt.axvline(
            f99,
            linestyle=":",
            alpha=0.6
        )

    plt.axhline(
        99,
        color="black",
        linestyle="--",
        label="99% power"
    )

    plt.xlim(0, 0.5)
    plt.ylim(0, 101)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Cumulative power (%)")
    plt.title("Cumulative Spectral Power")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_cumulative_power.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # FIGURE 3 - INTERFERENCE ZOOM
    # ======================================

    fig, axes = plt.subplots(
        3, 1,
        figsize=(10, 9),
        sharex=True
    )

    for ax, channel in zip(
        axes, CHANNELS
    ):

        f = spectra[channel]["f"]
        psd = spectra[channel]["psd"]

        peak = metrics["channels"][
            channel
        ]["interference_candidate_hz"]

        ax.semilogy(
            f,
            np.maximum(psd, 1e-30),
            label=channel
        )

        ax.axvline(
            peak,
            color="red",
            linestyle="--",
            label=f"Peak: {peak:.3f} Hz"
        )

        ax.set_xlim(35, 45)
        ax.set_ylabel("PSD")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel(
        "Frequency (Hz)"
    )

    fig.suptitle(
        "High-Frequency Interference"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_interference.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # FIGURE 4 - SCIPY VERIFICATION
    # ======================================

    channel = "S4"

    f = spectra[channel]["f"]
    psd = spectra[channel]["psd"]
    reference = spectra[channel]["reference"]

    plt.figure(figsize=(10, 6))

    plt.loglog(
        f[1:],
        np.maximum(psd[1:], 1e-30),
        linewidth=2,
        label="Custom Welch"
    )

    plt.loglog(
        f[1:],
        np.maximum(reference[1:], 1e-30),
        linestyle="--",
        linewidth=1.2,
        label="SciPy Welch"
    )

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD")
    plt.title("Welch Verification - Sensor S4")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_welch_verification.png",
        dpi=300
    )

    plt.close()

    # ======================================
    # SAVE JSON METRICS
    # ======================================

    metrics_path = (
        RESULTS / "part1_metrics.json"
    )

    if metrics_path.exists():

        with open(
            metrics_path, "r"
        ) as file:

            existing = json.load(file)

    else:

        existing = {}

    existing["part1_2"] = metrics

    with open(
        metrics_path, "w"
    ) as file:

        json.dump(
            existing,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("RESULTS SAVED")
    print("=" * 60)

    print(
        "part1_welch_psd.png"
    )

    print(
        "part1_cumulative_power.png"
    )

    print(
        "part1_interference.png"
    )

    print(
        "part1_welch_verification.png"
    )

    print(
        "Updated part1_metrics.json"
    )

    print("\nPART 1.2 COMPLETED")


if __name__ == "__main__":

    part1_2()

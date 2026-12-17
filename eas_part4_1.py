
"""
EAS SPS 2026/2027
Part 4.1 - UCI308 Preprocessing
Anti-aliasing, decimation, sensor normalization.
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from eas_data import ROOT, load_308, get_308_sample

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache"

FS_RAW = 25.0
FS_TARGET = 5.0
FACTOR = 5
CUTOFF = 2.0
TAPS = 201
FB = 0.075
BASELINE_SECONDS = 5.0
DEFAULT_EXP = 102

for folder in [RESULTS, FIGURES, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)


# 1. CUSTOM FIR LOW-PASS

def fir_lowpass(fs, cutoff, taps):
    assert taps % 2 == 1
    assert 0 < cutoff < fs / 2

    n = np.arange(taps) - (taps - 1) / 2

    h = (2 * cutoff / fs) * np.sinc(
        2 * cutoff * n / fs
    )

    window = 0.54 - 0.46 * np.cos(
        2 * np.pi * np.arange(taps) / (taps - 1)
    )

    h *= window
    h /= h.sum()
    return h


# 2. ANTI-ALIASING AND DECIMATION

def filter_and_decimate(signals, h):
    signals = np.asarray(signals, dtype=np.float64)
    pad = len(h) // 2

    output = []

    for signal in signals:
        padded = np.pad(
            signal, (pad, pad), mode="reflect"
        )

        filtered = np.convolve(
            padded, h, mode="valid"
        )

        output.append(filtered[::FACTOR])

    return np.stack(output, axis=0)


# 3. SENSOR NORMALIZATION

def normalize_sensors(signals):
    n_baseline = int(BASELINE_SECONDS * FS_TARGET)

    baseline = signals[:, :n_baseline].mean(
        axis=1, keepdims=True
    )

    centered = signals - baseline

    scale = np.max(
        np.abs(centered), axis=1, keepdims=True
    )

    if np.any(scale < 1e-10):
        raise RuntimeError(
            "Sensor has near-zero dynamic range"
        )

    normalized = centered / scale

    return (
        normalized,
        baseline[:, 0],
        scale[:, 0]
    )


# 4. FILTER RESPONSE

def filter_response(h):
    nfft = 65536

    freq = np.fft.rfftfreq(
        nfft, d=1 / FS_RAW
    )

    response = np.abs(
        np.fft.rfft(h, n=nfft)
    )

    db = 20 * np.log10(
        np.maximum(response, 1e-14)
    )

    stop = freq >= FS_TARGET / 2
    attenuation = -float(db[stop].max())

    fb_gain = float(
        np.interp(FB, freq, db)
    )

    return freq, db, attenuation, fb_gain


# 5. SYNTHETIC ANTI-ALIASING TEST

def test_filter(h):
    t = np.arange(7500) / FS_RAW

    low = np.sin(2 * np.pi * FB * t)
    high = np.sin(2 * np.pi * 8 * t)

    filtered_low = filter_and_decimate(
        low[None, :], h
    )[0]

    filtered_high = filter_and_decimate(
        high[None, :], h
    )[0]

    # Exclude boundary transients.
    valid = slice(50, -50)

    low_error = np.sqrt(np.mean(
        (
            filtered_low[valid]
            - low[::FACTOR][valid]
        ) ** 2
    ))

    high_rms = np.sqrt(np.mean(
        filtered_high[valid] ** 2
    ))

    attenuation = 20 * np.log10(
        (1 / np.sqrt(2)) /
        max(high_rms, 1e-14)
    )

    print("\n[Synthetic Filter Test]")
    print("Low-frequency RMSE:", low_error)
    print("8 Hz attenuation:", attenuation, "dB")

    assert low_error < 0.01
    assert attenuation > 40

    print("SYNTHETIC FILTER: PASS")

    return {
        "low_frequency_rmse": float(low_error),
        "high_frequency_attenuation_db": float(
            attenuation
        )
    }


# 6. PREPARE ONE EXPERIMENT

def prepare_sample(raw, exp):
    t_raw, y_raw = get_308_sample(raw, exp)

    t_raw = np.asarray(t_raw, dtype=np.float64)
    y_raw = np.asarray(y_raw, dtype=np.float64)

    assert y_raw.shape == (16, 7500)
    assert np.isfinite(y_raw).all()
    assert np.allclose(
        np.diff(t_raw), 1 / FS_RAW
    )

    h = fir_lowpass(FS_RAW, CUTOFF, TAPS)

    y_filtered = filter_and_decimate(
        y_raw, h
    )

    t = t_raw[::FACTOR]

    y_norm, baseline, scale = normalize_sensors(
        y_filtered
    )

    assert y_norm.shape == (16, 1500)
    assert len(t) == 1500
    assert np.allclose(np.diff(t), 1 / FS_TARGET)
    assert np.isfinite(y_norm).all()

    reconstructed = (
        y_norm * scale[:, None]
        + baseline[:, None]
    )

    reconstruction_error = np.max(
        np.abs(reconstructed - y_filtered)
    )

    assert reconstruction_error < 1e-8

    metadata = raw.loc[
        raw["exp"] == exp
    ].iloc[0]

    label = str(metadata["gas"])

    return {
        "exp": int(exp),
        "label": label,
        "time_raw": t_raw,
        "signals_raw": y_raw,
        "time": t,
        "signals_filtered": y_filtered,
        "signals_normalized": y_norm,
        "baseline": baseline,
        "scale": scale,
        "fir": h,
        "reconstruction_error": float(
            reconstruction_error
        )
    }


# 7. SAVE FIGURES

def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", name)


def plot_results(data):
    exp = data["exp"]
    t = data["time"]
    h = data["fir"]

    freq, db, attenuation, fb_gain = (
        filter_response(h)
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(freq, db)
    ax.axvline(
        CUTOFF, linestyle="--", label="Cutoff"
    )
    ax.axvline(
        FS_TARGET / 2,
        linestyle=":",
        label="New Nyquist"
    )
    ax.axvline(
        FB, linestyle="--", label="Breathing fb"
    )
    ax.set_ylim(-120, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("UCI308 anti-aliasing FIR response")
    ax.legend()
    ax.grid(alpha=0.3)

    save_figure(
        fig, f"part4_fir_response_exp{exp}.png"
    )

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True
    )

    for ax, sensor in zip(axes, [0, 7, 15]):
        ax.plot(
            data["time_raw"],
            data["signals_raw"][sensor],
            alpha=0.55,
            label="Raw 25 Hz"
        )
        ax.plot(
            t,
            data["signals_filtered"][sensor],
            linewidth=1,
            label="Filtered 5 Hz"
        )
        ax.set_ylabel(f"S{sensor+1}")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    save_figure(
        fig, f"part4_decimation_exp{exp}.png"
    )

    fig, axes = plt.subplots(
        4, 4, figsize=(15, 10),
        sharex=True, sharey=True
    )

    for i, ax in enumerate(axes.flat):
        ax.plot(
            t,
            data["signals_normalized"][i],
            linewidth=0.9
        )
        ax.set_title(f"S{i+1}")
        ax.grid(alpha=0.25)

    fig.supxlabel("Time (s)")
    fig.supylabel("Normalized response")

    fig.suptitle(
        f"UCI308 exp {exp}: normalized sensors"
    )

    save_figure(
        fig, f"part4_normalized_exp{exp}.png"
    )

    return attenuation, fb_gain


# 8. MAIN PROGRAM

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp", type=int, default=DEFAULT_EXP
    )
    args = parser.parse_args()

    print("=" * 60)
    print("PART 4.1 - UCI308 PREPROCESSING")
    print("=" * 60)

    raw, features = load_308()

    print("Raw dataset shape:", raw.shape)
    print("Feature dataset shape:", features.shape)

    h = fir_lowpass(FS_RAW, CUTOFF, TAPS)
    synthetic = test_filter(h)

    data = prepare_sample(raw, args.exp)

    attenuation, fb_gain = plot_results(data)

    assert attenuation > 40
    assert abs(fb_gain) < 0.1

    exp = data["exp"]

    cache_path = (
        CACHE / f"uci308_exp{exp}_5hz.npz"
    )

    np.savez_compressed(
        cache_path,
        exp=exp,
        label=data["label"],
        time=data["time"],
        signals=data["signals_normalized"],
        signals_filtered=data["signals_filtered"],
        baseline=data["baseline"],
        scale=data["scale"],
        channels=np.array(
            [f"S{i+1}" for i in range(16)]
        ),
        fs=FS_TARGET,
        fb=FB,
        fir=data["fir"]
    )

    summary = {
        "exp": exp,
        "label": data["label"],
        "fs_raw": FS_RAW,
        "fs_target": FS_TARGET,
        "decimation_factor": FACTOR,
        "raw_shape": list(
            data["signals_raw"].shape
        ),
        "normalized_shape": list(
            data["signals_normalized"].shape
        ),
        "cutoff_hz": CUTOFF,
        "fir_taps": TAPS,
        "stopband_attenuation_db": attenuation,
        "fb_gain_db": fb_gain,
        "baseline_seconds": BASELINE_SECONDS,
        "baseline": data["baseline"].tolist(),
        "scale": data["scale"].tolist(),
        "reconstruction_error": (
            data["reconstruction_error"]
        ),
        "synthetic_test": synthetic
    }

    with open(
        RESULTS / f"part4_preprocess_exp{exp}.json",
        "w"
    ) as f:
        json.dump(
            summary, f,
            indent=4, allow_nan=False
        )

    table = pd.DataFrame({
        "sensor": [f"S{i+1}" for i in range(16)],
        "baseline": data["baseline"],
        "scale": data["scale"],
        "min_normalized": (
            data["signals_normalized"].min(axis=1)
        ),
        "max_normalized": (
            data["signals_normalized"].max(axis=1)
        )
    })

    table.to_csv(
        RESULTS / f"part4_normalization_exp{exp}.csv",
        index=False
    )

    print("\n[Sensor Normalization]")
    print(table.round(6).to_string(index=False))

    print("\n" + "=" * 60)
    print("UCI308 PREPROCESSING RESULTS")
    print("=" * 60)

    print("Experiment:", exp)
    print("Class:", data["label"])
    print("Raw shape:", data["signals_raw"].shape)
    print(
        "Processed shape:",
        data["signals_normalized"].shape
    )
    print("Original sampling:", FS_RAW, "Hz")
    print("Target sampling:", FS_TARGET, "Hz")
    print("Decimation factor:", FACTOR)
    print("Stopband attenuation:", attenuation, "dB")
    print("Gain at fb:", fb_gain, "dB")
    print(
        "Normalization reconstruction error:",
        data["reconstruction_error"]
    )

    print(
        "Time range:",
        data["time"][0],
        "to",
        data["time"][-1],
        "s"
    )

    print("Finite signals: PASS")
    print("Uniform sampling: PASS")
    print("Normalization: PASS")
    print("Saved:", cache_path.name)
    print("\nPART 4.1 COMPLETED")


if __name__ == "__main__":
    main()

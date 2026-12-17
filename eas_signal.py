
"""
EAS SPS 2026/2027
Bagian 1.1 - Data Cleaning and Uniform Grid
"""

import json
import numpy as np
import matplotlib.pyplot as plt

from eas_data import (
    ROOT,
    load_322,
    uniform_grid,
    SENSOR_COLUMNS
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def part1_1():

    print("=" * 55)
    print("PART 1.1 - DATA CLEANING")
    print("=" * 55)

    df = load_322("CO")

    t = df["time"].to_numpy()

    # Audit timestamp menggunakan satuan 0.01 s
    ticks = np.rint(t * 100).astype(np.int64)
    dt = np.diff(ticks)

    duplicates = int(np.sum(dt == 0))
    missing = int(
        np.maximum(dt - 1, 0).sum()
    )

    print("\n[Timestamp Audit]")
    print("Original rows:", len(df))
    print("Duplicate timestamps:", duplicates)
    print("Missing timestamps:", missing)
    print(
        "Backward timestamps:",
        int(np.sum(dt < 0))
    )

    # Audit kanal sensor
    channel_metrics = {}

    print("\n[Sensor Quality]")

    for channel in SENSOR_COLUMNS:

        x = df[channel].to_numpy()

        nonpositive = float(
            np.mean(x <= 0) * 100
        )

        channel_metrics[channel] = {
            "nonpositive_percent": nonpositive,
            "minimum": float(np.min(x)),
            "maximum": float(np.max(x))
        }

        print(
            f"{channel}: "
            f"nonpositive = {nonpositive:.4f}%"
        )

    # Grafik distribusi interval sampling
    values, counts = np.unique(
        dt, return_counts=True
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        values / 100,
        counts,
        width=0.004,
        color="steelblue"
    )

    plt.xlabel("Sampling interval (s)")
    plt.ylabel("Number of intervals")
    plt.title("UCI 322 - Sampling Jitter")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_timestamp_jitter.png",
        dpi=300
    )

    plt.close()

    # Grafik kondisi pemanasan sensor
    warmup = df[df["time"] < 1200]

    plt.figure(figsize=(10, 5))

    for channel in ["S1", "S2", "S5", "S9"]:

        plt.plot(
            warmup["time"],
            warmup[channel],
            label=channel,
            linewidth=0.7
        )

    plt.yscale("symlog")
    plt.xlabel("Time (s)")
    plt.ylabel("Conductance")
    plt.title("UCI 322 - Sensor Warm-up")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "part1_warmup.png",
        dpi=300
    )

    plt.close()

    # Interpolasi ke grid seragam 100 Hz
    print("\nInterpolating to uniform grid...")

    clean = uniform_grid(df, fs=100)

    dt_clean = np.diff(
        clean["time"].to_numpy()
    )

    uniform = bool(
        np.allclose(
            dt_clean,
            0.01,
            atol=1e-8,
            rtol=0
        )
    )

    print("Uniform rows:", len(clean))
    print("Uniform 100 Hz:", uniform)

    # Mengeluarkan kanal rusak S2
    clean = clean.drop(columns=["S2"])

    # Mengeluarkan periode warm-up
    clean = clean[
        clean["time"] >= 1200
    ].reset_index(drop=True)

    active_channels = [
        c for c in SENSOR_COLUMNS
        if c != "S2"
    ]

    print("\n[Clean Dataset]")
    print("Remaining rows:", len(clean))
    print("Active sensors:", len(active_channels))
    print("Excluded channel: S2")
    print("Warm-up excluded: 1200 seconds")

    # Menyimpan dataset
    output = (
        ROOT / "data" / "cache"
        / "uci322_CO_clean_100hz.npz"
    )

    np.savez_compressed(
        output,
        time=clean["time"].to_numpy(),
        concentrations=clean[
            ["CO", "C2H4"]
        ].to_numpy(dtype=np.float32),
        sensors=clean[
            active_channels
        ].to_numpy(dtype=np.float32),
        channels=np.asarray(active_channels),
        fs=100
    )

    # Menyimpan hasil audit
    metrics = {
        "part1_1": {
            "dataset": "ethylene_CO",
            "original_rows": len(df),
            "duplicate_timestamps": duplicates,
            "missing_timestamps": missing,
            "backward_timestamps": int(
                np.sum(dt < 0)
            ),
            "uniform_rows": int(len(dt_clean) + 1),
            "uniform_100hz": uniform,
            "clean_rows": len(clean),
            "excluded_channels": ["S2"],
            "warmup_excluded_s": 1200,
            "active_channels": active_channels,
            "channel_quality": channel_metrics
        }
    }

    metrics_path = (
        RESULTS / "part1_metrics.json"
    )

    if metrics_path.exists():

        with open(metrics_path) as f:
            existing = json.load(f)

        existing.update(metrics)
        metrics = existing

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nSaved:", output)
    print("Saved:", metrics_path)

    if not uniform:
        raise RuntimeError(
            "Uniform grid validation failed"
        )

    print("\nPART 1.1 COMPLETED")


if __name__ == "__main__":
    part1_1()

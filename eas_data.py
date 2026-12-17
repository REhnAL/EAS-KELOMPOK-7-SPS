
"""
EAS Sistem Pengolahan Sinyal 2026/2027
Data Loader - UCI 322, UCI 308, UCI 270
"""

import os
import re
import gc
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = Path(
    os.environ.get("EAS_DATA", str(ROOT / "data"))
)

CACHE_DIR = DATA_DIR / "cache"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026

np.random.seed(SEED)

FS_322 = 100
FS_308 = 25

SENSOR_COLUMNS = [
    f"S{i}" for i in range(1, 17)
]


# ==========================================
# 2. UCI 322 - DYNAMIC GAS MIXTURES
# ==========================================

def load_322(gas="CO"):

    gas = gas.upper()

    if gas == "CO":
        filename = "ethylene_CO.txt"
    elif gas in ("CH4", "METHANE"):
        filename = "ethylene_methane.txt"
        gas = "CH4"
    else:
        raise ValueError("Gas harus CO atau CH4")

    path = DATA_DIR / "uci322" / filename

    columns = [
        "time",
        gas,
        "C2H4",
        *SENSOR_COLUMNS
    ]

    dtype = {
        column: np.float32
        for column in columns
    }

    dtype["time"] = np.float64

    df = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=columns,
        dtype=dtype
    )

    return df


# ==========================================
# 3. UCI 308 - FLOW MODULATION
# ==========================================

def load_308():

    raw_path = (
        DATA_DIR / "uci308" / "rawdata.csv.gz"
    )

    feature_path = (
        DATA_DIR / "uci308" / "features.csv"
    )

    header = pd.read_csv(
        raw_path,
        nrows=0
    ).columns

    signal_columns = [
        c for c in header
        if c.startswith("dR_t")
    ]

    signal_columns.sort(
        key=lambda c: int(c.replace("dR_t", ""))
    )

    dtype = {
        c: np.float32
        for c in signal_columns
    }

    raw = pd.read_csv(
        raw_path,
        compression="gzip",
        dtype=dtype
    )

    features = pd.read_csv(feature_path)

    return raw, features


def get_308_sample(raw, exp):

    sample = raw[
        raw["exp"] == exp
    ].sort_values("sensor")

    columns = [
        c for c in raw.columns
        if c.startswith("dR_t")
    ]

    columns.sort(
        key=lambda c: int(c.replace("dR_t", ""))
    )

    if len(sample) != 16:
        raise ValueError(
            f"Experiment {exp}: "
            f"ditemukan {len(sample)} sensor"
        )

    if sample["sensor"].nunique() != 16:
        raise ValueError("ID sensor tidak unik")

    signals = sample[columns].to_numpy(
        dtype=np.float32
    )

    time = np.arange(
        signals.shape[1]
    ) / FS_308

    return time, signals


# ==========================================
# 4. UCI 270 - SENSOR DRIFT
# ==========================================

def load_270():

    records = []

    feature_pattern = re.compile(
        r"(\d+):([+-]?\d+\.\d{6})"
    )

    for batch in range(1, 11):

        path = (
            DATA_DIR / "uci270"
            / f"batch{batch}.dat"
        )

        with open(
            path, "r", encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(
                file, start=1
            ):

                line = line.strip()

                if not line:
                    continue

                label, body = line.split(
                    maxsplit=1
                )

                gas_id, concentration = (
                    label.split(";")
                )

                values = np.zeros(
                    128, dtype=np.float32
                )

                try:
                    pairs = [
                        token.split(":")
                        for token in body.split()
                    ]

                    pairs = [
                        (int(i), float(v))
                        for i, v in pairs
                    ]

                except ValueError:
                    # Handle features with
                    # missing whitespace.
                    matches = list(
                        feature_pattern.finditer(body)
                    )

                    remainder = (
                        feature_pattern.sub("", body)
                    )

                    if remainder.strip():
                        raise ValueError(
                            f"Invalid format: "
                            f"{path}, line {line_number}"
                        )

                    pairs = [
                        (
                            int(m.group(1)),
                            float(m.group(2))
                        )
                        for m in matches
                    ]

                indices = [i for i, _ in pairs]

                if sorted(indices) != list(
                    range(1, 129)
                ):
                    raise ValueError(
                        f"Invalid feature indices: "
                        f"{path}, line {line_number}"
                    )

                for index, value in pairs:
                    values[index - 1] = value

                records.append([
                    batch,
                    int(gas_id),
                    float(concentration),
                    *values
                ])

    columns = [
        "batch",
        "gas_id",
        "concentration_ppm",
        *[
            f"F{i}"
            for i in range(1, 129)
        ]
    ]

    return pd.DataFrame(
        records,
        columns=columns
    )


# ==========================================
# 5. UNIFORM TIME GRID
# ==========================================

def uniform_grid(df, fs=100):

    if fs <= 0:
        raise ValueError("fs must be positive")

    df = df.sort_values(
        "time", kind="stable"
    )

    # Keep the last set point at a duplicate
    # timestamp and average sensor readings.

    aggregation = {
        c: "mean"
        if c in SENSOR_COLUMNS
        else "last"
        for c in df.columns
        if c != "time"
    }

    clean = df.groupby(
        "time", sort=True, as_index=False
    ).agg(aggregation)

    t = clean["time"].to_numpy()

    if len(t) < 2:
        raise ValueError("Insufficient timestamps")

    first = int(np.ceil(t[0] * fs - 1e-8))
    last = int(np.floor(t[-1] * fs + 1e-8))

    grid = np.arange(
        first, last + 1,
        dtype=np.float64
    ) / fs

    result = {"time": grid}

    for column in clean.columns:

        if column == "time":
            continue

        values = clean[column].to_numpy()

        if column in SENSOR_COLUMNS:

            # Linear interpolation for sensors.

            result[column] = np.interp(
                grid, t, values
            ).astype(np.float32)

        else:

            # Zero-order hold for gas set points.

            indices = np.searchsorted(
                t, grid + 1e-9,
                side="right"
            ) - 1

            indices = np.clip(
                indices, 0, len(t) - 1
            )

            result[column] = values[indices]

    return pd.DataFrame(result)


# ==========================================
# 6. CACHE UCI 322
# ==========================================

def cache_322(df, gas="CO"):

    # Input must already be anti-alias
    # filtered and decimated to 1 Hz.

    t = df["time"].to_numpy()

    if len(t) < 2 or not np.allclose(
        np.diff(t), 1.0, atol=1e-6, rtol=0
    ):
        raise ValueError(
            "Cache requires uniform 1 Hz data"
        )

    path = (
        CACHE_DIR
        / f"uci322_{gas.lower()}_1hz.npz"
    )

    np.savez_compressed(
        path,
        values=df.to_numpy(),
        columns=np.asarray(
            df.columns, dtype=str
        ),
        fs=1
    )

    print(f"Cache saved: {path}")

    return path


# ==========================================
# 7. DATASET VERIFICATION
# ==========================================

def main():

    print("=" * 55)
    print("EAS SPS - DATASET VERIFICATION")
    print("=" * 55)

    print(f"Data directory: {DATA_DIR}")

    # UCI 322

    print("\n[1] UCI 322")

    for gas in ("CO", "CH4"):

        df = load_322(gas)

        print(f"\nGas mixture: {gas} + C2H4")
        print("Shape:", df.shape)

        print(
            "Duration (seconds):",
            df["time"].max() - df["time"].min()
        )

        print(
            "Missing values:",
            df.isna().sum().sum()
        )

        print(
            "Sensor channels:",
            len(SENSOR_COLUMNS)
        )

        del df
        gc.collect()

    # UCI 308

    print("\n[2] UCI 308")

    raw, features = load_308()

    signal_columns = [
        c for c in raw.columns
        if c.startswith("dR_t")
    ]

    print("Raw shape:", raw.shape)
    print("Features shape:", features.shape)

    print(
        "Experiments:",
        raw["exp"].nunique()
    )

    print(
        "Sensor IDs:",
        raw["sensor"].nunique()
    )

    print(
        "Time points per sensor:",
        len(signal_columns)
    )

    exp = raw["exp"].iloc[0]

    time, signals = get_308_sample(
        raw, exp
    )

    print("Example experiment:", exp)
    print("Signal shape:", signals.shape)

    del raw, features, signals, time
    gc.collect()

    # UCI 270

    print("\n[3] UCI 270")

    drift = load_270()

    print("Data shape:", drift.shape)
    print("Total samples:", len(drift))
    print("Number of features:", 128)

    print(
        "Gas classes:",
        drift["gas_id"].nunique()
    )

    print(
        "Number of batches:",
        drift["batch"].nunique()
    )

    print("\nSamples per batch:")

    print(
        drift.groupby("batch").size()
    )

    print("\n" + "=" * 55)
    print("ALL DATASETS LOADED SUCCESSFULLY")
    print("=" * 55)


if __name__ == "__main__":
    main()

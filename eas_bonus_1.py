"""
EAS SPS 2026/2027
Bonus 5.1 - UCI270 Dataset Validation

Validate dataset, inspect sensor features,
and separate training and evaluation labels.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT, load_270

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = ROOT / "data" / "cache"

SEED = 2026

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene"
}

FEATURE_COLUMNS = [
    f"F{i}" for i in range(1, 129)
]

SENSOR_NAMES = [
    f"S{i}" for i in range(1, 17)
]

for folder in [RESULTS, FIGURES, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)


# 1. LOAD AND VALIDATE DATA

def validate_dataset(df):

    print("\n[Dataset Structure]")

    required = [
        "batch",
        "gas_id",
        "concentration_ppm"
    ] + FEATURE_COLUMNS

    missing = [
        key for key in required
        if key not in df.columns
    ]

    assert not missing, missing

    X = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float64
    )

    c = df["concentration_ppm"].to_numpy(
        dtype=np.float64
    )

    print("Dataset shape:", df.shape)
    print("Feature shape:", X.shape)
    print("Samples:", len(df))
    print("Features:", X.shape[1])

    assert len(df) == 13910
    assert X.shape == (13910, 128)

    assert set(df["batch"].unique()) == set(
        range(1, 11)
    )

    assert set(df["gas_id"].unique()) == set(
        range(1, 7)
    )

    assert np.isfinite(X).all()
    assert np.isfinite(c).all()
    assert np.all(c > 0)

    print("Missing values: PASS")
    print("Finite features: PASS")
    print("Positive concentration: PASS")
    print("Ten batches: PASS")
    print("Six gas codes: PASS")

    return X, c


# 2. GAS AND BATCH DISTRIBUTION

def summarize_metadata(df):

    metadata = df.copy()

    metadata["gas_name"] = (
        metadata["gas_id"].map(GAS_NAMES)
    )

    gas_summary = (
        metadata.groupby(
            ["gas_id", "gas_name"]
        )["concentration_ppm"]
        .agg(
            samples="size",
            minimum_ppm="min",
            maximum_ppm="max",
            unique_concentrations="nunique"
        )
        .reset_index()
    )

    batch_summary = (
        metadata.groupby("batch")
        .agg(
            samples=("gas_id", "size"),
            gas_count=("gas_id", "nunique")
        )
        .reset_index()
    )

    distribution = pd.crosstab(
        metadata["batch"],
        metadata["gas_name"]
    )

    distribution = distribution.reindex(
        index=range(1, 11),
        columns=list(GAS_NAMES.values()),
        fill_value=0
    )

    gas_summary.to_csv(
        RESULTS / "bonus_gas_summary.csv",
        index=False
    )

    batch_summary.to_csv(
        RESULTS / "bonus_batch_summary.csv",
        index=False
    )

    distribution.to_csv(
        RESULTS / "bonus_gas_batch_distribution.csv"
    )

    print("\n[Gas Metadata]")
    print(gas_summary.to_string(index=False))

    print("\n[Batch Metadata]")
    print(batch_summary.to_string(index=False))

    print("\n[Gas Distribution per Batch]")
    print(distribution.to_string())

    return gas_summary, batch_summary, distribution


# 3. INSPECT SENSOR FEATURE BLOCKS

def inspect_features(X, batch):

    # Inspect the first feature in every
    # eight-feature sensor block.
    # Its physical interpretation must
    # follow verified dataset documentation.

    blocks = X.reshape(-1, 16, 8)

    first_feature = blocks[:, :, 0]

    train_mask = batch <= 2

    X_train = first_feature[train_mask]

    records = []

    for i in range(16):

        x = X_train[:, i]

        positive = x[x > 0]

        records.append({
            "sensor": SENSOR_NAMES[i],
            "feature_index": 8*i+1,
            "minimum": float(x.min()),
            "maximum": float(x.max()),
            "median": float(np.median(x)),
            "positive_count": int(
                np.sum(x > 0)
            ),
            "zero_count": int(
                np.sum(x == 0)
            ),
            "negative_count": int(
                np.sum(x < 0)
            ),
            "positive_median": (
                float(np.median(positive))
                if len(positive)
                else None
            )
        })

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS /
        "bonus_sensor_feature_audit.csv",
        index=False
    )

    print("\n[Sensor Feature Audit]")
    print(
        table.round(6).to_string(index=False)
    )

    return table


# 4. DATA SPLIT AND CACHE

def prepare_cache(df, X, c):

    batch = df["batch"].to_numpy(
        dtype=np.int64
    )

    gas = df["gas_id"].to_numpy(
        dtype=np.int64
    )

    row_id = np.arange(len(df))

    labeled = batch <= 2
    unlabeled = batch >= 3

    train_ids = row_id[labeled]
    eval_ids = row_id[unlabeled]

    assert not np.intersect1d(
        train_ids, eval_ids
    ).size

    # Normalization statistics use
    # labeled-domain features only.

    mean = X[labeled].mean(axis=0)

    std = X[labeled].std(axis=0)

    std = np.maximum(std, 1e-8)

    X_norm = (X-mean)/std

    assert np.isfinite(X_norm).all()

    # Training cache includes labels from
    # batches 1-2 only.

    np.savez_compressed(
        CACHE / "uci270_bonus_train.npz",
        X=X[labeled],
        X_normalized=X_norm[labeled],
        concentration=c[labeled],
        log_concentration=np.log(c[labeled]),
        batch=batch[labeled],
        gas_id=gas[labeled],
        row_id=train_ids,
        feature_mean=mean,
        feature_std=std
    )

    # Adaptation cache does not contain
    # concentration labels.

    np.savez_compressed(
        CACHE / "uci270_bonus_unlabeled.npz",
        X=X[unlabeled],
        X_normalized=X_norm[unlabeled],
        batch=batch[unlabeled],
        gas_id=gas[unlabeled],
        row_id=eval_ids
    )

    # Evaluation labels are stored separately.
    # Never load this file in model training.

    np.savez_compressed(
        CACHE / "uci270_bonus_evaluation.npz",
        concentration=c[unlabeled],
        batch=batch[unlabeled],
        gas_id=gas[unlabeled],
        row_id=eval_ids
    )

    with np.load(
        CACHE / "uci270_bonus_unlabeled.npz"
    ) as f:

        assert "concentration" not in f.files
        assert "log_concentration" not in f.files

    print("\n[Data Split]")
    print("Labeled samples:", labeled.sum())
    print("Unlabeled samples:", unlabeled.sum())
    print("Total samples:", len(df))

    print("Train/evaluation overlap: NONE")
    print("Normalization: batches 1-2 only")
    print("Unlabeled cache has no labels: PASS")

    return {
        "labeled_samples": int(labeled.sum()),
        "unlabeled_samples": int(unlabeled.sum()),
        "labeled_batches": [1, 2],
        "unlabeled_batches": list(range(3, 11)),
        "normalization_batches": [1, 2]
    }


# 5. DATASET FIGURES

def plot_distribution(distribution):

    ax = distribution.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 6)
    )

    ax.set_xlabel("Batch")
    ax.set_ylabel("Number of samples")
    ax.set_title(
        "UCI270 gas distribution per batch"
    )

    ax.legend(
        title="Gas",
        ncol=3
    )

    ax.grid(axis="y", alpha=0.3)

    fig = ax.get_figure()
    fig.tight_layout()

    fig.savefig(
        FIGURES /
        "bonus_gas_batch_distribution.png",
        dpi=300
    )

    plt.close(fig)


def plot_feature_variation(df, X):

    blocks = X.reshape(-1, 16, 8)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 8)
    )

    for ax, sensor in zip(
        axes.flat, [0, 4, 8, 12]
    ):

        values = []

        for b in range(1, 11):

            mask = (
                df["batch"].to_numpy() == b
            )

            x = blocks[mask, sensor, 0]

            values.append(
                np.median(
                    np.log1p(np.abs(x))
                )
            )

        ax.plot(
            range(1, 11),
            values,
            marker="o"
        )

        ax.set_title(f"S{sensor+1}")
        ax.set_xlabel("Batch")
        ax.set_ylabel(
            "Median log(1+|first feature|)"
        )

        ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Batch-wise sensor feature variation"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES /
        "bonus_feature_variation.png",
        dpi=300
    )

    plt.close(fig)


# 6. MAIN PROGRAM

def main():

    np.random.seed(SEED)

    print("="*60)
    print("BONUS 5.1 - UCI270 DATASET VALIDATION")
    print("="*60)

    df = load_270()

    X, c = validate_dataset(df)

    gas_summary, batch_summary, distribution = (
        summarize_metadata(df)
    )

    audit = inspect_features(
        X,
        df["batch"].to_numpy()
    )

    split = prepare_cache(df, X, c)

    plot_distribution(distribution)
    plot_feature_variation(df, X)

    summary = {
        "dataset": "UCI270",
        "seed": SEED,
        "sample_count": len(df),
        "feature_count": 128,
        "sensor_count": 16,
        "features_per_sensor": 8,
        "batch_count": 10,
        "gas_count": 6,
        "gas_mapping": GAS_NAMES,
        "gas_mapping_source": (
            "EAS module, section 3.3, page 5"
        ),
        "gas_sample_counts": {
            str(int(row["gas_id"])):
            int(row["samples"])
            for _, row in gas_summary.iterrows()
        },
        "batch_sample_counts": {
            str(int(row["batch"])):
            int(row["samples"])
            for _, row in batch_summary.iterrows()
        },
        "concentration_min_ppm": float(c.min()),
        "concentration_max_ppm": float(c.max()),
        "nonfinite_features": int(
            np.sum(~np.isfinite(X))
        ),
        **split
    }

    with open(
        RESULTS / "bonus_dataset_summary.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            allow_nan=False
        )

    print("\n"+"="*60)
    print("BONUS DATASET VALIDATION RESULTS")
    print("="*60)

    keys = [
        "sample_count",
        "feature_count",
        "sensor_count",
        "batch_count",
        "gas_count",
        "concentration_min_ppm",
        "concentration_max_ppm",
        "labeled_samples",
        "unlabeled_samples",
        "nonfinite_features"
    ]

    for key in keys:
        print(f"{key}: {summary[key]}")

    print("\nDataset dimensions: PASS")
    print("Gas metadata audit: COMPLETED")
    print("Feature audit: COMPLETED")
    print("Label separation: PASS")
    print("Training performed: NO")

    print(
        "Saved: bonus_dataset_summary.json"
    )

    print("\nBONUS 5.1 COMPLETED")


if __name__ == "__main__":
    main()
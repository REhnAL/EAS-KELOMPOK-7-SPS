import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_bonus_3 import (
    ROOT,
    CACHE,
    RESULTS,
    MODELS,
    FIGURES,
    GAS_NAMES,
    GasRegressor,
    signed_log
)


# ==========================================================
# LOAD EVALUATION DATA
# ==========================================================

def load_evaluation_data():

    features = np.load(
        CACHE / "uci270_bonus_unlabeled.npz"
    )

    labels = np.load(
        CACHE / "uci270_bonus_evaluation.npz"
    )

    feature_ids = features["row_id"].reshape(-1)
    label_ids = labels["row_id"].reshape(-1)

    assert len(np.unique(feature_ids)) == len(feature_ids)
    assert len(np.unique(label_ids)) == len(label_ids)

    lookup = {
        int(row_id): i
        for i, row_id in enumerate(label_ids)
    }

    indices = np.array([
        lookup[int(row_id)]
        for row_id in feature_ids
    ])

    x = features["X"].astype(np.float64)

    batch = features["batch"].reshape(-1)

    gas = features["gas_id"].reshape(-1)

    concentration = (
        labels["concentration"]
        .reshape(-1)[indices]
        .astype(np.float64)
    )

    assert np.array_equal(
        feature_ids,
        label_ids[indices]
    )

    assert np.array_equal(
        batch,
        labels["batch"].reshape(-1)[indices]
    )

    assert np.array_equal(
        gas,
        labels["gas_id"].reshape(-1)[indices]
    )

    assert len(x) == 12221
    assert x.shape[1] == 128
    assert np.all(batch >= 3)
    assert np.all(batch <= 10)
    assert np.all(concentration > 0)
    assert np.isfinite(x).all()

    return {
        "X": x,
        "batch": batch,
        "gas_id": gas,
        "concentration": concentration,
        "row_id": feature_ids
    }


# ==========================================================
# LOAD FROZEN MODEL AND PREDICT
# ==========================================================

def predict_checkpoint(checkpoint_path, x):

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    x_mean = np.array(
        checkpoint["x_mean"],
        dtype=np.float64
    )

    x_std = np.array(
        checkpoint["x_std"],
        dtype=np.float64
    )

    xn = (
        signed_log(x) - x_mean
    ) / x_std

    xn = np.clip(xn, -10, 10)

    model = GasRegressor(
        checkpoint["c_mean"],
        checkpoint["c_std"]
    )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    assert not any(
        p.requires_grad
        for p in model.parameters()
    )

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(xn), 1024):

            xb = torch.tensor(
                xn[start:start + 1024],
                dtype=torch.float32
            )

            log_c = model(xb)

            predictions.append(
                log_c.numpy().astype(np.float64)
            )

    log_prediction = np.concatenate(
        predictions
    )

    prediction = np.exp(
        log_prediction
    )

    assert np.isfinite(prediction).all()
    assert np.all(prediction > 0)

    return prediction


# ==========================================================
# EVALUATION METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    error = predicted - actual

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    mae = np.mean(
        np.abs(error)
    )

    bias = np.mean(error)

    relative_rmse = 100 * np.sqrt(
        np.mean(
            (error / actual) ** 2
        )
    )

    normalized_rmse = (
        100 * rmse / np.mean(actual)
    )

    log_rmse = np.sqrt(
        np.mean(
            (
                np.log(predicted)
                - np.log(actual)
            ) ** 2
        )
    )

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    tolerance = (
        1e-12
        * max(np.sum(actual ** 2), 1.0)
    )

    if denominator > tolerance:

        r2 = 1.0 - (
            np.sum(error ** 2)
            / denominator
        )

    else:

        r2 = np.nan

    return {
        "samples": int(len(actual)),
        "rmse_ppm": float(rmse),
        "mae_ppm": float(mae),
        "bias_ppm": float(bias),
        "relative_rmse_percent": float(
            relative_rmse
        ),
        "normalized_rmse_percent": float(
            normalized_rmse
        ),
        "log_rmse": float(log_rmse),
        "r2": float(r2)
    }


# ==========================================================
# SYNTHETIC METRIC TEST
# ==========================================================

def metric_test():

    actual = np.array([
        10.0, 20.0, 30.0
    ])

    predicted = actual * 1.1

    metric = calculate_metrics(
        actual,
        predicted
    )

    assert np.isclose(
        metric["relative_rmse_percent"],
        10.0
    )

    perfect = calculate_metrics(
        actual,
        actual
    )

    assert perfect["rmse_ppm"] == 0

    assert perfect["r2"] == 1

    constant = calculate_metrics(
        np.ones(3),
        np.ones(3)
    )

    assert np.isnan(constant["r2"])

    print("Relative RMSE test: PASS")
    print("Perfect prediction test: PASS")
    print("Constant-target R2 test: PASS")


# ==========================================================
# AGGREGATION
# ==========================================================

def aggregate_metrics(table, group_columns):

    return (
        table.groupby(
            group_columns,
            as_index=False
        )
        .agg(
            seed_count=("seed", "nunique"),
            samples=("samples", "first"),

            mean_relative_rmse=(
                "relative_rmse_percent",
                "mean"
            ),

            std_relative_rmse=(
                "relative_rmse_percent",
                "std"
            ),

            mean_rmse_ppm=(
                "rmse_ppm",
                "mean"
            ),

            std_rmse_ppm=(
                "rmse_ppm",
                "std"
            ),

            mean_normalized_rmse=(
                "normalized_rmse_percent",
                "mean"
            ),

            mean_log_rmse=(
                "log_rmse",
                "mean"
            ),

            mean_r2=(
                "r2",
                "mean"
            ),

            mean_bias_ppm=(
                "bias_ppm",
                "mean"
            )
        )
    )


# ==========================================================
# MODEL COMPARISON
# ==========================================================

def compare_models(summary, index):

    comparison = summary.pivot(
        index=index,
        columns="model_type",
        values="mean_relative_rmse"
    ).reset_index()

    comparison.columns.name = None

    comparison = comparison.rename(
        columns={
            "data_only": "data_only_rmse",
            "physics_informed": "physics_rmse"
        }
    )

    denominator = comparison[
        "data_only_rmse"
    ].replace(0, np.nan)

    comparison["improvement_percent"] = 100 * (
        comparison["data_only_rmse"]
        - comparison["physics_rmse"]
    ) / denominator

    comparison["better_model"] = np.where(
        np.isclose(
            comparison["data_only_rmse"],
            comparison["physics_rmse"]
        ),
        "tie",
        np.where(
            comparison["physics_rmse"]
            < comparison["data_only_rmse"],
            "physics_informed",
            "data_only"
        )
    )

    return comparison


# ==========================================================
# FIGURE 1 - PER-GAS DRIFT PERFORMANCE
# ==========================================================

def plot_per_gas(summary):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(16, 9),
        constrained_layout=True
    )

    for gas_id, ax in zip(
        range(1, 7),
        axes.flat
    ):

        gas_data = summary[
            summary["gas_id"] == gas_id
        ]

        for model_type, label, color in [
            (
                "data_only",
                "Data-only",
                "tab:blue"
            ),
            (
                "physics_informed",
                "Physics-informed",
                "tab:green"
            )
        ]:

            group = (
                gas_data[
                    gas_data["model_type"]
                    == model_type
                ]
                .set_index("batch")
                .reindex(range(3, 11))
            )

            x = np.arange(3, 11)

            y = group[
                "mean_relative_rmse"
            ].to_numpy()

            std = group[
                "std_relative_rmse"
            ].fillna(0).to_numpy()

            ax.errorbar(
                x,
                y,
                yerr=std,
                marker="o",
                capsize=3,
                label=label,
                color=color
            )

        ax.set_title(
            GAS_NAMES[gas_id]
        )

        ax.set_xlabel("Batch")

        ax.set_ylabel(
            "Relative RMSE (%)"
        )

        ax.set_xticks(
            range(3, 11)
        )

        ax.grid(alpha=0.3)

        ax.legend(fontsize=8)

    fig.savefig(
        FIGURES / "bonus_test_per_gas.png",
        dpi=200
    )

    plt.close(fig)


# ==========================================================
# FIGURE 2 - OVERALL PERFORMANCE PER BATCH
# ==========================================================

def plot_overall(summary):

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for model_type, label, color in [
        (
            "data_only",
            "Data-only",
            "tab:blue"
        ),
        (
            "physics_informed",
            "Physics-informed",
            "tab:green"
        )
    ]:

        group = summary[
            summary["model_type"]
            == model_type
        ].sort_values("batch")

        ax.errorbar(
            group["batch"],
            group["mean_relative_rmse"],
            yerr=group[
                "std_relative_rmse"
            ].fillna(0),
            marker="o",
            linewidth=2,
            capsize=4,
            color=color,
            label=label
        )

    ax.set_xlabel("Batch")

    ax.set_ylabel(
        "Relative RMSE (%)"
    )

    ax.set_title(
        "Sensor Drift Compensation - All Gases"
    )

    ax.set_xticks(
        range(3, 11)
    )

    ax.grid(alpha=0.3)

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "bonus_test_overall.png",
        dpi=200
    )

    plt.close(fig)


# ==========================================================
# FIGURE 3 - IMPROVEMENT HEATMAP
# ==========================================================

def plot_improvement(comparison):

    matrix = comparison.pivot(
        index="gas_id",
        columns="batch",
        values="improvement_percent"
    ).reindex(
        index=range(1, 7),
        columns=range(3, 11)
    )

    values = matrix.to_numpy()

    finite = values[np.isfinite(values)]

    vmax = max(
        np.abs(finite).max()
        if len(finite) else 1.0,
        1.0
    )

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    cmap = plt.get_cmap(
        "RdYlGn"
    ).copy()

    cmap.set_bad("lightgray")

    image = ax.imshow(
        np.ma.masked_invalid(values),
        cmap=cmap,
        aspect="auto",
        vmin=-vmax,
        vmax=vmax
    )

    ax.set_xticks(
        np.arange(8)
    )

    ax.set_xticklabels(
        np.arange(3, 11)
    )

    ax.set_yticks(
        np.arange(6)
    )

    ax.set_yticklabels(
        list(GAS_NAMES.values())
    )

    for i in range(6):

        for j in range(8):

            value = values[i, j]

            label = (
                f"{value:.1f}%"
                if np.isfinite(value)
                else "N/A"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=9
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Relative RMSE improvement (%)"
    )

    ax.set_xlabel("Batch")

    ax.set_title(
        "Physics-Informed Improvement over Data-Only"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "bonus_improvement_heatmap.png",
        dpi=200
    )

    plt.close(fig)


# ==========================================================
# MAIN
# ==========================================================

def main():

    start = time.time()

    print("=" * 60)
    print("BONUS 5.5 - SENSOR DRIFT EVALUATION")
    print("=" * 60)

    print("\n[Metric Tests]")

    metric_test()

    data = load_evaluation_data()

    training = pd.read_csv(
        RESULTS / "bonus_grid_training.csv"
    )

    assert len(training) == 36

    assert not training[
        "late_batch_concentration_labels_used"
    ].any()

    assert training[
        ["gas_id", "model_type", "seed"]
    ].drop_duplicates().shape[0] == 36

    print("\n[Evaluation Dataset]")

    print(
        "Samples:",
        len(data["X"])
    )

    print("Batches: 3-10")
    print("Models:", len(training))
    print("Reference alignment: PASS")
    print("Optimizer: NONE")
    print("Model retraining: NO")

    records = []

    prediction_frames = []

    # ======================================================
    # EVALUATE ALL 36 MODELS
    # ======================================================

    for i, row in training.iterrows():

        gas_id = int(row["gas_id"])

        seed = int(row["seed"])

        model_type = row["model_type"]

        selected = (
            data["gas_id"] == gas_id
        )

        x = data["X"][selected]

        actual = data[
            "concentration"
        ][selected]

        batch = data["batch"][selected]

        row_ids = data["row_id"][selected]

        path = ROOT / row["checkpoint"]

        if not path.exists():

            path = (
                MODELS
                / f"{row['experiment']}.pt"
            )

        assert path.exists(), path

        predicted = predict_checkpoint(
            path,
            x
        )

        overall = calculate_metrics(
            actual,
            predicted
        )

        print(
            f"[{i + 1:02d}/36] "
            f"{GAS_NAMES[gas_id]} | "
            f"{model_type} | "
            f"seed={seed} | "
            f"Relative RMSE="
            f"{overall['relative_rmse_percent']:.3f}%"
        )

        prediction_frames.append(
            pd.DataFrame({
                "row_id": row_ids,
                "gas_id": gas_id,
                "gas_name": GAS_NAMES[gas_id],
                "batch": batch,
                "seed": seed,
                "model_type": model_type,
                "actual_ppm": actual,
                "predicted_ppm": predicted
            })
        )

        for b in range(3, 11):

            mask = batch == b

            if not mask.any():
                continue

            metrics = calculate_metrics(
                actual[mask],
                predicted[mask]
            )

            records.append({
                "gas_id": gas_id,
                "gas_name": GAS_NAMES[gas_id],
                "batch": b,
                "seed": seed,
                "model_type": model_type,
                **metrics
            })

    table = pd.DataFrame(records)

    predictions = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    seeds = sorted(
        training["seed"].unique()
    )

    expected_predictions = (
        12221 * 2 * len(seeds)
    )

    assert len(predictions) == expected_predictions

    per_seed_counts = predictions.groupby(
        ["model_type", "seed"]
    ).size()

    assert (
        per_seed_counts == 12221
    ).all()

    assert not predictions.duplicated(
        ["row_id", "model_type", "seed"]
    ).any()

    # ======================================================
    # PER-GAS AND PER-BATCH SUMMARY
    # ======================================================

    summary = aggregate_metrics(
        table,
        [
            "gas_id",
            "gas_name",
            "batch",
            "model_type"
        ]
    )

    comparison = compare_models(
        summary,
        [
            "gas_id",
            "gas_name",
            "batch"
        ]
    )

    # ======================================================
    # POOLED BATCH METRICS
    # ======================================================

    pooled_records = []

    for (
        batch,
        model_type,
        seed
    ), group in predictions.groupby(
        [
            "batch",
            "model_type",
            "seed"
        ]
    ):

        metrics = calculate_metrics(
            group["actual_ppm"].to_numpy(),
            group["predicted_ppm"].to_numpy()
        )

        pooled_records.append({
            "batch": int(batch),
            "model_type": model_type,
            "seed": int(seed),
            **metrics
        })

    pooled = pd.DataFrame(
        pooled_records
    )

    overall_summary = aggregate_metrics(
        pooled,
        ["batch", "model_type"]
    )

    overall_comparison = compare_models(
        overall_summary,
        ["batch"]
    )

    # ======================================================
    # OVERALL PER-GAS METRICS
    # ======================================================

    gas_records = []

    for (
        gas_id,
        model_type,
        seed
    ), group in predictions.groupby(
        [
            "gas_id",
            "model_type",
            "seed"
        ]
    ):

        metrics = calculate_metrics(
            group["actual_ppm"].to_numpy(),
            group["predicted_ppm"].to_numpy()
        )

        gas_records.append({
            "gas_id": int(gas_id),
            "gas_name": GAS_NAMES[int(gas_id)],
            "model_type": model_type,
            "seed": int(seed),
            **metrics
        })

    gas_summary = aggregate_metrics(
        pd.DataFrame(gas_records),
        [
            "gas_id",
            "gas_name",
            "model_type"
        ]
    )

    gas_comparison = compare_models(
        gas_summary,
        ["gas_id", "gas_name"]
    )

    # ======================================================
    # FAILURE ANALYSIS
    # ======================================================

    failures = comparison[
        comparison["improvement_percent"] < 0
    ].sort_values(
        "improvement_percent"
    )

    improved = comparison[
        comparison["improvement_percent"] > 0
    ]

    # ======================================================
    # SAVE RESULTS
    # ======================================================

    table.to_csv(
        RESULTS / "bonus_test_per_seed.csv",
        index=False
    )

    predictions.to_csv(
        RESULTS / "bonus_test_predictions.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "bonus_test_summary.csv",
        index=False
    )

    comparison.to_csv(
        RESULTS / "bonus_test_comparison.csv",
        index=False
    )

    pooled.to_csv(
        RESULTS / "bonus_test_batch_per_seed.csv",
        index=False
    )

    overall_summary.to_csv(
        RESULTS / "bonus_test_batch_summary.csv",
        index=False
    )

    overall_comparison.to_csv(
        RESULTS / "bonus_test_batch_comparison.csv",
        index=False
    )

    gas_comparison.to_csv(
        RESULTS / "bonus_test_gas_comparison.csv",
        index=False
    )

    failures.to_csv(
        RESULTS / "bonus_failure_analysis.csv",
        index=False
    )

    # ======================================================
    # VISUALIZATION
    # ======================================================

    plot_per_gas(summary)

    plot_overall(overall_summary)

    plot_improvement(comparison)

    # ======================================================
    # PRINT RESULTS
    # ======================================================

    print("\n[Per-Gas Comparison]")

    print(
        gas_comparison.round(4).to_string(
            index=False
        )
    )

    print("\n[Per-Batch Comparison]")

    print(
        overall_comparison.round(4).to_string(
            index=False
        )
    )

    print("\n[Largest Negative Improvements]")

    if len(failures):

        print(
            failures.head(5)
            .round(4)
            .to_string(index=False)
        )

    else:

        print("No negative improvement detected.")

    elapsed = time.time() - start

    result = {
        "evaluated_models": int(len(training)),
        "evaluation_samples": int(len(data["X"])),

        "evaluation_batches": list(range(3, 11)),

        "prediction_records": int(len(predictions)),

        "valid_gas_batch_combinations": int(
            len(comparison)
        ),

        "physics_improved_combinations": int(
            len(improved)
        ),

        "physics_worse_combinations": int(
            len(failures)
        ),

        "relative_rmse_definition": (
            "100 * sqrt(mean(((predicted-actual)/actual)^2))"
        ),

        "late_batch_features_used_in_physics_training": True,

        "late_batch_labels_used_in_training": False,

        "model_retrained": False,

        "evaluation_type": "transductive",

        "elapsed_seconds": float(elapsed)
    }

    with open(
        RESULTS / "bonus_results.json",
        "w"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    # ======================================================
    # FINAL CHECKS
    # ======================================================

    assert (
        summary["seed_count"] == len(seeds)
    ).all()

    assert np.isfinite(
        summary["mean_relative_rmse"]
    ).all()

    assert len(comparison) == 45

    print("\n" + "=" * 60)
    print("BONUS DRIFT EVALUATION RESULTS")
    print("=" * 60)

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\n[Validation]")

    print("36 models evaluated: PASS")
    print("12221 evaluation samples: PASS")
    print("Prediction alignment: PASS")
    print("Three seeds per configuration: PASS")
    print("Positive concentration predictions: PASS")
    print("Relative RMSE calculation: PASS")
    print("Missing gas-batch handling: PASS")
    print("Models frozen: PASS")
    print("Optimizer used: NO")
    print("Model retrained: NO")

    print("\nBONUS 5.5 COMPLETED")


if __name__ == "__main__":
    main()
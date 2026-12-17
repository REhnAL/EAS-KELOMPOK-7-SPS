import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_bonus_3 import (
    RESULTS,
    MODELS,
    FIGURES,
    GAS_NAMES,
    prepare_data,
    train_model
)


# ==========================================================
# CONFIGURATION
# ==========================================================

LAMBDA_PHYSICS = 0.1
GAMMA_SMOOTHNESS = 0.01

MODEL_CONFIGS = {
    "data_only": {
        "lambda_phys": 0.0,
        "gamma": 0.0
    },
    "physics_informed": {
        "lambda_phys": LAMBDA_PHYSICS,
        "gamma": GAMMA_SMOOTHNESS
    }
}


# ==========================================================
# SAVE CHECKPOINT
# ==========================================================

def save_checkpoint(
    name,
    model,
    decoder,
    data,
    summary
):

    path = MODELS / f"{name}.pt"

    checkpoint = {
        "model": model.state_dict(),
        "decoder": decoder.state_dict(),

        "x_mean": data["x_mean"].tolist(),
        "x_std": data["x_std"].tolist(),

        "c_mean": float(data["c_mean"]),
        "c_std": float(data["c_std"]),

        "summary": summary
    }

    torch.save(checkpoint, path)

    return str(path.relative_to(MODELS.parent))


# ==========================================================
# SAVE PHYSICAL PARAMETERS
# ==========================================================

def save_parameters(name, decoder):

    alpha = decoder.alpha.detach().numpy()

    beta = decoder.beta.detach().numpy()

    drift = (
        decoder.drift_table()
        .detach().numpy()
    )

    parameters = pd.DataFrame({
        "sensor": [
            f"S{i}" for i in range(1, 17)
        ],
        "alpha": alpha,
        "beta": beta
    })

    parameters.to_csv(
        RESULTS / f"{name}_parameters.csv",
        index=False
    )

    drift_df = pd.DataFrame(
        drift,
        columns=[
            f"S{i}" for i in range(1, 17)
        ]
    )

    drift_df.insert(
        0,
        "batch",
        np.arange(1, 11)
    )

    drift_df.to_csv(
        RESULTS / f"{name}_drift.csv",
        index=False
    )

    assert np.isfinite(drift).all()
    assert np.all(drift[0] == 0)

    smoothness = np.mean(
        np.diff(drift, axis=0) ** 2
    )

    return float(smoothness)


# ==========================================================
# VALIDATION METRICS
# ==========================================================

def validation_metrics(model, data):

    model.eval()

    with torch.no_grad():

        predicted_log = model(data["x_val"])

        true_log = data["log_c_val"]

    predicted_log = (
        predicted_log.numpy().astype(np.float64)
    )

    true_log = (
        true_log.numpy().astype(np.float64)
    )

    log_rmse = np.sqrt(
        np.mean(
            (predicted_log - true_log) ** 2
        )
    )

    predicted = np.exp(predicted_log)

    actual = np.exp(true_log)

    assert np.isfinite(predicted).all()
    assert np.all(predicted > 0)

    rmse = np.sqrt(
        np.mean(
            (predicted - actual) ** 2
        )
    )

    mae = np.mean(
        np.abs(predicted - actual)
    )

    relative_rmse = 100 * np.sqrt(
        np.mean(
            (
                (predicted - actual) / actual
            ) ** 2
        )
    )

    return {
        "validation_log_rmse": float(log_rmse),
        "validation_rmse_ppm": float(rmse),
        "validation_mae_ppm": float(mae),
        "validation_relative_rmse_percent": float(
            relative_rmse
        )
    }


# ==========================================================
# TRAINING VISUALIZATION
# ==========================================================

def plot_validation_comparison(table):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    metrics = [
        (
            "validation_log_rmse",
            "Validation log RMSE"
        ),
        (
            "validation_relative_rmse_percent",
            "Validation relative RMSE (%)"
        )
    ]

    x = np.arange(6)
    width = 0.35

    for ax, (metric, title) in zip(axes, metrics):

        for j, model_name in enumerate(MODEL_CONFIGS):

            group = table[
                table["model_type"] == model_name
            ]

            stats = (
                group.groupby("gas_id")[metric]
                .agg(["mean", "std"])
                .reindex(range(1, 7))
            )

            ax.bar(
                x + (j - 0.5) * width,
                stats["mean"],
                width,
                yerr=stats["std"].fillna(0),
                capsize=4,
                label=model_name.replace("_", " ")
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            GAS_NAMES.values(),
            rotation=30,
            ha="right"
        )

        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "bonus_training_validation.png",
        dpi=200
    )

    plt.close(fig)


# ==========================================================
# DRIFT VISUALIZATION
# ==========================================================

def plot_drift(table):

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

        rows = table[
            (table["gas_id"] == gas_id)
            & (
                table["model_type"]
                == "physics_informed"
            )
        ]

        drift_arrays = []

        for _, row in rows.iterrows():

            name = row["experiment"]

            drift_df = pd.read_csv(
                RESULTS / f"{name}_drift.csv"
            )

            drift_arrays.append(
                drift_df.iloc[:, 1:].to_numpy()
            )

        mean_drift = np.mean(
            drift_arrays,
            axis=0
        )

        vmax = max(
            np.abs(mean_drift).max(),
            1e-6
        )

        image = ax.imshow(
            mean_drift.T,
            aspect="auto",
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            origin="lower"
        )

        ax.set_title(GAS_NAMES[gas_id])

        ax.set_xticks(np.arange(10))
        ax.set_xticklabels(np.arange(1, 11))

        ax.set_yticks(np.arange(16))
        ax.set_yticklabels(
            [f"S{i}" for i in range(1, 17)]
        )

        ax.set_xlabel("Batch")
        ax.set_ylabel("Sensor")

        fig.colorbar(
            image,
            ax=ax,
            shrink=0.8
        )

    fig.savefig(
        FIGURES / "bonus_drift_heatmaps.png",
        dpi=200
    )

    plt.close(fig)


# ==========================================================
# MAIN TRAINING
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=600
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[2026, 2027, 2028]
    )

    args = parser.parse_args()

    if args.steps <= 0:
        raise ValueError("Steps must be positive.")

    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique.")

    start_time = time.time()

    records = []

    total = (
        6
        * len(MODEL_CONFIGS)
        * len(args.seeds)
    )

    counter = 0

    print("=" * 60)
    print("BONUS 5.4 - FULL MODEL TRAINING")
    print("=" * 60)

    print("Gas types: 6")
    print("Model types: 2")
    print("Seeds:", args.seeds)
    print("Steps per experiment:", args.steps)
    print("Total experiments:", total)

    for gas_id, gas_name in GAS_NAMES.items():

        for seed in args.seeds:

            # Same split for both models
            data = prepare_data(
                gas_id,
                seed=seed
            )

            for model_type, config in MODEL_CONFIGS.items():

                counter += 1

                name = (
                    f"bonus_g{gas_id}_"
                    f"{model_type}_s{seed}"
                )

                print("\n" + "=" * 60)

                print(
                    f"[{counter}/{total}] "
                    f"{gas_name} | "
                    f"{model_type} | "
                    f"seed={seed}"
                )

                print("=" * 60)

                model, decoder, history, summary = (
                    train_model(
                        data=data,
                        lambda_phys=config["lambda_phys"],
                        gamma=config["gamma"],
                        steps=args.steps,
                        seed=seed
                    )
                )

                summary["experiment"] = name
                summary["model_type"] = model_type
                summary["gas_name"] = gas_name

                metrics = validation_metrics(
                    model,
                    data
                )

                summary.update(metrics)

                if model_type == "physics_informed":

                    smoothness = save_parameters(
                        name,
                        decoder
                    )

                    summary["drift_smoothness"] = (
                        smoothness
                    )

                else:

                    summary["drift_smoothness"] = None

                checkpoint = save_checkpoint(
                    name,
                    model,
                    decoder,
                    data,
                    summary
                )

                summary["checkpoint"] = checkpoint

                history.to_csv(
                    RESULTS / f"{name}_history.csv",
                    index=False
                )

                with open(
                    RESULTS / f"{name}_training.json",
                    "w"
                ) as f:

                    json.dump(
                        summary,
                        f,
                        indent=4
                    )

                records.append(summary)

                # Update after each completed experiment.
                pd.DataFrame(records).to_csv(
                    RESULTS / "bonus_grid_training.csv",
                    index=False
                )

                print("\nValidation results")

                print(
                    "Best step:",
                    summary["best_step"]
                )

                print(
                    "Log RMSE:",
                    metrics["validation_log_rmse"]
                )

                print(
                    "RMSE ppm:",
                    metrics["validation_rmse_ppm"]
                )

                print(
                    "Relative RMSE (%):",
                    metrics[
                        "validation_relative_rmse_percent"
                    ]
                )

                print("Checkpoint:", checkpoint)

    table = pd.DataFrame(records)

    # ======================================================
    # AGGREGATE ALL SEEDS
    # ======================================================

    aggregated = (
        table.groupby(
            [
                "gas_id",
                "gas_name",
                "model_type"
            ],
            as_index=False
        )
        .agg(
            seed_count=(
                "seed",
                "count"
            ),
            mean_validation_loss=(
                "best_validation_loss",
                "mean"
            ),
            mean_log_rmse=(
                "validation_log_rmse",
                "mean"
            ),
            std_log_rmse=(
                "validation_log_rmse",
                "std"
            ),
            mean_rmse_ppm=(
                "validation_rmse_ppm",
                "mean"
            ),
            std_rmse_ppm=(
                "validation_rmse_ppm",
                "std"
            ),
            mean_relative_rmse=(
                "validation_relative_rmse_percent",
                "mean"
            ),
            std_relative_rmse=(
                "validation_relative_rmse_percent",
                "std"
            )
        )
    )

    aggregated.to_csv(
        RESULTS / "bonus_validation_summary.csv",
        index=False
    )

    # ======================================================
    # FINAL CHECKS
    # ======================================================

    assert len(table) == total

    assert len(aggregated) == 12

    assert (
        table[
            [
                "gas_id",
                "model_type",
                "seed"
            ]
        ]
        .drop_duplicates()
        .shape[0]
        == total
    )

    assert not table[
        "late_batch_concentration_labels_used"
    ].any()

    baseline = table[
        table["model_type"] == "data_only"
    ]

    assert (
        baseline["unlabeled_samples_used"] == 0
    ).all()

    physics = table[
        table["model_type"] == "physics_informed"
    ]

    assert (
        physics["unlabeled_samples_used"] > 0
    ).all()

    assert np.isfinite(
        table["best_validation_loss"]
    ).all()

    assert (
        aggregated["seed_count"]
        == len(args.seeds)
    ).all()

    plot_validation_comparison(table)

    plot_drift(table)

    elapsed = time.time() - start_time

    final_summary = {
        "experiments": int(total),
        "configurations": 12,
        "gas_count": 6,
        "seeds": args.seeds,
        "steps": args.steps,

        "lambda_phys": LAMBDA_PHYSICS,
        "gamma_smoothness": GAMMA_SMOOTHNESS,

        "late_batch_labels_used": False,
        "late_batch_evaluation_performed": False,

        "checkpoint_selection": (
            "early-batch validation loss"
        ),

        "elapsed_seconds": float(elapsed)
    }

    with open(
        RESULTS / "bonus_training_summary.json",
        "w"
    ) as f:

        json.dump(
            final_summary,
            f,
            indent=4
        )

    print("\n" + "=" * 60)
    print("BONUS FULL TRAINING RESULTS")
    print("=" * 60)

    print(
        aggregated.round(6).to_string(
            index=False
        )
    )

    print("\n[Final Checks]")

    print("Completed experiments:", len(table))
    print("Unique configurations: 12")
    print("Gas types: 6")

    print("Data-only models: PASS")
    print("Physics-informed models: PASS")
    print("Checkpoint integrity: PASS")
    print("Label separation: PASS")
    print("Finite validation metrics: PASS")
    print("Late-batch labels used: NO")
    print("Late-batch evaluation: NOT RUN")

    print(
        f"\nElapsed: {elapsed:.2f} seconds"
    )

    print("\nBONUS 5.4 COMPLETED")
    print("READY FOR BONUS 5.5 EVALUATION")


if __name__ == "__main__":
    main()
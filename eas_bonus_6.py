import json

import numpy as np
import pandas as pd
import torch

from eas_bonus_3 import (
    ROOT,
    RESULTS,
    MODELS,
    FIGURES
)

from eas_bonus_5 import (
    load_evaluation_data,
    calculate_metrics,
    predict_checkpoint
)


PASSED = 0
FAILED = 0


# ==========================================================
# VALIDATION HELPER
# ==========================================================

def check(condition, description):

    global PASSED, FAILED

    if bool(condition):

        PASSED += 1

        print(f"[PASS] {description}")

    else:

        FAILED += 1

        print(f"[FAIL] {description}")


# ==========================================================
# REQUIRED FILES
# ==========================================================

def validate_files():

    print("\n[Required Files]")

    result_files = [
        "bonus_dataset_summary.json",
        "bonus_ema_results.json",
        "bonus_smoke_results.json",
        "bonus_smoke_history.csv",
        "bonus_smoke_drift.csv",
        "bonus_grid_training.csv",
        "bonus_validation_summary.csv",
        "bonus_training_summary.json",
        "bonus_test_per_seed.csv",
        "bonus_test_predictions.csv",
        "bonus_test_summary.csv",
        "bonus_test_comparison.csv",
        "bonus_test_batch_per_seed.csv",
        "bonus_test_batch_summary.csv",
        "bonus_test_batch_comparison.csv",
        "bonus_test_gas_comparison.csv",
        "bonus_failure_analysis.csv",
        "bonus_results.json"
    ]

    figure_files = [
        "bonus_ema_step_response.png",
        "bonus_ema_frequency_response.png",
        "bonus_ema_resistance_transient.png",
        "bonus_ema_poles.png",
        "bonus_smoke_loss.png",
        "bonus_smoke_drift.png",
        "bonus_training_validation.png",
        "bonus_drift_heatmaps.png",
        "bonus_test_per_gas.png",
        "bonus_test_overall.png",
        "bonus_improvement_heatmap.png"
    ]

    for name in result_files:

        path = RESULTS / name

        check(
            path.exists()
            and path.stat().st_size > 0,
            name
        )

    for name in figure_files:

        path = FIGURES / name

        check(
            path.exists()
            and path.stat().st_size > 0,
            name
        )

    check(
        (MODELS / "bonus_smoke.pt").exists(),
        "Smoke checkpoint"
    )


# ==========================================================
# TRAINING GRID VALIDATION
# ==========================================================

def validate_training(training):

    print("\n[Training Integrity]")

    check(
        len(training) == 36,
        "36 training experiments"
    )

    combinations = training[
        ["gas_id", "model_type", "seed"]
    ].drop_duplicates()

    check(
        len(combinations) == 36,
        "36 unique experiments"
    )

    check(
        set(training["gas_id"]) == set(range(1, 7)),
        "All six gas types"
    )

    check(
        set(training["seed"]) == {
            2026, 2027, 2028
        },
        "All three seeds"
    )

    expected = {
        (g, m, s)
        for g in range(1, 7)
        for m in [
            "data_only",
            "physics_informed"
        ]
        for s in [2026, 2027, 2028]
    }

    actual = set(
        combinations.itertuples(
            index=False,
            name=None
        )
    )

    check(
        actual == expected,
        "Exact experiment grid"
    )

    check(
        not training[
            "late_batch_concentration_labels_used"
        ].any(),
        "Late-batch labels excluded from training"
    )

    check(
        np.isfinite(
            training["best_validation_loss"]
        ).all(),
        "Finite validation losses"
    )

    baseline = training[
        training["model_type"] == "data_only"
    ]

    physics = training[
        training["model_type"] == "physics_informed"
    ]

    check(
        len(baseline) == 18,
        "18 data-only experiments"
    )

    check(
        len(physics) == 18,
        "18 physics-informed experiments"
    )

    check(
        (baseline["lambda_phys"] == 0).all(),
        "Data-only physics weight is zero"
    )

    check(
        (baseline["unlabeled_samples_used"] == 0).all(),
        "Data-only excludes unlabeled features"
    )

    check(
        (physics["unlabeled_samples_used"] > 0).all(),
        "Physics model uses unlabeled features"
    )


# ==========================================================
# CHECKPOINT VALIDATION
# ==========================================================

def validate_checkpoints(training):

    print("\n[Checkpoint Integrity]")

    for _, row in training.iterrows():

        name = row["experiment"]

        path = MODELS / f"{name}.pt"

        if not path.exists():

            check(False, name)

            continue

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        summary = checkpoint["summary"]

        parameter_ok = all(
            torch.isfinite(value).all().item()
            for value in checkpoint["model"].values()
        )

        metadata_ok = (
            summary["gas_id"] == row["gas_id"]
            and summary["seed"] == row["seed"]
            and summary["model_type"]
            == row["model_type"]
            and not summary[
                "late_batch_concentration_labels_used"
            ]
        )

        drift_ok = True

        if row["model_type"] == "physics_informed":

            drift_path = (
                RESULTS / f"{name}_drift.csv"
            )

            if not drift_path.exists():

                drift_ok = False

            else:

                drift = pd.read_csv(
                    drift_path
                ).iloc[:, 1:].to_numpy()

                saved_drift = checkpoint[
                    "decoder"
                ]["delta_rest"].numpy()

                expected_drift = np.vstack([
                    np.zeros((1, 16)),
                    saved_drift
                ])

                drift_ok = (
                    drift.shape == (10, 16)
                    and np.all(drift[0] == 0)
                    and np.isfinite(drift).all()
                    and np.allclose(
                        drift,
                        expected_drift,
                        rtol=1e-6,
                        atol=1e-7
                    )
                )

        check(
            parameter_ok
            and metadata_ok
            and drift_ok,
            name
        )


# ==========================================================
# PREDICTION INTEGRITY
# ==========================================================

def validate_predictions(training):

    print("\n[Prediction Integrity]")

    data = load_evaluation_data()

    predictions = pd.read_csv(
        RESULTS / "bonus_test_predictions.csv"
    )

    check(
        len(predictions) == 73326,
        "73326 prediction records"
    )

    check(
        predictions["row_id"].nunique() == 12221,
        "12221 unique evaluation samples"
    )

    check(
        np.isfinite(
            predictions["predicted_ppm"]
        ).all(),
        "Finite concentration predictions"
    )

    check(
        (predictions["predicted_ppm"] > 0).all(),
        "Positive concentration predictions"
    )

    check(
        not predictions.duplicated([
            "row_id",
            "model_type",
            "seed"
        ]).any(),
        "No duplicate predictions"
    )

    reference = pd.DataFrame({
        "row_id": data["row_id"],
        "actual_reference": data["concentration"],
        "gas_reference": data["gas_id"],
        "batch_reference": data["batch"]
    })

    joined = predictions.merge(
        reference,
        on="row_id",
        how="left",
        validate="many_to_one"
    )

    check(
        np.allclose(
            joined["actual_ppm"],
            joined["actual_reference"]
        ),
        "Evaluation concentration references match"
    )

    check(
        np.array_equal(
            joined["gas_id"],
            joined["gas_reference"]
        ),
        "Gas identities match"
    )

    check(
        np.array_equal(
            joined["batch"],
            joined["batch_reference"]
        ),
        "Batch identities match"
    )

    # Reproduce all saved model predictions
    print("\n[Prediction Reproducibility]")

    for _, row in training.iterrows():

        gas_id = int(row["gas_id"])

        selected = (
            data["gas_id"] == gas_id
        )

        path = (
            MODELS
            / f"{row['experiment']}.pt"
        )

        estimated = predict_checkpoint(
            path,
            data["X"][selected]
        )

        saved = predictions[
            (predictions["gas_id"] == gas_id)
            & (
                predictions["model_type"]
                == row["model_type"]
            )
            & (
                predictions["seed"]
                == row["seed"]
            )
        ].set_index("row_id")

        saved = saved.loc[
            data["row_id"][selected]
        ]

        check(
            np.allclose(
                estimated,
                saved["predicted_ppm"],
                rtol=1e-6,
                atol=1e-6
            ),
            f"{row['experiment']}: predictions"
        )

    return predictions


# ==========================================================
# RECOMPUTE SAVED METRICS
# ==========================================================

def validate_metrics(predictions):

    print("\n[Metric Integrity]")

    saved = pd.read_csv(
        RESULTS / "bonus_test_per_seed.csv"
    )

    keys = [
        "gas_id",
        "batch",
        "model_type",
        "seed"
    ]

    recomputed = []

    for group_keys, group in predictions.groupby(keys):

        metrics = calculate_metrics(
            group["actual_ppm"].to_numpy(),
            group["predicted_ppm"].to_numpy()
        )

        record = dict(
            zip(keys, group_keys)
        )

        record.update(metrics)

        recomputed.append(record)

    rec = pd.DataFrame(recomputed)

    saved = saved.sort_values(keys)

    rec = rec.sort_values(keys)

    check(
        len(rec) == 270,
        "270 per-seed gas-batch evaluations"
    )

    check(
        np.array_equal(
            saved[keys].to_numpy(),
            rec[keys].to_numpy()
        ),
        "Metric group identities match"
    )

    for column in [
        "samples",
        "rmse_ppm",
        "mae_ppm",
        "bias_ppm",
        "relative_rmse_percent",
        "normalized_rmse_percent",
        "log_rmse",
        "r2"
    ]:

        check(
            np.allclose(
                saved[column],
                rec[column],
                rtol=1e-6,
                atol=1e-7,
                equal_nan=True
            ),
            f"Recomputed {column}"
        )

    comparison = pd.read_csv(
        RESULTS / "bonus_test_comparison.csv"
    )

    batch_comparison = pd.read_csv(
        RESULTS / "bonus_test_batch_comparison.csv"
    )

    gas_comparison = pd.read_csv(
        RESULTS / "bonus_test_gas_comparison.csv"
    )

    check(
        len(comparison) == 45,
        "45 valid gas-batch combinations"
    )

    check(
        len(batch_comparison) == 8,
        "Eight evaluation batches"
    )

    check(
        len(gas_comparison) == 6,
        "Six gas comparisons"
    )

    expected_improvement = 100 * (
        comparison["data_only_rmse"]
        - comparison["physics_rmse"]
    ) / comparison["data_only_rmse"]

    check(
        np.allclose(
            expected_improvement,
            comparison["improvement_percent"]
        ),
        "Improvement calculation"
    )

    return comparison, batch_comparison, gas_comparison


# ==========================================================
# IDENTIFIABILITY / DRIFT AMBIGUITY
# ==========================================================

def ambiguity_test():

    print("\n[Drift Identifiability Test]")

    rng = np.random.default_rng(2026)

    alpha = rng.normal(
        8.0, 0.2, 16
    )

    beta = rng.uniform(
        0.2, 1.0, 16
    )

    delta = rng.normal(
        0.0, 0.1, (10, 16)
    )

    delta[0] = 0

    # Preserve both labeled batches
    q = np.linspace(
        0, 0.8, 10
    )

    q[0] = 0
    q[1] = 0

    log_c = rng.uniform(
        1.0, 5.0, 10
    )

    original = (
        alpha[None, :]
        + delta
        + beta[None, :] * log_c[:, None]
    )

    # Alternative concentration and drift
    new_log_c = log_c + q

    new_delta = (
        delta
        - q[:, None] * beta[None, :]
    )

    transformed = (
        alpha[None, :]
        + new_delta
        + beta[None, :] * new_log_c[:, None]
    )

    max_error = float(
        np.max(
            np.abs(original - transformed)
        )
    )

    check(
        max_error < 1e-10,
        "Drift-concentration ambiguity verified"
    )

    check(
        np.all(new_delta[0] == 0),
        "Batch 1 reference remains fixed"
    )

    check(
        np.allclose(
            log_c[:2],
            new_log_c[:2]
        ),
        "Early-batch concentrations unchanged"
    )

    print(
        "Maximum invariance error:",
        max_error
    )

    print(
        "Batch 10 concentration multiplier:",
        float(np.exp(q[-1]))
    )

    return {
        "maximum_invariance_error": max_error,
        "ambiguity_verified": bool(
            max_error < 1e-10
        ),
        "early_labels_preserved": True,
        "batch1_reference_preserved": True,
        "batch10_concentration_multiplier": float(
            np.exp(q[-1])
        )
    }


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 60)
    print("BONUS 5.6 - FINAL VALIDATION")
    print("=" * 60)

    validate_files()

    training = pd.read_csv(
        RESULTS / "bonus_grid_training.csv"
    )

    validate_training(training)

    validate_checkpoints(training)

    predictions = validate_predictions(
        training
    )

    comparison, batch_comparison, gas_comparison = (
        validate_metrics(predictions)
    )

    ambiguity = ambiguity_test()

    improved_combinations = int(
        (
            comparison["improvement_percent"] > 0
        ).sum()
    )

    worse_combinations = int(
        (
            comparison["improvement_percent"] < 0
        ).sum()
    )

    improved_gases = int(
        (
            gas_comparison["improvement_percent"] > 0
        ).sum()
    )

    improved_batches = int(
        (
            batch_comparison["improvement_percent"] > 0
        ).sum()
    )

    summary = {
        "passed_checks": PASSED,
        "failed_checks": FAILED,
        "total_checks": PASSED + FAILED,

        "training_experiments": len(training),
        "evaluation_samples": 12221,
        "prediction_records": len(predictions),

        "valid_gas_batch_combinations": len(comparison),

        "physics_improved_combinations": (
            improved_combinations
        ),

        "physics_worse_combinations": (
            worse_combinations
        ),

        "physics_improved_gases": improved_gases,

        "physics_improved_batches": improved_batches,

        "ambiguity": ambiguity,

        "late_batch_labels_used_in_training": False,
        "model_retrained": False,

        "evaluation_type": "transductive",

        "validation_passed": FAILED == 0
    }

    with open(
        RESULTS / "bonus_final_validation.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print("\n" + "=" * 60)
    print("BONUS FINAL VALIDATION RESULTS")
    print("=" * 60)

    print("Passed:", PASSED)
    print("Failed:", FAILED)
    print("Total:", PASSED + FAILED)

    print("\n[Scientific Results]")

    print(
        "Physics improved gas-batch combinations:",
        f"{improved_combinations}/45"
    )

    print(
        "Physics improved gas types:",
        f"{improved_gases}/6"
    )

    print(
        "Physics improved batches:",
        f"{improved_batches}/8"
    )

    print(
        "Model ambiguity:",
        "VERIFIED"
        if ambiguity["ambiguity_verified"]
        else "FAILED"
    )

    print("Model retrained: NO")
    print("Evaluation type: transductive")

    print(
        "Saved: bonus_final_validation.json"
    )

    if FAILED == 0:

        print("\nBONUS VALIDATION PASSED")
        print("ALL BONUS TASKS COMPLETED")
        print("READY FOR FINAL PROJECT AUDIT")

    else:

        print("\nBONUS VALIDATION FAILED")
        print("Inspect failed checks.")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
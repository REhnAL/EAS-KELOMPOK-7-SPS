
"""
EAS SPS 2026/2027
Part 3.6 - Final P2 Validation

Validate files, checkpoints, experiment grid,
prediction caches and numerical consistency.

No retraining.
No test-based model selection.
"""

import json
from itertools import product

import numpy as np
import pandas as pd
import torch

from eas_data import ROOT

from eas_part3_1 import (
    prepare_p2_data,
    GasEstimator,
    predict,
    select_label_blocks,
    H
)

from eas_part3_2 import (
    FRACTIONS,
    LAMBDAS,
    SEEDS,
    experiment_name,
    config_key
)

from eas_part3_3 import calculate_metrics

from eas_part3_4 import effective_lag


MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

torch.set_num_threads(1)

CHECKS = []


# ==========================================
# 1. VALIDATION HELPER
# ==========================================

def check(name, condition):

    status = bool(condition)

    CHECKS.append({
        "name": name,
        "passed": status
    })

    print(
        f'[{"PASS" if status else "FAIL"}]'
        f" {name}"
    )

    return status


def check_file(path):

    return check(
        str(path.relative_to(ROOT)),
        path.is_file()
        and path.stat().st_size > 0
    )


def read_json(path):

    with open(path) as f:
        return json.load(f)


# ==========================================
# 2. REQUIRED OUTPUT FILES
# ==========================================

def validate_files():

    print("\n[Required Result Files]")

    required_results = [

        "p2_smoke_history.csv",
        "p2_smoke_training.json",

        "part3_grid_training.csv",

        "part3_grid_validation_summary.csv",

        "part3_validation_selection.json",

        "part3_physics_only_metrics.json",

        "part3_physics_only_predictions.npz",

        "part3_results.json",

        "part3_test_per_seed.csv",

        "part3_test_summary.csv",

        "part3_test_predictions.npz",

        "part3_selected_comparison.csv",

        "part3_report_table.csv"
    ]

    for name in required_results:
        check_file(RESULTS / name)

    print("\n[Required Figures]")

    required_figures = [

        "part3_smoke_loss.png",

        "part3_smoke_prediction.png",

        "part3_grid_validation_heatmap.png",

        "part3_physics_only_validation.png",

        "part3_physics_only_test.png",

        "part3_rmse_heatmap.png",

        "part3_r2_heatmap.png",

        "part3_lag_heatmap.png",

        "part3_test_1200s_f1p0.png",

        "part3_test_1200s_f0p1.png",

        "part3_test_1200s_f0p03.png",

        "part3_baseline_comparison.png",

        "part3_lambda_sensitivity.png",

        "part3_physics_tradeoff.png"
    ]

    for name in required_figures:
        check_file(FIGURES / name)


# ==========================================
# 3. GRID VALIDATION
# ==========================================

def validate_grid(grid):

    print("\n[Experiment Grid]")

    expected = set(
        product(
            FRACTIONS,
            LAMBDAS,
            SEEDS
        )
    )

    actual = set(

        grid[
            ["fraction", "lambda_phys", "seed"]
        ].itertuples(
            index=False,
            name=None
        )
    )

    check(
        "Total experiments = 45",
        len(grid) == 45
    )

    check(
        "All 45 combinations unique",
        len(actual) == 45
    )

    check(
        "Exact required experiment grid",
        actual == expected
    )

    groups = grid.groupby(
        ["fraction", "lambda_phys"]
    )["seed"].nunique()

    check(
        "Total configurations = 15",
        len(groups) == 15
    )

    check(
        "Three seeds per configuration",
        (groups == 3).all()
    )

    check(
        "All validation losses finite",
        np.isfinite(
            grid["best_validation_loss"]
        ).all()
    )

    check(
        "P1 frozen in all experiments",
        grid["p1_frozen"].all()
    )

    check(
        "No test optimization recorded",
        not grid[
            "test_used_for_optimization"
        ].any()
    )

    return expected


# ==========================================
# 4. VALIDATION-BASED MODEL SELECTION
# ==========================================

def validate_selection(grid, selection):

    print("\n[Validation Model Selection]")

    for fraction in FRACTIONS:

        selected = selection[
            f"{fraction:g}"
        ]

        rows = grid[
            np.isclose(
                grid["fraction"],
                fraction
            )
        ]

        grouped = rows.groupby(
            "lambda_phys"
        )["best_validation_loss"].mean()

        best_lambda = float(
            grouped.idxmin()
        )

        check(

            f"Fraction {fraction:g}: "
            "correct validation lambda",

            np.isclose(
                selected["best_lambda"],
                best_lambda
            )
        )

        check(

            f"Fraction {fraction:g}: "
            "three seeds recorded",

            sorted(selected["seeds"])
            == sorted(SEEDS)
        )

        check(

            f"Fraction {fraction:g}: "
            "validation mean consistent",

            np.isclose(
                selected[
                    "mean_validation_loss"
                ],
                grouped.min(),
                atol=1e-10
            )
        )


# ==========================================
# 5. CHECKPOINT AND LABEL VALIDATION
# ==========================================

def validate_checkpoints(data):

    print("\n[Checkpoint Integrity]")

    for fraction in FRACTIONS:

        for seed in SEEDS:

            expected_labels, expected_info = (
                select_label_blocks(
                    data["train"],
                    fraction,
                    seed
                )
            )

            for weight in LAMBDAS:

                name = experiment_name(
                    fraction,
                    weight,
                    seed
                )

                model_path = (
                    MODELS / f"{name}.pt"
                )

                history_path = (
                    RESULTS
                    / f"{name}_history.csv"
                )

                training_path = (
                    RESULTS
                    / f"{name}_training.json"
                )

                if not all(

                    p.is_file()

                    for p in [
                        model_path,
                        history_path,
                        training_path
                    ]
                ):

                    check(
                        f"{name}: files complete",
                        False
                    )

                    continue

                checkpoint = torch.load(

                    model_path,

                    map_location="cpu",

                    weights_only=True
                )

                summary = read_json(
                    training_path
                )

                history = pd.read_csv(
                    history_path
                )

                model = GasEstimator(

                    n_sensors=len(
                        data["channels"]
                    ),

                    half_window=H
                )

                model.load_state_dict(
                    checkpoint["model_state_dict"]
                )

                conditions = [

                    checkpoint["seed"] == seed,

                    np.isclose(
                        checkpoint["label_fraction"],
                        fraction
                    ),

                    np.isclose(
                        checkpoint["lambda_phys"],
                        weight
                    ),

                    checkpoint["channels"]
                    == data["channels"],

                    checkpoint["half_window"] == H,

                    len(history) == summary["steps"],

                    summary["p1_frozen"] is True,

                    summary[
                        "test_used_for_optimization"
                    ] is False,

                    summary["labels"][
                        "selected_block_ids"
                    ]
                    == expected_info[
                        "selected_block_ids"
                    ],

                    summary["labels"][
                        "labeled_samples"
                    ] == len(expected_labels),

                    torch.allclose(
                        checkpoint["y_mean"],
                        data["y_mean"]
                    ),

                    torch.allclose(
                        checkpoint["y_std"],
                        data["y_std"]
                    ),

                    torch.allclose(
                        checkpoint["residual_scale"],
                        data["residual_scale"]
                    ),

                    all(
                        torch.isfinite(p).all().item()
                        for p in model.parameters()
                    )
                ]

                check(
                    f"{name}: checkpoint and labels",
                    all(conditions)
                )


# ==========================================
# 6. PREDICTION CONSISTENCY
# ==========================================

def validate_predictions(
    data,
    predictions,
    detail
):

    print("\n[Prediction Integrity]")

    indices = data["test"]

    reference = data["c"][
        indices
    ].numpy()

    check(
        "Test timestamps match",
        np.array_equal(
            predictions["time"],
            data["time"][indices]
        )
    )

    check(
        "Test reference matches",
        np.allclose(
            predictions["reference"],
            reference
        )
    )

    check(
        "Test samples = 17983",
        len(indices) == 17983
    )

    for fraction in FRACTIONS:

        for weight in LAMBDAS:

            for seed in SEEDS:

                name = experiment_name(
                    fraction,
                    weight,
                    seed
                )

                prediction = predictions[name]

                score = calculate_metrics(

                    reference,

                    prediction
                )

                row = detail[
                    detail["experiment"] == name
                ].iloc[0]

                conditions = [

                    prediction.shape
                    == reference.shape,

                    np.isfinite(prediction).all(),

                    np.all(prediction >= 0),

                    np.allclose(

                        score["rmse_ppm"],

                        [
                            row["rmse_CO_ppm"],
                            row["rmse_C2H4_ppm"]
                        ],

                        atol=1e-6
                    ),

                    np.allclose(

                        score["r2"],

                        [
                            row["r2_CO"],
                            row["r2_C2H4"]
                        ],

                        atol=1e-6
                    )
                ]

                for gas, label in enumerate(
                    ["CO", "C2H4"]
                ):

                    lag, _ = effective_lag(

                        reference[:, gas],

                        prediction[:, gas]
                    )

                    conditions.append(

                        lag
                        == row[f"lag_{label}_s"]
                    )

                check(
                    f"{name}: prediction metrics",
                    all(conditions)
                )

    # Recompute selected checkpoint predictions
    # for the fixed representative seed.

    for fraction in FRACTIONS:

        name = experiment_name(
            fraction,
            0.0,
            2026
        )

        checkpoint = torch.load(

            MODELS / f"{name}.pt",

            map_location="cpu",

            weights_only=True
        )

        model = GasEstimator(

            n_sensors=len(data["channels"]),

            half_window=H
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        selected = indices[:128]

        recomputed = predict(

            model,

            data,

            selected
        ).numpy()

        check(

            f"{name}: checkpoint prediction "
            "reproducibility",

            np.allclose(
                recomputed,
                predictions[name][:128],
                atol=1e-5,
                rtol=1e-5
            )
        )


# ==========================================
# 7. FINAL JSON VALIDATION
# ==========================================

def validate_metrics(
    metrics,
    detail,
    predictions
):

    print("\n[Final JSON Metrics]")

    required_keys = {

        config_key(fraction, weight)

        for fraction in FRACTIONS

        for weight in LAMBDAS
    }

    required_keys.add("physics_only")

    check(
        "JSON contains all 15 configurations "
        "and physics-only",

        required_keys.issubset(
            metrics.keys()
        )
    )

    for fraction in FRACTIONS:

        for weight in LAMBDAS:

            key = config_key(
                fraction,
                weight
            )

            result = metrics[key]

            rows = detail[

                np.isclose(
                    detail["fraction"],
                    fraction
                )

                & np.isclose(
                    detail["lambda_phys"],
                    weight
                )
            ]

            conditions = [

                sorted(result["seeds"])
                == sorted(SEEDS),

                result["seed_count"] == 3
            ]

            for metric, columns in [

                (
                    "rmse_ppm",
                    [
                        "rmse_CO_ppm",
                        "rmse_C2H4_ppm"
                    ]
                ),

                (
                    "r2",
                    ["r2_CO", "r2_C2H4"]
                ),

                (
                    "lag_s",
                    ["lag_CO_s", "lag_C2H4_s"]
                )
            ]:

                values = rows[
                    columns
                ].to_numpy(dtype=float)

                conditions.extend([

                    np.isfinite(values).all(),

                    np.allclose(

                        result[metric],

                        values.mean(axis=0),

                        atol=1e-7
                    ),

                    np.allclose(

                        result[metric + "_std"],

                        values.std(
                            axis=0,
                            ddof=1
                        ),

                        atol=1e-7
                    )
                ])

            check(
                f"{key}: mean and SD consistent",
                all(conditions)
            )

    baseline = metrics["physics_only"]

    recomputed = calculate_metrics(

        predictions["reference"],

        predictions["physics_only"]
    )

    check(

        "Physics-only RMSE consistent",

        np.allclose(

            baseline["rmse_ppm"],

            recomputed["rmse_ppm"],

            atol=1e-7
        )
    )

    check(

        "Physics-only R2 consistent",

        np.allclose(

            baseline["r2"],

            recomputed["r2"],

            atol=1e-7
        )
    )

    check(

        "Test physics residual available",

        all(

            np.isfinite(
                result["mean_physics_objective"]
            )

            for result in metrics.values()
        )
    )


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

def main():

    print("=" * 60)

    print("PART 3.6 - FINAL P2 VALIDATION")

    print("=" * 60)

    validate_files()

    data = prepare_p2_data()

    check(

        "P1 parameters frozen",

        all(

            not p.requires_grad

            for p in data["physics"].parameters()
        )
    )

    grid = pd.read_csv(

        RESULTS / "part3_grid_training.csv"
    )

    detail = pd.read_csv(

        RESULTS / "part3_test_per_seed.csv"
    )

    summary = pd.read_csv(

        RESULTS / "part3_test_summary.csv"
    )

    selection = read_json(

        RESULTS
        / "part3_validation_selection.json"
    )

    metrics = read_json(

        RESULTS / "part3_results.json"
    )

    with np.load(

        RESULTS
        / "part3_test_predictions.npz"

    ) as f:

        predictions = {

            key: f[key]

            for key in f.files
        }

    validate_grid(grid)

    validate_selection(
        grid, selection
    )

    validate_checkpoints(data)

    validate_predictions(
        data,
        predictions,
        detail
    )

    validate_metrics(
        metrics,
        detail,
        predictions
    )

    check(

        "45 individual test evaluations",

        len(detail) == 45
    )

    check(

        "15 aggregated test configurations",

        len(summary) == 15
    )

    report = pd.read_csv(

        RESULTS / "part3_report_table.csv"
    )

    check(

        "Report table: 15 configurations "
        "+ physics-only",

        len(report) == 16
    )

    print("\n" + "=" * 60)

    print("P2 FINAL VALIDATION RESULTS")

    print("=" * 60)

    passed = sum(
        item["passed"]
        for item in CHECKS
    )

    failed = len(CHECKS) - passed

    result = {

        "passed": passed,

        "failed": failed,

        "total": len(CHECKS),

        "all_passed": failed == 0,

        "experiments": len(grid),

        "configurations": len(summary),

        "checks": CHECKS,

        "neural_network_retrained": False,

        "test_used_for_model_selection": False
    }

    with open(

        RESULTS
        / "part3_final_validation.json",

        "w"

    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )

    print("Passed:", passed)

    print("Failed:", failed)

    print("Total:", len(CHECKS))

    print("Experiments:", len(grid))

    print("Configurations:", len(summary))

    print("\n[Selected Lambda]")

    for fraction in FRACTIONS:

        print(

            f"Fraction {fraction:g}: "

            f"lambda = "

            f"{selection[f'{fraction:g}']['best_lambda']}"
        )

    print("\nNeural network retrained: NO")

    print("Test-based model selection: NO")

    if failed:

        print("\nP2 FINAL VALIDATION FAILED")

        raise SystemExit(1)

    print("\nPART 3.6 COMPLETED")

    print("PART 3 VALIDATION PASSED")

    print("READY FOR P3 CONTINUOUS-TIME PINN")


if __name__ == "__main__":

    main()

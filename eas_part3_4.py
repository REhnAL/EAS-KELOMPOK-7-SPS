
"""
EAS SPS 2026/2027
Part 3.4 - P2 Final Evaluation

Evaluate all 45 frozen estimators and
the physics-only baseline.

No retraining or test-based model selection.
"""

import json
import time
from itertools import product

import numpy as np
import pandas as pd
import torch

from eas_data import ROOT

from eas_part3_1 import (
    prepare_p2_data,
    GasEstimator,
    predict,
    physics_residual,
    H,
    GAS_SCALE
)

from eas_part3_2 import (
    FRACTIONS,
    LAMBDAS,
    SEEDS,
    experiment_name,
    config_key
)

from eas_part3_3 import calculate_metrics


# ==========================================
# 1. CONFIGURATION
# ==========================================

RESULTS = ROOT / "results"
MODELS = ROOT / "models"

GAS_NAMES = ["CO", "C2H4"]
MAX_LAG = 120

torch.set_num_threads(1)


# ==========================================
# 2. NORMALIZED CROSS CORRELATION
# ==========================================

def effective_lag(
    reference,
    prediction,
    max_lag=MAX_LAG
):

    x = np.asarray(
        reference, dtype=np.float64
    )

    y = np.asarray(
        prediction, dtype=np.float64
    )

    if len(x) != len(y):
        raise ValueError("Length mismatch")

    if len(x) <= max_lag + 30:
        raise ValueError("Signal too short")

    lags = np.arange(
        -max_lag,
        max_lag + 1
    )

    correlations = np.full(
        len(lags), np.nan
    )

    for i, lag in enumerate(lags):

        if lag > 0:

            a = x[:-lag]
            b = y[lag:]

        elif lag < 0:

            a = x[-lag:]
            b = y[:lag]

        else:

            a = x
            b = y

        a = a - a.mean()
        b = b - b.mean()

        denominator = np.sqrt(
            np.sum(a ** 2)
            * np.sum(b ** 2)
        )

        if denominator > 1e-12:

            correlations[i] = (
                np.sum(a * b)
                / denominator
            )

    if not np.isfinite(
        correlations
    ).any():

        return None, None

    maximum = np.nanmax(correlations)

    candidates = np.flatnonzero(
        np.isclose(
            correlations,
            maximum,
            atol=1e-10,
            rtol=0
        )
    )

    best = candidates[
        np.argmin(
            np.abs(lags[candidates])
        )
    ]

    return (
        int(lags[best]),
        float(correlations[best])
    )


def test_lag_function():

    rng = np.random.default_rng(2026)

    reference = rng.normal(
        size=2000
    )

    prediction = np.concatenate([

        np.zeros(15),

        reference[:-15]
    ])

    lag, corr = effective_lag(
        reference,
        prediction
    )

    print(
        "Synthetic expected lag: +15 s"
    )

    print(
        "Synthetic estimated lag:",
        lag
    )

    assert lag == 15

    assert corr > 0.99

    print("EFFECTIVE LAG TEST: PASS")


# ==========================================
# 3. LOAD FROZEN ESTIMATOR
# ==========================================

def load_estimator(
    data,
    fraction,
    lambda_phys,
    seed
):

    name = experiment_name(
        fraction,
        lambda_phys,
        seed
    )

    path = MODELS / f"{name}.pt"

    if not path.exists():

        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["seed"] == seed

    assert np.isclose(
        checkpoint["label_fraction"],
        fraction
    )

    assert np.isclose(
        checkpoint["lambda_phys"],
        lambda_phys
    )

    assert checkpoint["channels"] == (
        data["channels"]
    )

    assert checkpoint["half_window"] == H

    for key in [
        "y_mean",
        "y_std",
        "residual_scale"
    ]:

        assert torch.allclose(
            checkpoint[key],
            data[key]
        ), f"Normalization mismatch: {key}"

    assert torch.allclose(
        checkpoint["gas_scale"],
        GAS_SCALE
    )

    estimator = GasEstimator(
        n_sensors=len(data["channels"]),
        half_window=H
    )

    estimator.load_state_dict(
        checkpoint["model_state_dict"]
    )

    estimator.eval()

    for p in estimator.parameters():
        p.requires_grad_(False)

    return estimator, name, checkpoint


# ==========================================
# 4. TEST PHYSICS RESIDUAL
# ==========================================

@torch.no_grad()
def evaluate_physics(
    data,
    indices,
    prediction
):

    concentration = torch.as_tensor(
        prediction,
        dtype=torch.float32
    )

    residual = physics_residual(

        data["physics"],

        concentration,

        data["y"][indices],

        data["dy"][indices]
    )

    normalized = (
        residual
        / data["residual_scale"]
    )

    if not torch.isfinite(
        normalized
    ).all():

        raise RuntimeError(
            "Nonfinite physics residual"
        )

    mse = torch.mean(
        normalized ** 2
    ).item()

    per_sensor_rmse = torch.sqrt(

        torch.mean(
            residual ** 2,
            dim=0
        )

    ).cpu().numpy()

    return (
        float(mse),
        per_sensor_rmse.tolist()
    )


# ==========================================
# 5. EVALUATION METRICS
# ==========================================

def evaluate_prediction(
    data,
    indices,
    prediction
):

    reference = data["c"][
        indices
    ].numpy()

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    )

    if prediction.shape != reference.shape:

        raise RuntimeError(
            "Prediction shape mismatch"
        )

    if not np.isfinite(prediction).all():

        raise RuntimeError(
            "Nonfinite prediction"
        )

    if np.any(prediction < 0):

        raise RuntimeError(
            "Negative concentration"
        )

    score = calculate_metrics(
        reference,
        prediction
    )

    lags = []
    correlations = []

    for i in range(2):

        lag, corr = effective_lag(
            reference[:, i],
            prediction[:, i]
        )

        lags.append(lag)
        correlations.append(corr)

    physics_mse, residual_rmse = (
        evaluate_physics(
            data,
            indices,
            prediction
        )
    )

    score.update({

        "lag_s": lags,

        "maximum_cross_correlation":
            correlations,

        "mean_physics_objective":
            physics_mse,

        "residual_rmse_per_sensor":
            residual_rmse,

        "samples": len(indices),

        "max_lag_search_s": MAX_LAG
    })

    return score


# ==========================================
# 6. AGGREGATE METRICS ACROSS SEEDS
# ==========================================

def aggregate_scores(scores):

    result = {
        "seeds": SEEDS,
        "seed_count": len(scores)
    }

    vector_keys = [

        "rmse_ppm",
        "mae_ppm",
        "bias_ppm",
        "r2",
        "lag_s",
        "maximum_cross_correlation",
        "residual_rmse_per_sensor"
    ]

    for key in vector_keys:

        values = np.asarray(
            [s[key] for s in scores],
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise RuntimeError(
                f"Undefined test metric: {key}"
            )

        result[key] = (
            values.mean(axis=0).tolist()
        )

        result[f"{key}_std"] = (

            values.std(
                axis=0,
                ddof=1
            ).tolist()
        )

    values = np.asarray([

        s["mean_physics_objective"]

        for s in scores
    ])

    result["mean_physics_objective"] = (

        float(values.mean())
    )

    result["physics_objective_std"] = (

        float(values.std(ddof=1))
    )

    return result


# ==========================================
# 7. MAIN EVALUATION
# ==========================================

def main():

    print("=" * 60)

    print("PART 3.4 - P2 FINAL EVALUATION")

    print("=" * 60)

    clock = time.perf_counter()

    test_lag_function()

    data = prepare_p2_data()

    indices = data["test"]

    reference = data["c"][
        indices
    ].numpy()

    time_axis = data["time"][indices]

    assert len(indices) > 1200

    # Selection was established
    # using validation before test evaluation.

    with open(

        RESULTS
        / "part3_validation_selection.json"

    ) as f:

        selection = json.load(f)

    for fraction in FRACTIONS:

        chosen = selection[
            f"{fraction:g}"
        ]

        assert sorted(
            chosen["seeds"]
        ) == sorted(SEEDS)

        assert chosen["best_lambda"] in (
            LAMBDAS
        )

    grid = pd.read_csv(
        RESULTS / "part3_grid_training.csv"
    )

    expected = set(
        product(
            FRACTIONS,
            LAMBDAS,
            SEEDS
        )
    )

    observed = set(
        grid[
            ["fraction", "lambda_phys", "seed"]
        ].itertuples(
            index=False,
            name=None
        )
    )

    assert len(grid) == 45

    assert observed == expected

    frozen = all(

        not p.requires_grad

        for p in data["physics"].parameters()
    )

    assert frozen

    print("\n[Test Dataset]")

    print("Samples:", len(indices))

    print("P1 frozen:", frozen)

    print("Grid experiments:", len(grid))

    print("Optimizer: NONE")

    print("Validation selection verified")

    records = []

    aggregated = {}

    predictions_cache = {

        "time": time_axis,

        "reference": reference,

        "gas_names": np.asarray(
            GAS_NAMES
        )
    }

    number = 0

    # ======================================
    # EVALUATE 45 CHECKPOINTS
    # ======================================

    for fraction in FRACTIONS:

        for lambda_phys in LAMBDAS:

            scores = []

            key = config_key(
                fraction,
                lambda_phys
            )

            for seed in SEEDS:

                number += 1

                model, name, checkpoint = (
                    load_estimator(
                        data,
                        fraction,
                        lambda_phys,
                        seed
                    )
                )

                prediction = predict(

                    model,

                    data,

                    indices

                ).numpy()

                score = evaluate_prediction(

                    data,

                    indices,

                    prediction
                )

                scores.append(score)

                predictions_cache[name] = (
                    prediction
                )

                record = {

                    "experiment": name,

                    "fraction": fraction,

                    "lambda_phys":
                        lambda_phys,

                    "seed": seed,

                    "best_step":
                        checkpoint["best_step"],

                    "physics_objective":
                        score[
                            "mean_physics_objective"
                        ]
                }

                for i, gas in enumerate(
                    GAS_NAMES
                ):

                    record[
                        f"rmse_{gas}_ppm"
                    ] = score["rmse_ppm"][i]

                    record[
                        f"mae_{gas}_ppm"
                    ] = score["mae_ppm"][i]

                    record[
                        f"bias_{gas}_ppm"
                    ] = score["bias_ppm"][i]

                    record[
                        f"r2_{gas}"
                    ] = score["r2"][i]

                    record[
                        f"lag_{gas}_s"
                    ] = score["lag_s"][i]

                records.append(record)

                print(

                    f"[{number:02d}/45] "

                    f"f={fraction:g} | "

                    f"lambda={lambda_phys:g} | "

                    f"seed={seed} | "

                    f"RMSE CO="
                    f"{score['rmse_ppm'][0]:.3f} | "

                    f"C2H4="
                    f"{score['rmse_ppm'][1]:.3f} | "

                    f"Lag={score['lag_s']}",

                    flush=True
                )

            aggregated[key] = aggregate_scores(
                scores
            )

            aggregated[key].update({

                "fraction": fraction,

                "lambda_phys": lambda_phys,

                "samples": len(indices)
            })

    # ======================================
    # PHYSICS-ONLY BASELINE
    # ======================================

    print("\n[Physics-Only Baseline]")

    path = (

        RESULTS

        / "part3_physics_only_predictions.npz"
    )

    with np.load(path) as f:

        physics_prediction = f[
            "test_prediction"
        ]

        physics_reference = f[
            "test_reference"
        ]

        physics_time = f[
            "test_time"
        ]

    assert np.array_equal(
        physics_time,
        time_axis
    )

    assert np.allclose(
        physics_reference,
        reference
    )

    physics_score = evaluate_prediction(

        data,

        indices,

        physics_prediction
    )

    predictions_cache[
        "physics_only"
    ] = physics_prediction

    aggregated["physics_only"] = (
        physics_score
    )

    print(

        "RMSE ppm:",

        physics_score["rmse_ppm"]
    )

    print("R2:", physics_score["r2"])

    print("Lag s:", physics_score["lag_s"])

    # ======================================
    # SAVE PER-SEED RESULTS
    # ======================================

    detail = pd.DataFrame(records)

    assert len(detail) == 45

    detail.to_csv(

        RESULTS

        / "part3_test_per_seed.csv",

        index=False
    )

    # ======================================
    # SAVE AGGREGATED RESULTS
    # ======================================

    summary_records = []

    for fraction in FRACTIONS:

        for lambda_phys in LAMBDAS:

            key = config_key(
                fraction,
                lambda_phys
            )

            score = aggregated[key]

            row = {

                "fraction": fraction,

                "lambda_phys": lambda_phys,

                "seed_count":
                    score["seed_count"],

                "selected_by_validation":

                    lambda_phys == selection[
                        f"{fraction:g}"
                    ]["best_lambda"],

                "physics_objective":

                    score[
                        "mean_physics_objective"
                    ],

                "physics_objective_std":

                    score[
                        "physics_objective_std"
                    ]
            }

            for i, gas in enumerate(
                GAS_NAMES
            ):

                for metric, name in [

                    ("rmse_ppm", "rmse"),

                    ("mae_ppm", "mae"),

                    ("r2", "r2"),

                    ("lag_s", "lag")
                ]:

                    row[f"{name}_{gas}"] = (

                        score[metric][i]
                    )

                    row[
                        f"{name}_{gas}_std"
                    ] = score[
                        f"{metric}_std"
                    ][i]

            summary_records.append(row)

    summary = pd.DataFrame(
        summary_records
    )

    assert len(summary) == 15

    summary.to_csv(

        RESULTS

        / "part3_test_summary.csv",

        index=False
    )

    # ======================================
    # REQUIRED FINAL JSON
    # ======================================

    with open(

        RESULTS / "part3_results.json",

        "w"

    ) as f:

        json.dump(

            aggregated,

            f,

            indent=4,

            allow_nan=False
        )

    # ======================================
    # PREDICTION CACHE FOR PART 3.5
    # ======================================

    np.savez_compressed(

        RESULTS

        / "part3_test_predictions.npz",

        **predictions_cache
    )

    # ======================================
    # VALIDATION-SELECTED MODEL COMPARISON
    # ======================================

    comparison_records = []

    for fraction in FRACTIONS:

        selected_lambda = selection[
            f"{fraction:g}"
        ]["best_lambda"]

        baseline = aggregated[
            config_key(fraction, 0.0)
        ]

        selected = aggregated[
            config_key(
                fraction,
                selected_lambda
            )
        ]

        for i, gas in enumerate(
            GAS_NAMES
        ):

            base_rmse = baseline[
                "rmse_ppm"
            ][i]

            selected_rmse = selected[
                "rmse_ppm"
            ][i]

            improvement = 100 * (

                1 - selected_rmse
                / max(base_rmse, 1e-12)
            )

            comparison_records.append({

                "fraction": fraction,

                "gas": gas,

                "selected_lambda":
                    selected_lambda,

                "data_only_rmse":
                    base_rmse,

                "selected_rmse":
                    selected_rmse,

                "selected_rmse_std":

                    selected[
                        "rmse_ppm_std"
                    ][i],

                "physics_only_rmse":

                    physics_score[
                        "rmse_ppm"
                    ][i],

                "improvement_percent":
                    improvement
            })

    comparison = pd.DataFrame(
        comparison_records
    )

    comparison.to_csv(

        RESULTS

        / "part3_selected_comparison.csv",

        index=False
    )

    # ======================================
    # FINAL OUTPUT
    # ======================================

    print("\n" + "=" * 60)

    print("P2 TEST EVALUATION RESULTS")

    print("=" * 60)

    columns = [

        "fraction",

        "lambda_phys",

        "rmse_CO",

        "rmse_CO_std",

        "rmse_C2H4",

        "rmse_C2H4_std",

        "r2_CO",

        "r2_C2H4"
    ]

    print(

        summary[columns]

        .round(5)

        .to_string(index=False)
    )

    print("\n[Effective Lag Summary]")

    print(

        summary[[

            "fraction",

            "lambda_phys",

            "lag_CO",

            "lag_CO_std",

            "lag_C2H4",

            "lag_C2H4_std"

        ]]

        .round(3)

        .to_string(index=False)
    )

    print(

        "\n[Validation-Selected "
        "Model Comparison]"
    )

    print(

        comparison

        .round(5)

        .to_string(index=False)
    )

    print("\n[Physics-Only]")

    print(

        "RMSE ppm:",

        physics_score["rmse_ppm"]
    )

    print("R2:", physics_score["r2"])

    print("Lag s:", physics_score["lag_s"])

    print(

        "Physics objective:",

        physics_score[
            "mean_physics_objective"
        ]
    )

    print("\n[Final Evaluation Checks]")

    print("Evaluated models:", len(detail))

    print(

        "Aggregated configurations:",

        len(summary)
    )

    print("Seeds per configuration: 3")

    print("Physics-only baseline: INCLUDED")

    print("Test physics residual: EVALUATED")

    print("Model selection: VALIDATION ONLY")

    print("Neural network retrained: NO")

    print("P1 frozen:", frozen)

    print(

        "Elapsed:",

        f"{time.perf_counter() - clock:.2f} s"
    )

    print("\nSaved: part3_results.json")

    print("Saved: part3_test_per_seed.csv")

    print("Saved: part3_test_summary.csv")

    print("Saved: part3_test_predictions.npz")

    print("Saved: part3_selected_comparison.csv")

    print("\nPART 3.4 COMPLETED")


if __name__ == "__main__":

    main()

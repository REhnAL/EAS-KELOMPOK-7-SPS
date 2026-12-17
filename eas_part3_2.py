
"""
EAS SPS 2026/2027
Part 3.2 - P2 Grid Training

45 independent experiments:
3 label fractions x 5 lambdas x 3 seeds.

Validation-only model selection.
Automatic resume of completed experiments.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT

from eas_part3_1 import (
    prepare_p2_data,
    train_estimator,
    GasEstimator,
    validation_loss,
    run_tests,
    H
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

FRACTIONS = [1.0, 0.1, 0.03]

LAMBDAS = [
    0.0,
    0.001,
    0.01,
    0.1,
    1.0
]

SEEDS = [
    2026,
    2027,
    2028
]

STEPS = 1200

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

GRID_RESULTS = (
    RESULTS / "part3_grid_training.csv"
)

for folder in [MODELS, RESULTS, FIGURES]:
    folder.mkdir(exist_ok=True)

torch.set_num_threads(1)


# ==========================================
# 2. EXPERIMENT IDENTIFICATION
# ==========================================

def config_key(fraction, lambda_phys):

    return (
        f"{fraction:g}_"
        f"{lambda_phys:g}"
    )


def experiment_name(
    fraction,
    lambda_phys,
    seed
):

    f = str(fraction).replace(".", "p")
    l = str(lambda_phys).replace(".", "p")

    return f"p2_f{f}_l{l}_s{seed}"


def experiment_paths(name):

    return {
        "model":
            MODELS / f"{name}.pt",

        "history":
            RESULTS / f"{name}_history.csv",

        "summary":
            RESULTS / f"{name}_training.json"
    }


# ==========================================
# 3. RESUME COMPLETED EXPERIMENTS
# ==========================================

def completed_experiment(
    name,
    fraction,
    lambda_phys,
    seed,
    steps,
    data
):

    paths = experiment_paths(name)

    if not all(
        path.is_file()
        and path.stat().st_size > 0
        for path in paths.values()
    ):
        return None

    try:

        with open(paths["summary"]) as f:
            summary = json.load(f)

        checkpoint = torch.load(
            paths["model"],
            map_location="cpu",
            weights_only=True
        )

        history = pd.read_csv(
            paths["history"]
        )

        valid = all([

            summary["steps"] == steps,

            summary["seed"] == seed,

            np.isclose(
                summary["lambda_phys"],
                lambda_phys
            ),

            np.isclose(
                summary["labels"][
                    "requested_fraction"
                ],
                fraction
            ),

            checkpoint["seed"] == seed,

            np.isclose(
                checkpoint["lambda_phys"],
                lambda_phys
            ),

            np.isclose(
                checkpoint["label_fraction"],
                fraction
            ),

            checkpoint["channels"]
                == data["channels"],

            checkpoint["half_window"] == H,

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

            summary["p1_frozen"] is True,

            summary[
                "test_used_for_optimization"
            ] is False,

            len(history) == steps,

            np.isfinite(
                summary[
                    "best_validation_loss"
                ]
            )
        ])

        if not valid:
            return None

        model = GasEstimator(
            n_sensors=len(data["channels"]),
            half_window=H
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        score = validation_loss(
            model, data
        )

        if not np.isclose(
            score,
            summary["best_validation_loss"],
            atol=1e-7,
            rtol=1e-4
        ):
            return None

        return summary

    except Exception as error:

        print(
            "Resume validation failed:",
            error
        )

        return None


# ==========================================
# 4. EXPERIMENT RECORD
# ==========================================

def make_record(
    name,
    fraction,
    lambda_phys,
    seed,
    summary
):

    initial = summary[
        "initial_validation_loss"
    ]

    best = summary[
        "best_validation_loss"
    ]

    labels = summary["labels"]

    return {

        "experiment": name,

        "configuration":
            config_key(fraction, lambda_phys),

        "fraction": fraction,

        "lambda_phys": lambda_phys,

        "seed": seed,

        "actual_fraction":
            labels["actual_fraction"],

        "fraction_of_all_train_centers":
            labels[
                "fraction_of_all_train_centers"
            ],

        "selected_blocks":
            labels["selected_blocks"],

        "labeled_samples":
            labels["labeled_samples"],

        "steps":
            summary["steps"],

        "initial_validation_loss":
            initial,

        "best_validation_loss":
            best,

        "best_step":
            summary["best_step"],

        "validation_reduction_percent":
            100 * (
                1 - best
                / max(initial, 1e-30)
            ),

        "checkpoint":
            f"models/{name}.pt",

        "p1_frozen":
            summary["p1_frozen"],

        "test_used_for_optimization":
            False
    }


# ==========================================
# 5. SAVE PROGRESS
# ==========================================

def save_progress(records):

    df = pd.DataFrame(records)

    temporary = GRID_RESULTS.with_suffix(
        ".tmp"
    )

    df.to_csv(
        temporary,
        index=False
    )

    temporary.replace(GRID_RESULTS)

    return df


# ==========================================
# 6. AGGREGATE THREE SEEDS
# ==========================================

def aggregate_results(df):

    grouped = (

        df.groupby(
            ["fraction", "lambda_phys"],
            as_index=False
        )

        .agg(

            seed_count=(
                "seed", "nunique"
            ),

            mean_validation_loss=(
                "best_validation_loss",
                "mean"
            ),

            std_validation_loss=(
                "best_validation_loss",
                "std"
            ),

            mean_best_step=(
                "best_step", "mean"
            ),

            mean_labeled_samples=(
                "labeled_samples", "mean"
            )
        )
    )

    grouped.to_csv(
        RESULTS
        / "part3_grid_validation_summary.csv",
        index=False
    )

    return grouped


# ==========================================
# 7. VALIDATION HEATMAP
# ==========================================

def plot_heatmap(grouped):

    values = np.full(
        (len(FRACTIONS), len(LAMBDAS)),
        np.nan
    )

    deviations = values.copy()

    for i, fraction in enumerate(
        FRACTIONS
    ):

        for j, lambda_phys in enumerate(
            LAMBDAS
        ):

            selected = grouped[

                np.isclose(
                    grouped["fraction"],
                    fraction
                )

                & np.isclose(
                    grouped["lambda_phys"],
                    lambda_phys
                )
            ]

            if not selected.empty:

                values[i, j] = (
                    selected.iloc[0][
                        "mean_validation_loss"
                    ]
                )

                deviations[i, j] = (
                    selected.iloc[0][
                        "std_validation_loss"
                    ]
                )

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    image = ax.imshow(
        values,
        cmap="viridis_r",
        aspect="auto"
    )

    for i in range(len(FRACTIONS)):

        for j in range(len(LAMBDAS)):

            value = values[i, j]

            if np.isfinite(value):

                text = (
                    f"{value:.5f}\n"
                    f"SD {deviations[i,j]:.5f}"
                )

                color = (
                    "white"
                    if image.norm(value) > 0.5
                    else "black"
                )

            else:

                text = "Pending"
                color = "black"

            ax.text(
                j, i, text,
                ha="center",
                va="center",
                fontsize=9,
                color=color
            )

    ax.set_xticks(
        np.arange(len(LAMBDAS)),
        [f"{x:g}" for x in LAMBDAS]
    )

    ax.set_yticks(
        np.arange(len(FRACTIONS)),
        [f"{100*x:g}%" for x in FRACTIONS]
    )

    ax.set_xlabel(
        "Physics weight lambda"
    )

    ax.set_ylabel(
        "Label fraction"
    )

    ax.set_title(
        "P2 Validation MSE: "
        "Mean and SD Across 3 Seeds"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Normalized validation MSE"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES
        / "part3_grid_validation_heatmap.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. SELECT LAMBDA USING VALIDATION
# ==========================================

def select_validation_models(grouped):

    selected = {}

    for fraction in FRACTIONS:

        rows = grouped[

            np.isclose(
                grouped["fraction"],
                fraction
            )

            & (grouped["seed_count"] == 3)
        ]

        if len(rows) != len(LAMBDAS):

            raise RuntimeError(
                f"Incomplete grid: {fraction}"
            )

        best = rows.sort_values(
            "mean_validation_loss"
        ).iloc[0]

        selected[f"{fraction:g}"] = {

            "best_lambda":
                float(best["lambda_phys"]),

            "mean_validation_loss":
                float(
                    best["mean_validation_loss"]
                ),

            "std_validation_loss":
                float(
                    best["std_validation_loss"]
                ),

            "selection_metric":
                "mean normalized validation MSE",

            "seeds": SEEDS
        }

    with open(
        RESULTS
        / "part3_validation_selection.json",
        "w"
    ) as f:

        json.dump(
            selected,
            f,
            indent=4,
            allow_nan=False
        )

    return selected


# ==========================================
# 9. VERIFY LABEL CONSISTENCY
# ==========================================

def verify_label_consistency():

    for fraction in FRACTIONS:

        for seed in SEEDS:

            selected_blocks = []

            for lambda_phys in LAMBDAS:

                name = experiment_name(
                    fraction,
                    lambda_phys,
                    seed
                )

                path = experiment_paths(
                    name
                )["summary"]

                with open(path) as f:

                    summary = json.load(f)

                selected_blocks.append(
                    summary["labels"][
                        "selected_block_ids"
                    ]
                )

            if not all(
                ids == selected_blocks[0]
                for ids in selected_blocks
            ):

                raise RuntimeError(
                    "Label selection mismatch"
                )

    return True


# ==========================================
# 10. MAIN GRID TRAINING
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps",
        type=int,
        default=STEPS
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain all experiments"
    )

    args = parser.parse_args()

    if args.steps < 1:

        raise ValueError(
            "Steps must be positive"
        )

    print("=" * 60)

    print("PART 3.2 - P2 GRID TRAINING")

    print("=" * 60)

    data = prepare_p2_data()

    run_tests(data)

    configurations = [

        (fraction, lambda_phys, seed)

        for fraction in FRACTIONS

        for lambda_phys in LAMBDAS

        for seed in SEEDS
    ]

    total = len(configurations)

    print("\n[Grid Configuration]")

    print("Label fractions:", FRACTIONS)

    print("Physics weights:", LAMBDAS)

    print("Seeds:", SEEDS)

    print("Total experiments:", total)

    print(
        "Steps per experiment:",
        args.steps
    )

    print(
        "Resume enabled:",
        not args.force
    )

    print(
        "Test evaluation: DISABLED"
    )

    records = []

    trained_count = 0
    resumed_count = 0

    start_clock = time.perf_counter()

    for number, config in enumerate(
        configurations,
        start=1
    ):

        fraction, lambda_phys, seed = config

        name = experiment_name(
            fraction,
            lambda_phys,
            seed
        )

        print("\n" + "=" * 60)

        print(
            f"EXPERIMENT {number}/{total}"
        )

        print("=" * 60)

        print("Model:", name)

        print("Fraction:", fraction)

        print("Lambda:", lambda_phys)

        print("Seed:", seed)

        summary = None

        if not args.force:

            summary = completed_experiment(
                name,
                fraction,
                lambda_phys,
                seed,
                args.steps,
                data
            )

        if summary is not None:

            resumed_count += 1

            print(
                "STATUS: RESUMED "
                "(checkpoint verified)"
            )

        else:

            _, summary, _ = train_estimator(
                data,
                fraction=fraction,
                lambda_phys=lambda_phys,
                seed=seed,
                steps=args.steps,
                model_name=name
            )

            trained_count += 1

            print("STATUS: TRAINED")

        record = make_record(
            name,
            fraction,
            lambda_phys,
            seed,
            summary
        )

        records.append(record)

        save_progress(records)

        print(
            "Best validation MSE:",
            f"{record['best_validation_loss']:.8e}"
        )

        print(
            "Best iteration:",
            record["best_step"]
        )

        print(
            f"Progress: {number}/{total} "
            f"({100*number/total:.2f}%)"
        )

        elapsed = (
            time.perf_counter()
            - start_clock
        )

        print(
            "Elapsed:",
            f"{elapsed:.1f} s"
        )

    # ======================================
    # 11. FINAL GRID VALIDATION
    # ======================================

    df = save_progress(records)

    if len(df) != 45:

        raise RuntimeError(
            "Incomplete experiment grid"
        )

    if df["experiment"].nunique() != 45:

        raise RuntimeError(
            "Duplicate experiment IDs"
        )

    if not np.isfinite(
        df["best_validation_loss"]
    ).all():

        raise RuntimeError(
            "Nonfinite grid results"
        )

    if not df["p1_frozen"].all():

        raise RuntimeError(
            "P1 parameters not frozen"
        )

    if df[
        "test_used_for_optimization"
    ].any():

        raise RuntimeError(
            "Test optimization detected"
        )

    grouped = aggregate_results(df)

    if len(grouped) != 15:

        raise RuntimeError(
            "Expected 15 configurations"
        )

    if not (
        grouped["seed_count"] == 3
    ).all():

        raise RuntimeError(
            "Missing random seeds"
        )

    verify_label_consistency()

    plot_heatmap(grouped)

    selection = select_validation_models(
        grouped
    )

    # ======================================
    # 12. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("P2 GRID TRAINING RESULTS")

    print("=" * 60)

    print(
        grouped.round(7)
        .to_string(index=False)
    )

    print(
        "\n[Validation-Based Lambda Selection]"
    )

    for fraction, result in selection.items():

        print(
            f"Fraction {fraction} | "
            f"Best lambda "
            f"{result['best_lambda']:g} | "
            f"Mean validation MSE "
            f"{result['mean_validation_loss']:.8f}"
        )

    print("\n[Grid Validation]")

    print(
        "Experiments:",
        len(df),
        "/ 45"
    )

    print(
        "Configurations:",
        len(grouped),
        "/ 15"
    )

    print(
        "Seeds per configuration: 3"
    )

    print(
        "Newly trained:",
        trained_count
    )

    print(
        "Resumed:",
        resumed_count
    )

    print(
        "Same labels across lambda: PASS"
    )

    print(
        "P1 parameters frozen: YES"
    )

    print(
        "Test evaluation: NOT RUN"
    )

    print(
        "Test optimization: NO"
    )

    print(
        "\nSaved: part3_grid_training.csv"
    )

    print(
        "Saved: "
        "part3_grid_validation_summary.csv"
    )

    print(
        "Saved: "
        "part3_validation_selection.json"
    )

    print(
        "Saved: "
        "part3_grid_validation_heatmap.png"
    )

    print("\nPART 3.2 COMPLETED")


if __name__ == "__main__":

    main()

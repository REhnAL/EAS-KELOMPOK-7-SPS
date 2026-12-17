
"""
EAS SPS 2026/2027
Part 3.5 - Final P2 Visualization

All figures are generated from saved
test predictions and evaluation metrics.

No model retraining.
No test-based model selection.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT

from eas_part3_2 import (
    FRACTIONS,
    LAMBDAS,
    SEEDS,
    experiment_name,
    config_key
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

GASES = ["CO", "C2H4"]
WINDOW_SECONDS = 1200

# Fixed representative seed.
# Not selected using test performance.
PLOT_SEED = 2026


def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", name)


# ==========================================
# 1. LOAD RESULTS
# ==========================================

def load_results():

    with open(
        RESULTS / "part3_results.json"
    ) as f:
        metrics = json.load(f)

    with open(
        RESULTS / "part3_validation_selection.json"
    ) as f:
        selection = json.load(f)

    summary = pd.read_csv(
        RESULTS / "part3_test_summary.csv"
    )

    detail = pd.read_csv(
        RESULTS / "part3_test_per_seed.csv"
    )

    with np.load(
        RESULTS / "part3_test_predictions.npz"
    ) as f:

        predictions = {
            key: f[key]
            for key in f.files
        }

    assert len(summary) == 15
    assert len(detail) == 45
    assert len(predictions["time"]) == 17983

    for fraction in FRACTIONS:

        for weight in LAMBDAS:

            key = config_key(
                fraction, weight
            )

            assert key in metrics

            for seed in SEEDS:

                name = experiment_name(
                    fraction, weight, seed
                )

                assert name in predictions

    assert "physics_only" in predictions

    return (
        metrics,
        selection,
        summary,
        detail,
        predictions
    )


# ==========================================
# 2. GENERIC HEATMAP
# ==========================================

def metric_heatmap(
    metrics,
    metric,
    title,
    filename,
    cmap,
    unit="",
    decimals=2
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 5)
    )

    for gas, ax in enumerate(axes):

        values = np.zeros(
            (len(FRACTIONS), len(LAMBDAS))
        )

        deviations = values.copy()

        for i, fraction in enumerate(
            FRACTIONS
        ):

            for j, weight in enumerate(
                LAMBDAS
            ):

                key = config_key(
                    fraction, weight
                )

                values[i, j] = (
                    metrics[key][metric][gas]
                )

                deviations[i, j] = (
                    metrics[key][
                        metric + "_std"
                    ][gas]
                )

        image = ax.imshow(
            values,
            cmap=cmap,
            aspect="auto"
        )

        for i in range(len(FRACTIONS)):

            for j in range(len(LAMBDAS)):

                value = values[i, j]
                sd = deviations[i, j]

                text = (
                    f"{value:.{decimals}f}\n"
                    f"+/- {sd:.{decimals}f}"
                )

                rgba = image.cmap(
                    image.norm(value)
                )

                luminance = (
                    0.299 * rgba[0]
                    + 0.587 * rgba[1]
                    + 0.114 * rgba[2]
                )

                color = (
                    "white"
                    if luminance < 0.5
                    else "black"
                )

                ax.text(
                    j, i, text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=color
                )

        ax.set_xticks(
            range(len(LAMBDAS)),
            [f"{x:g}" for x in LAMBDAS]
        )

        ax.set_yticks(
            range(len(FRACTIONS)),
            [
                f"{100*x:g}%"
                for x in FRACTIONS
            ]
        )

        ax.set_xlabel("Physics weight lambda")
        ax.set_ylabel("Label fraction")
        ax.set_title(GASES[gas])

        fig.colorbar(
            image,
            ax=ax,
            label=unit or metric
        )

    fig.suptitle(
        title + " (mean +/- SD, 3 seeds)"
    )

    save_figure(fig, filename)


# ==========================================
# 3. FIXED 1200-S TEST WINDOW
# ==========================================

def plot_test_windows(
    predictions,
    selection
):

    t = predictions["time"]
    reference = predictions["reference"]

    # Fixed first 1200 s of test data.
    # Not chosen using estimation error.

    window = (
        t < t[0] + WINDOW_SECONDS
    )

    time_window = t[window]

    assert len(time_window) == 1200

    for fraction in FRACTIONS:

        weight = selection[
            f"{fraction:g}"
        ]["best_lambda"]

        data_name = experiment_name(
            fraction, 0.0, PLOT_SEED
        )

        selected_name = experiment_name(
            fraction, weight, PLOT_SEED
        )

        fig, axes = plt.subplots(
            2, 1,
            figsize=(13, 8),
            sharex=True
        )

        for gas, ax in enumerate(axes):

            ax.plot(
                time_window,
                reference[window, gas],
                color="black",
                linewidth=1.8,
                label="Chamber reference"
            )

            ax.plot(
                time_window,
                predictions[
                    data_name
                ][window, gas],
                linestyle="--",
                label="Data-only (lambda=0)"
            )

            if weight != 0:

                ax.plot(
                    time_window,
                    predictions[
                        selected_name
                    ][window, gas],
                    linewidth=1.2,
                    label=f"PINN (lambda={weight:g})"
                )

            ax.plot(
                time_window,
                predictions[
                    "physics_only"
                ][window, gas],
                linestyle=":",
                linewidth=1.3,
                label="Physics-only"
            )

            # Show variation across seeds
            # for the selected configuration.

            seed_predictions = np.stack([

                predictions[
                    experiment_name(
                        fraction,
                        weight,
                        seed
                    )
                ][window, gas]

                for seed in SEEDS
            ])

            lower = seed_predictions.min(
                axis=0
            )

            upper = seed_predictions.max(
                axis=0
            )

            ax.fill_between(
                time_window,
                lower,
                upper,
                alpha=0.12,
                label="Selected model: seed range"
            )

            ax.set_ylabel(
                f"{GASES[gas]} (ppm)"
            )

            ax.legend(
                loc="upper right",
                fontsize=8
            )

            ax.grid(alpha=0.3)

        axes[-1].set_xlabel("Time (s)")

        fig.suptitle(
            f"P2 test estimation: "
            f"{100*fraction:g}% labels | "
            f"Seed {PLOT_SEED}"
        )

        tag = str(
            fraction
        ).replace(".", "p")

        save_figure(
            fig,
            f"part3_test_1200s_f{tag}.png"
        )


# ==========================================
# 4. BASELINE COMPARISON
# ==========================================

def plot_baseline_comparison(
    metrics,
    selection
):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 6)
    )

    position = np.arange(
        len(FRACTIONS)
    )

    width = 0.25

    for gas, ax in enumerate(axes):

        data_mean = []
        data_sd = []

        selected_mean = []
        selected_sd = []

        for fraction in FRACTIONS:

            weight = selection[
                f"{fraction:g}"
            ]["best_lambda"]

            baseline = metrics[
                config_key(fraction, 0)
            ]

            selected = metrics[
                config_key(fraction, weight)
            ]

            data_mean.append(
                baseline["rmse_ppm"][gas]
            )

            data_sd.append(
                baseline["rmse_ppm_std"][gas]
            )

            selected_mean.append(
                selected["rmse_ppm"][gas]
            )

            selected_sd.append(
                selected["rmse_ppm_std"][gas]
            )

        physical = metrics[
            "physics_only"
        ]["rmse_ppm"][gas]

        ax.bar(
            position - width,
            data_mean,
            width,
            yerr=data_sd,
            capsize=3,
            label="Data-only"
        )

        ax.bar(
            position,
            selected_mean,
            width,
            yerr=selected_sd,
            capsize=3,
            label="Validation-selected"
        )

        ax.bar(
            position + width,
            [physical] * len(FRACTIONS),
            width,
            label="Physics-only"
        )

        ax.set_xticks(
            position,
            [
                f"{100*x:g}%"
                for x in FRACTIONS
            ]
        )

        ax.set_xlabel("Label fraction")
        ax.set_ylabel("RMSE (ppm)")
        ax.set_title(GASES[gas])
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Test RMSE: data-only, selected "
        "estimator and physics-only"
    )

    save_figure(
        fig,
        "part3_baseline_comparison.png"
    )


# ==========================================
# 5. LAMBDA SENSITIVITY
# ==========================================

def plot_lambda_sensitivity(metrics):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    x = np.arange(len(LAMBDAS))

    for gas in range(2):

        for row, metric in enumerate(
            ["rmse_ppm", "lag_s"]
        ):

            ax = axes[row, gas]

            for fraction in FRACTIONS:

                values = []
                deviations = []

                for weight in LAMBDAS:

                    score = metrics[
                        config_key(
                            fraction, weight
                        )
                    ]

                    values.append(
                        score[metric][gas]
                    )

                    deviations.append(
                        score[
                            metric + "_std"
                        ][gas]
                    )

                ax.errorbar(
                    x,
                    values,
                    yerr=deviations,
                    marker="o",
                    capsize=3,
                    label=f"{100*fraction:g}% labels"
                )

            ax.set_xticks(
                x,
                [
                    f"{v:g}"
                    for v in LAMBDAS
                ]
            )

            ax.set_xlabel("Lambda")

            ax.set_ylabel(
                "RMSE (ppm)"
                if row == 0
                else "Effective lag (s)"
            )

            ax.set_title(
                f"{GASES[gas]}: {metric}"
            )

            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

    fig.suptitle(
        "Accuracy-latency trade-off"
    )

    save_figure(
        fig,
        "part3_lambda_sensitivity.png"
    )


# ==========================================
# 6. PHYSICS RESIDUAL VS ACCURACY
# ==========================================

def plot_physics_tradeoff(detail):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    for gas, ax in zip(
        GASES, axes
    ):

        for fraction in FRACTIONS:

            selected = detail[
                np.isclose(
                    detail["fraction"],
                    fraction
                )
            ]

            ax.scatter(
                selected["physics_objective"],
                selected[f"rmse_{gas}_ppm"],
                label=f"{100*fraction:g}% labels",
                alpha=0.75
            )

        ax.set_xlabel(
            "Normalized physics residual MSE"
        )

        ax.set_ylabel("Test RMSE (ppm)")
        ax.set_title(gas)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Physics consistency versus "
        "concentration estimation accuracy"
    )

    save_figure(
        fig,
        "part3_physics_tradeoff.png"
    )


# ==========================================
# 7. REPORT-READY TABLE
# ==========================================

def save_report_table(
    metrics,
    selection
):

    records = []

    for fraction in FRACTIONS:

        for weight in LAMBDAS:

            score = metrics[
                config_key(
                    fraction, weight
                )
            ]

            row = {

                "Label fraction":
                    f"{100*fraction:g}%",

                "Lambda": f"{weight:g}",

                "Selected by validation":

                    weight == selection[
                        f"{fraction:g}"
                    ]["best_lambda"]
            }

            for gas, name in enumerate(
                GASES
            ):

                for metric, label, precision in [

                    ("rmse_ppm", "RMSE ppm", 3),

                    ("r2", "R2", 4),

                    ("lag_s", "Lag s", 2)
                ]:

                    mean = score[metric][gas]

                    sd = score[
                        metric + "_std"
                    ][gas]

                    row[
                        f"{name} {label}"
                    ] = (
                        f"{mean:.{precision}f}"
                        f" +/- {sd:.{precision}f}"
                    )

            row["Physics MSE"] = (

                f"{score['mean_physics_objective']:.4f}"

                " +/- "

                f"{score['physics_objective_std']:.4f}"
            )

            records.append(row)

    # Physics-only has no random seeds,
    # so no standard deviation is reported.

    baseline = metrics["physics_only"]

    row = {

        "Label fraction": "Physics-only",

        "Lambda": "N/A",

        "Selected by validation": False
    }

    for gas, name in enumerate(GASES):

        row[f"{name} RMSE ppm"] = (
            f"{baseline['rmse_ppm'][gas]:.3f}"
        )

        row[f"{name} R2"] = (
            f"{baseline['r2'][gas]:.4f}"
        )

        row[f"{name} Lag s"] = (
            f"{baseline['lag_s'][gas]:.2f}"
        )

    row["Physics MSE"] = (
        f"{baseline['mean_physics_objective']:.4f}"
    )

    records.append(row)

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS / "part3_report_table.csv",
        index=False
    )

    print("\n[Report Table]")

    print(table.to_string(index=False))


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)

    print("PART 3.5 - FINAL P2 VISUALIZATION")

    print("=" * 60)

    (
        metrics,
        selection,
        summary,
        detail,
        predictions
    ) = load_results()

    print("Configurations:", len(summary))
    print("Models:", len(detail))
    print("Representative seed:", PLOT_SEED)

    print(
        "Test plot interval:",
        predictions["time"][0],
        "to",
        predictions["time"][1199],
        "s"
    )

    metric_heatmap(
        metrics,
        metric="rmse_ppm",
        title="Test RMSE",
        filename="part3_rmse_heatmap.png",
        cmap="viridis_r",
        unit="RMSE (ppm)",
        decimals=3
    )

    metric_heatmap(
        metrics,
        metric="r2",
        title="Test R2",
        filename="part3_r2_heatmap.png",
        cmap="viridis",
        unit="R2",
        decimals=3
    )

    metric_heatmap(
        metrics,
        metric="lag_s",
        title="Effective lag",
        filename="part3_lag_heatmap.png",
        cmap="coolwarm",
        unit="Lag (s)",
        decimals=2
    )

    plot_test_windows(
        predictions,
        selection
    )

    plot_baseline_comparison(
        metrics,
        selection
    )

    plot_lambda_sensitivity(metrics)

    plot_physics_tradeoff(detail)

    save_report_table(
        metrics,
        selection
    )

    print("\n" + "=" * 60)

    print("P2 VISUALIZATION SUMMARY")

    print("=" * 60)

    required = [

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

    for filename in required:

        path = FIGURES / filename

        assert path.is_file()

        assert path.stat().st_size > 0

        print("[PASS]", filename)

    print("\nFigures:", len(required), "/ 9")

    print("Report table: SAVED")

    print("Neural network retrained: NO")

    print("Test-based model selection: NO")

    print("\nPART 3.5 COMPLETED")


if __name__ == "__main__":

    main()

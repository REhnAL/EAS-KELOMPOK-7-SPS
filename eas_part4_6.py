
"""
EAS SPS 2026/2027
Part 4.6 - Cross-Class P3 Identification

- Select three distinct concentration classes.
- Reuse existing compatible experiments.
- Evaluate frequency consistency.
- Calculate coefficient of variation.
- Export final part4_results.json.
- Optional full-duration tau sensitivity.
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from eas_data import ROOT, load_308

from eas_part4_4 import (
    run_full_experiment,
    experiment_name
)

from eas_part4_5 import validate_frequency

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

BASE_EXP = 102
STEPS = 3000
TAU_MIN = 0.5
LAMBDA_PHYS = 0.1
SEED = 2026


# 1. JSON HELPERS

def read_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(
            data, f,
            indent=4,
            allow_nan=False
        )


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(
        FIGURES / name,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)
    print("Saved:", name)


# 2. SELECT THREE DIFFERENT CLASSES

def select_samples():

    raw, _ = load_308()

    columns = [
        "exp", "gas",
        "ace_conc", "eth_conc"
    ]

    metadata = (
        raw[columns]
        .drop_duplicates()
        .sort_values("exp")
        .reset_index(drop=True)
    )

    assert metadata["exp"].is_unique

    metadata["ace_conc"] = pd.to_numeric(
        metadata["ace_conc"]
    )

    metadata["eth_conc"] = pd.to_numeric(
        metadata["eth_conc"]
    )

    assert np.isfinite(
        metadata[
            ["ace_conc", "eth_conc"]
        ].to_numpy()
    ).all()

    baseline = metadata.loc[
        metadata["exp"] == BASE_EXP
    ]

    assert len(baseline) == 1

    first = baseline.iloc[0]

    def class_key(row):
        return (
            float(row["ace_conc"]),
            float(row["eth_conc"])
        )

    selected = [first]

    used_classes = {class_key(first)}
    used_gases = {str(first["gas"])}

    # Prefer different gas categories,
    # then distinct concentration pairs.
    # Selection never uses fitting scores.

    for require_new_gas in [True, False]:

        for _, row in metadata.iterrows():

            if len(selected) == 3:
                break

            key = class_key(row)
            gas = str(row["gas"])

            if key in used_classes:
                continue

            if (
                require_new_gas
                and gas in used_gases
            ):
                continue

            selected.append(row)
            used_classes.add(key)
            used_gases.add(gas)

    assert len(selected) == 3
    assert len(used_classes) == 3

    records = []

    for row in selected:

        exp = int(row["exp"])
        ace = float(row["ace_conc"])
        eth = float(row["eth_conc"])

        label = (
            f"exp{exp}_ace{ace:g}_eth{eth:g}"
        )

        records.append({
            "exp": exp,
            "gas": str(row["gas"]),
            "ace_conc": ace,
            "eth_conc": eth,
            "sample_label": label
        })

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS / "part4_selected_samples.csv",
        index=False
    )

    print("\n[Selected UCI308 Samples]")
    print(table.to_string(index=False))

    print(
        "Distinct classes:",
        len(used_classes)
    )

    return records


# 3. REUSE OR TRAIN MODEL

def get_experiment(
    exp,
    tau_min=TAU_MIN,
    steps=STEPS,
    lambda_phys=LAMBDA_PHYS
):

    name = experiment_name(
        exp, tau_min, lambda_phys
    )

    training_path = (
        RESULTS / f"{name}_training.json"
    )

    prediction_path = (
        RESULTS / f"{name}_predictions.npz"
    )

    checkpoint_path = (
        MODELS / f"{name}.pt"
    )

    history_path = (
        RESULTS / f"{name}_history.csv"
    )

    frequency_path = (
        RESULTS / f"{name}_frequency.json"
    )

    reuse = all(
        p.exists() and p.stat().st_size > 0
        for p in [
            training_path,
            prediction_path,
            checkpoint_path,
            history_path
        ]
    )

    if reuse:

        training = read_json(training_path)

        reuse = (
            training["exp"] == exp
            and training["steps"] == steps
            and training["seed"] == SEED
            and training["samples"] == 1500
            and training.get(
                "full_duration_training", False
            )
            and np.isclose(
                training["tau_min_s"],
                tau_min
            )
            and np.isclose(
                training["lambda_phys"],
                lambda_phys
            )
        )

        if reuse:
            with np.load(prediction_path) as f:

                required = [
                    "time",
                    "reference",
                    "prediction",
                    "latent",
                    "tau",
                    "K",
                    "physics_residual",
                    "dy_dt"
                ]

                reuse = all(
                    key in f.files
                    for key in required
                )

                if reuse:
                    reuse = (
                        f["reference"].shape
                        == (1500, 16)
                        and f["prediction"].shape
                        == (1500, 16)
                        and np.allclose(
                            f["tau"],
                            training["tau"]
                        )
                        and np.allclose(
                            f["K"],
                            training["K"]
                        )
                    )

    if reuse:

        print(
            "\n[REUSE EXISTING MODEL]",
            name
        )

    else:

        print("\n[TRAIN NEW MODEL]", name)

        training, _ = run_full_experiment(
            exp=exp,
            tau_min=tau_min,
            steps=steps,
            lambda_phys=lambda_phys
        )

    # Reuse compatible frequency results.

    frequency_valid = False

    if reuse and frequency_path.exists():

        frequency = read_json(
            frequency_path
        )

        frequency_valid = (
            frequency["exp"] == exp
            and np.isclose(
                frequency.get(
                    "lambda_phys", 0.01
                ),
                lambda_phys
            )
            and np.isclose(
                frequency["tau_min_s"],
                tau_min
            )
            and np.allclose(
                frequency["tau"],
                training["tau"]
            )
            and np.allclose(
                frequency["K"],
                training["K"]
            )
            and frequency.get(
                "exposure_window_s"
            ) == [40.0, 170.0]
            and np.isclose(
                frequency["fb"], 0.075
            )
            and "mean_relative_spectral_residual"
            in frequency
        )

    if frequency_valid:

        print(
            "[REUSE FREQUENCY RESULTS]",
            name
        )

    else:

        frequency, _ = validate_frequency(
            exp=exp,
            tau_min=tau_min,
            lambda_phys=lambda_phys
        )

    return training, frequency, reuse


# 4. LAMBDA COMPARISON TABLE

def summarize_lambda_experiments():

    records = []

    for weight in [0.01, 0.1, 1.0]:

        name = experiment_name(
            BASE_EXP, TAU_MIN, weight
        )

        training = read_json(
            RESULTS / f"{name}_training.json"
        )

        frequency = read_json(
            RESULTS / f"{name}_frequency.json"
        )

        records.append({
            "lambda_phys": weight,
            "mean_r2": training["mean_r2"],
            "mean_rmse": (
                training["mean_rmse_normalized"]
            ),
            "physics_mse": (
                training["physics_mse_dense_grid"]
            ),
            "tau_mean_s": training["tau_mean_s"],
            "tau_tail_change_percent": (
                training["tau_tail_change_percent"]
            ),
            "ratio_error_percent": (
                frequency[
                    "mean_relative_ratio_error_percent"
                ]
            ),
            "phase_error_deg": (
                frequency[
                    "mean_absolute_phase_error_deg"
                ]
            ),
            "spectral_residual": (
                frequency[
                    "mean_relative_spectral_residual"
                ]
            ),
            "latent_amplitude_fb": (
                frequency["latent_amplitude_fb"]
            ),
            "selected": weight == LAMBDA_PHYS
        })

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS / "part4_lambda_comparison.csv",
        index=False
    )

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 8)
    )

    metrics = [
        ("mean_rmse", "Normalized RMSE"),
        ("physics_mse", "Physics MSE"),
        (
            "ratio_error_percent",
            "Relative ratio error (%)"
        ),
        (
            "phase_error_deg",
            "Phase error (deg)"
        ),
        (
            "spectral_residual",
            "Relative spectral residual"
        ),
        (
            "tau_tail_change_percent",
            "Mean tau tail change (%)"
        )
    ]

    labels = ["0.01", "0.1", "1"]

    for ax, (key, title) in zip(
        axes.flat, metrics
    ):

        ax.bar(
            labels,
            table[key]
        )

        ax.set_title(title)
        ax.set_xlabel("Physics lambda")
        ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, "part4_lambda_comparison.png"
    )

    print("\n[Lambda Comparison]")
    print(
        table.round(6).to_string(index=False)
    )

    return table


# 5. COEFFICIENT OF VARIATION

def calculate_tau_cv(tau_matrix, labels):

    tau_matrix = np.asarray(
        tau_matrix,
        dtype=np.float64
    )

    assert tau_matrix.shape == (3, 16)
    assert np.isfinite(tau_matrix).all()
    assert np.all(tau_matrix > 0)

    mean = tau_matrix.mean(axis=0)

    std = tau_matrix.std(
        axis=0,
        ddof=1
    )

    cv = 100 * std / mean

    table = pd.DataFrame({
        "sensor": [
            f"S{i+1}" for i in range(16)
        ]
    })

    for j, label in enumerate(labels):

        table[f"tau_{label}_s"] = (
            tau_matrix[j]
        )

    table["tau_mean_s"] = mean
    table["tau_std_s"] = std
    table["cv_percent"] = cv

    table.to_csv(
        RESULTS / "part4_tau_cv.csv",
        index=False
    )

    return table


# 6. PLOT CROSS-CLASS RESULTS

def plot_cross_class(
    tau_matrix,
    labels,
    cv_table,
    summaries
):

    x = np.arange(16)
    width = 0.25

    fig, ax = plt.subplots(
        figsize=(15, 6)
    )

    for j, label in enumerate(labels):

        ax.bar(
            x + (j-1)*width,
            tau_matrix[j],
            width,
            label=label
        )

    ax.set_xticks(
        x, cv_table["sensor"]
    )

    ax.set_ylabel("Time constant (s)")
    ax.set_title(
        "Identified tau across three classes"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, "part4_tau_cross_class.png"
    )

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    ax.bar(
        cv_table["sensor"],
        cv_table["cv_percent"]
    )

    ax.set_ylabel(
        "Coefficient of variation (%)"
    )

    ax.set_title(
        "Cross-class variability of tau"
    )

    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, "part4_tau_cv.png"
    )

    fig, ax = plt.subplots(
        figsize=(13, 5)
    )

    ax.errorbar(
        cv_table["sensor"],
        cv_table["tau_mean_s"],
        yerr=cv_table["tau_std_s"],
        fmt="o",
        capsize=4
    )

    ax.set_ylabel("Tau (s)")
    ax.set_title(
        "Mean tau +/- sample standard deviation"
    )

    ax.grid(alpha=0.3)

    save_figure(
        fig, "part4_tau_mean_sd.png"
    )

    table = pd.DataFrame(summaries)

    fig, axes = plt.subplots(
        2, 2, figsize=(13, 9)
    )

    metrics = [
        ("mean_r2", "Mean R2"),
        ("mean_rmse", "Mean normalized RMSE"),
        ("physics_mse", "Physics MSE"),
        (
            "ratio_error_percent",
            "Relative ratio error (%)"
        )
    ]

    for ax, (key, title) in zip(
        axes.flat, metrics
    ):

        ax.bar(
            table["sample_label"],
            table[key]
        )

        ax.set_title(title)

        ax.tick_params(
            axis="x",
            labelrotation=20
        )

        ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig, "part4_cross_class_metrics.png"
    )


# 7. MAIN CROSS-CLASS EXPERIMENT

def run_cross_class():

    samples = select_samples()

    summarize_lambda_experiments()

    final_results = {}

    tau_matrix = []
    labels = []
    summaries = []

    reused_count = 0

    for sample in samples:

        exp = sample["exp"]
        label = sample["sample_label"]

        print("\n" + "="*60)
        print("Processing:", label)
        print("="*60)

        training, frequency, reused = (
            get_experiment(exp)
        )

        reused_count += int(reused)

        tau = np.asarray(
            training["tau"],
            dtype=float
        )

        K = np.asarray(
            training["K"],
            dtype=float
        )

        assert tau.shape == (16,)
        assert K.shape == (16,)

        assert np.all(tau >= TAU_MIN)
        assert np.all(K > 0)
        assert K[0] == 1.0

        assert training["latent_min"] >= 0

        assert len(
            frequency["ratio_measured"]
        ) == 16

        assert len(
            frequency["ratio_theory"]
        ) == 16

        # Mandatory JSON schema.

        final_results[label] = {
            "tau": tau.tolist(),
            "K": K.tolist(),
            "fb": frequency["fb"],
            "ratio_measured": (
                frequency["ratio_measured"]
            ),
            "ratio_theory": (
                frequency["ratio_theory"]
            )
        }

        tau_matrix.append(tau)
        labels.append(label)

        summaries.append({
            **sample,
            "lambda_phys": LAMBDA_PHYS,
            "tau_min_s": TAU_MIN,
            "steps": STEPS,
            "seed": SEED,
            "mean_r2": training["mean_r2"],
            "mean_rmse": (
                training["mean_rmse_normalized"]
            ),
            "physics_mse": (
                training["physics_mse_dense_grid"]
            ),
            "tau_mean_s": (
                training["tau_mean_s"]
            ),
            "tau_tail_change_percent": (
                training["tau_tail_change_percent"]
            ),
            "ratio_error_percent": (
                frequency[
                    "mean_relative_ratio_error_percent"
                ]
            ),
            "phase_error_deg": (
                frequency[
                    "mean_absolute_phase_error_deg"
                ]
            ),
            "spectral_residual": (
                frequency[
                    "mean_relative_spectral_residual"
                ]
            ),
            "reused_checkpoint": reused
        })

    tau_matrix = np.stack(
        tau_matrix,
        axis=0
    )

    cv_table = calculate_tau_cv(
        tau_matrix,
        labels
    )

    plot_cross_class(
        tau_matrix,
        labels,
        cv_table,
        summaries
    )

    summary_table = pd.DataFrame(
        summaries
    )

    summary_table.to_csv(
        RESULTS /
        "part4_cross_class_summary.csv",
        index=False
    )

    save_json(
        RESULTS / "part4_results.json",
        final_results
    )

    cv = cv_table["cv_percent"]

    summary = {
        "sample_count": len(samples),
        "distinct_classes": len(samples),
        "selected_samples": samples,
        "lambda_phys": LAMBDA_PHYS,
        "tau_min_s": TAU_MIN,
        "steps": STEPS,
        "seed": SEED,
        "reused_checkpoints": reused_count,
        "new_training_runs": (
            len(samples)-reused_count
        ),
        "tau_matrix_shape": list(
            tau_matrix.shape
        ),
        "cv_percent": cv.tolist(),
        "mean_cv_percent": float(cv.mean()),
        "median_cv_percent": float(
            cv.median()
        ),
        "maximum_cv_percent": float(cv.max()),
        "minimum_cv_percent": float(cv.min()),
        "highest_cv_sensor": str(
            cv_table.loc[
                cv.idxmax(), "sensor"
            ]
        ),
        "lowest_cv_sensor": str(
            cv_table.loc[
                cv.idxmin(), "sensor"
            ]
        ),
        "configuration_selection": (
            "Development experiment 102"
        ),
        "sample_selection": (
            "Metadata only; distinct "
            "acetone/ethanol concentration pairs"
        ),
        "evaluation_type": (
            "In-sample system identification"
        ),
        "results": summaries
    }

    save_json(
        RESULTS / "part4_cross_class_summary.json",
        summary
    )

    print("\n[Cross-Class Summary]")

    print(
        summary_table.round(6)
        .to_string(index=False)
    )

    print("\n[Tau Coefficient of Variation]")

    print(
        cv_table.round(6)
        .to_string(index=False)
    )

    print("\n" + "="*60)
    print("P3 CROSS-CLASS RESULTS")
    print("="*60)

    keys = [
        "sample_count",
        "distinct_classes",
        "lambda_phys",
        "tau_min_s",
        "steps",
        "reused_checkpoints",
        "new_training_runs",
        "tau_matrix_shape",
        "mean_cv_percent",
        "median_cv_percent",
        "maximum_cv_percent",
        "minimum_cv_percent",
        "highest_cv_sensor",
        "lowest_cv_sensor"
    ]

    for key in keys:
        print(f"{key}: {summary[key]}")

    print("\nDistinct sample classes: PASS")
    print("Sixteen sensors per sample: PASS")
    print("Same training configuration: PASS")
    print("Tau CV calculated: PASS")
    print("Final JSON exported: PASS")

    print(
        "Saved: part4_results.json"
    )

    print("\nPART 4.6 COMPLETED")


# 8. FULL-DURATION TAU SENSITIVITY

def run_tau_sensitivity():

    records = []
    tau_matrix = []

    limits = [0.1, 0.5, 2.0]

    for limit in limits:

        training, frequency, reused = (
            get_experiment(
                BASE_EXP,
                tau_min=limit
            )
        )

        tau_matrix.append(
            np.asarray(training["tau"])
        )

        records.append({
            "tau_min_s": limit,
            "lambda_phys": LAMBDA_PHYS,
            "mean_tau_s": training["tau_mean_s"],
            "minimum_estimated_tau_s": (
                training["tau_min_estimated_s"]
            ),
            "maximum_estimated_tau_s": (
                training["tau_max_estimated_s"]
            ),
            "mean_rmse": (
                training["mean_rmse_normalized"]
            ),
            "mean_r2": training["mean_r2"],
            "physics_mse": (
                training["physics_mse_dense_grid"]
            ),
            "ratio_error_percent": (
                frequency[
                    "mean_relative_ratio_error_percent"
                ]
            ),
            "tau_tail_change_percent": (
                training["tau_tail_change_percent"]
            ),
            "reused_checkpoint": reused
        })

    table = pd.DataFrame(records)

    table.to_csv(
        RESULTS /
        "part4_tau_sensitivity_full.csv",
        index=False
    )

    tau_matrix = np.stack(
        tau_matrix, axis=0
    )

    comparison = pd.DataFrame({
        "sensor": [
            f"S{i+1}" for i in range(16)
        ],
        "tau_min_0p1_s": tau_matrix[0],
        "tau_min_0p5_s": tau_matrix[1],
        "tau_min_2p0_s": tau_matrix[2]
    })

    comparison.to_csv(
        RESULTS /
        "part4_tau_sensitivity_full_sensors.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(14, 6)
    )

    x = np.arange(16)
    width = 0.25

    for j, limit in enumerate(limits):

        ax.bar(
            x + (j-1)*width,
            tau_matrix[j],
            width,
            label=f"tau_min={limit:g} s"
        )

    ax.set_xticks(
        x, comparison["sensor"]
    )

    ax.set_ylabel("Estimated tau (s)")
    ax.set_title(
        "Full-duration tau constraint sensitivity"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_figure(
        fig,
        "part4_tau_sensitivity_full.png"
    )

    save_json(
        RESULTS /
        "part4_tau_sensitivity_full.json",
        {
            "exp": BASE_EXP,
            "lambda_phys": LAMBDA_PHYS,
            "steps": STEPS,
            "results": records,
            "tau_matrix": tau_matrix.tolist()
        }
    )

    print("\n[Full-Duration Tau Sensitivity]")

    print(
        table.round(6)
        .to_string(index=False)
    )

    print(
        "\nFULL-DURATION TAU "
        "SENSITIVITY COMPLETED"
    )


# 9. MAIN

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--tau-sensitivity",
        action="store_true"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("="*60)
    print("PART 4.6 - CROSS-CLASS IDENTIFICATION")
    print("="*60)

    if args.tau_sensitivity:

        run_tau_sensitivity()

    else:

        run_cross_class()

    print(
        "\nElapsed:",
        f"{time.perf_counter()-start:.2f} s"
    )


if __name__ == "__main__":
    main()

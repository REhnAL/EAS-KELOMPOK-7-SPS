
"""
EAS SPS 2026/2027
Part 2.4 - P1 Ablation Study

A. Symmetric vs asymmetric
B. Chamber vs no chamber
C. Window 120 vs window 60

All models are trained independently.
Test data is never used for optimization.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT

from eas_part2_2 import (
    load_p1_data,
    split_data,
    train_p1
)

from eas_part2_3 import (
    load_checkpoint,
    evaluate_model,
    extract_parameters
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 2026
MAX_STEPS = 1200

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

BASELINE = "p1_asymmetric_chamber"

CONFIGURATIONS = [

    {
        "key": "symmetric",
        "name": "p1_symmetric_chamber",
        "label": "Symmetric",
        "asymmetric": False,
        "use_chamber": True,
        "window": 120
    },

    {
        "key": "no_chamber",
        "name": "p1_asymmetric_no_chamber",
        "label": "No chamber",
        "asymmetric": True,
        "use_chamber": False,
        "window": 120
    },

    {
        "key": "W",
        "name": "p1_asymmetric_chamber_w60",
        "label": "Window 60",
        "asymmetric": True,
        "use_chamber": True,
        "window": 60
    }
]

torch.set_num_threads(1)


# ==========================================
# 2. JSON SERIALIZATION
# ==========================================

def serialize_array(values):

    return [
        float(v) if np.isfinite(v) else None
        for v in np.asarray(values)
    ]


# ==========================================
# 3. EVALUATE A FROZEN CHECKPOINT
# ==========================================

def evaluate_checkpoint(name):

    path = MODELS / f"{name}.pt"

    model, checkpoint = load_checkpoint(path)

    data = load_p1_data(

        use_chamber=checkpoint["use_chamber"],

        delay_s=checkpoint["delay_s"]
    )

    if data["channels"] != checkpoint["channels"]:

        raise RuntimeError(
            "Sensor channel order mismatch"
        )

    train, validation, test = split_data(data)

    splits = {
        "train": train,
        "validation": validation,
        "test": test
    }

    if any(
        p.requires_grad
        for p in model.parameters()
    ):

        raise RuntimeError(
            "Model must be frozen"
        )

    outputs, scores = evaluate_model(

        model,
        data,
        splits
    )

    parameters = extract_parameters(model)

    result = {

        "model_name": name,

        "channels": data["channels"],

        "window": checkpoint["window"],

        "asymmetric": checkpoint["asymmetric"],

        "use_chamber": checkpoint["use_chamber"],

        "seed": checkpoint["seed"],

        "best_step": checkpoint["best_step"],

        "best_validation_loss":
            checkpoint["best_validation_loss"],

        "parameter_count": sum(
            p.numel()
            for p in model.parameters()
        ),

        "tau_up":
            serialize_array(parameters["tau_up"]),

        "tau_down":
            serialize_array(parameters["tau_down"]),

        "g0":
            serialize_array(parameters["g0"]),

        "kX":
            serialize_array(parameters["kX"]),

        "kE":
            serialize_array(parameters["kE"]),

        "beta":
            serialize_array(parameters["beta"])
    }

    for split in [
        "train", "validation", "test"
    ]:

        result[f"r2_{split}"] = (

            serialize_array(
                scores[split]["r2"]
            )
        )

        result[f"rmse_{split}"] = (

            serialize_array(
                scores[split]["rmse"]
            )
        )

        result[f"mean_r2_{split}"] = float(

            np.nanmean(
                scores[split]["r2"]
            )
        )

        result[f"mean_rmse_{split}"] = float(

            np.mean(
                scores[split]["rmse"]
            )
        )

    result["positive_test_r2_sensors"] = int(

        np.sum(
            scores["test"]["r2"] > 0
        )
    )

    result["median_r2_test"] = float(

        np.nanmedian(
            scores["test"]["r2"]
        )
    )

    result["test_used_for_optimization"] = False

    return result


# ==========================================
# 4. TRAIN ONE ABLATION
# ==========================================

def train_ablation(config):

    print("\n" + "=" * 60)

    print("EXPERIMENT:", config["label"])

    print("=" * 60)

    print(
        "Asymmetric:",
        config["asymmetric"]
    )

    print(
        "Chamber:",
        config["use_chamber"]
    )

    print("Window:", config["window"])

    data = load_p1_data(

        use_chamber=config["use_chamber"],

        delay_s=0.0
    )

    train, validation, _ = split_data(data)

    _, summary = train_p1(

        data,

        train,

        validation,

        window=config["window"],

        asymmetric=config["asymmetric"],

        max_steps=MAX_STEPS,

        seed=SEED,

        model_name=config["name"]
    )

    return summary


# ==========================================
# 5. GENERATE SUMMARY TABLE
# ==========================================

def create_summary(results):

    records = []

    baseline_score = results[

        "baseline"

    ]["mean_r2_test"]

    for key, result in results.items():

        records.append({

            "configuration": key,

            "model": result["model_name"],

            "asymmetric": result["asymmetric"],

            "chamber": result["use_chamber"],

            "window_s": result["window"],

            "parameters":
                result["parameter_count"],

            "best_step":
                result["best_step"],

            "r2_train":
                result["mean_r2_train"],

            "r2_validation":
                result["mean_r2_validation"],

            "r2_test":
                result["mean_r2_test"],

            "median_r2_test":
                result["median_r2_test"],

            "rmse_validation":
                result["mean_rmse_validation"],

            "rmse_test":
                result["mean_rmse_test"],

            "positive_test_sensors":
                result["positive_test_r2_sensors"],

            "delta_r2_test":

                result["mean_r2_test"]

                - baseline_score
        })

    return pd.DataFrame(records)


# ==========================================
# 6. PER-SENSOR ABLATION TABLE
# ==========================================

def create_sensor_table(results):

    table = pd.DataFrame({

        "channel":
            results["baseline"]["channels"]
    })

    for name, result in results.items():

        table[f"{name}_r2_train"] = (

            result["r2_train"]
        )

        table[f"{name}_r2_validation"] = (

            result["r2_validation"]
        )

        table[f"{name}_r2_test"] = (

            result["r2_test"]
        )

        table[f"{name}_rmse_test"] = (

            result["rmse_test"]
        )

    return table


# ==========================================
# 7. COMPARISON FIGURES
# ==========================================

def plot_ablation(results, summary):

    labels = [

        "Baseline\nAsym + Ch\nW120",

        "Symmetric\nChamber\nW120",

        "Asymmetric\nNo chamber\nW120",

        "Asym + Ch\nW60"
    ]

    position = np.arange(len(labels))

    width = 0.25

    # Figure 1: mean R2 comparison

    plt.figure(figsize=(11, 6))

    for offset, column, label in [

        (-width, "r2_train", "Train"),

        (0, "r2_validation", "Validation"),

        (width, "r2_test", "Test")
    ]:

        bars = plt.bar(

            position + offset,

            summary[column],

            width,

            label=label
        )

        plt.bar_label(

            bars,

            fmt="%.3f",

            fontsize=8,

            padding=3
        )

    plt.axhline(

        0,

        color="black",

        linewidth=1
    )

    plt.xticks(position, labels)

    plt.ylabel("Mean per-sensor R2")

    plt.title(
        "P1 Ablation Study - Free-Run R2"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_ablation_r2.png",

        dpi=300
    )

    plt.close()

    # Figure 2: mean RMSE comparison

    plt.figure(figsize=(11, 6))

    for offset, column, label in [

        (-0.18, "rmse_validation", "Validation"),

        (0.18, "rmse_test", "Test")
    ]:

        bars = plt.bar(

            position + offset,

            summary[column],

            0.36,

            label=label
        )

        plt.bar_label(

            bars,

            fmt="%.4f",

            fontsize=9,

            padding=3
        )

    plt.xticks(position, labels)

    plt.ylabel("Mean per-sensor RMSE")

    plt.title("P1 Ablation - RMSE Comparison")

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_ablation_rmse.png",

        dpi=300
    )

    plt.close()

    # Figure 3: per-sensor test R2

    channels = results["baseline"]["channels"]

    pos = np.arange(len(channels))

    width = 0.20

    plt.figure(figsize=(15, 7))

    for j, (key, result) in enumerate(

        results.items()
    ):

        plt.bar(

            pos + (j - 1.5) * width,

            result["r2_test"],

            width,

            label=key
        )

    plt.axhline(

        0,

        color="black",

        linewidth=1
    )

    plt.xticks(pos, channels)

    plt.xlabel("Sensor channel")

    plt.ylabel("Test R2")

    plt.title(
        "Per-Sensor Performance Across Ablations"
    )

    plt.legend()

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_ablation_sensors.png",

        dpi=300
    )

    plt.close()

    # Figure 4: training loss histories

    plt.figure(figsize=(11, 6))

    for key, result in results.items():

        name = result["model_name"]

        history = pd.read_csv(

            RESULTS / f"{name}_history.csv"
        )

        validation = history.dropna(

            subset=["validation_loss"]
        )

        plt.semilogy(

            validation["step"],

            validation["validation_loss"],

            label=key
        )

    plt.xlabel("Optimization iteration")

    plt.ylabel("Window validation MSE")

    plt.title(
        "Validation Loss During Ablation Training"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_ablation_loss.png",

        dpi=300
    )

    plt.close()


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)

    print("PART 2.4 - ABLATION STUDY")

    print("=" * 60)

    baseline_path = MODELS / f"{BASELINE}.pt"

    if not baseline_path.exists():

        raise FileNotFoundError(
            baseline_path
        )

    # Train all predefined configurations
    # before evaluating their test scores.

    for config in CONFIGURATIONS:

        train_ablation(config)

    print("\n" + "=" * 60)

    print("ALL ABLATION MODELS TRAINED")

    print("=" * 60)

    results = {}

    print("\nEvaluating baseline...")

    results["baseline"] = evaluate_checkpoint(

        BASELINE
    )

    for config in CONFIGURATIONS:

        print(

            "\nEvaluating:",

            config["label"]
        )

        results[config["key"]] = (

            evaluate_checkpoint(

                config["name"]
            )
        )

    # ======================================
    # SAVE TABLES
    # ======================================

    summary = create_summary(results)

    summary.to_csv(

        RESULTS / "part2_ablation_summary.csv",

        index=False
    )

    sensor_table = create_sensor_table(

        results
    )

    sensor_table.to_csv(

        RESULTS / "part2_ablation_sensors.csv",

        index=False
    )

    # ======================================
    # COMMON VALIDATION-BASED COMPARISON
    # ======================================

    # All configurations use the same
    # 1000-s validation free-run protocol.

    best_validation_key = max(

        results,

        key=lambda key:

            results[key]["mean_r2_validation"]
    )

    print("\n[Validation-Based Comparison]")

    print(

        "Highest free-run validation R2:",

        best_validation_key
    )

    print(

        "Validation R2:",

        results[best_validation_key][
            "mean_r2_validation"
        ]
    )

    # Baseline remains unchanged.
    # No checkpoint is selected using test R2.

    # ======================================
    # PLOT RESULTS
    # ======================================

    plot_ablation(results, summary)

    # ======================================
    # UPDATE REQUIRED JSON
    # ======================================

    path = RESULTS / "part2_metrics.json"

    with open(path) as file:

        existing = json.load(file)

    existing["ablation"] = {

        "symmetric": results["symmetric"],

        "no_chamber": results["no_chamber"],

        "W": {

            "60": results["W"],

            "120": results["baseline"]
        }
    }

    existing["ablation_validation_best"] = (

        best_validation_key
    )

    existing["ablation_protocol"] = {

        "seed": SEED,

        "max_steps": MAX_STEPS,

        "free_run_reset_s": 1000,

        "comparison_metric":
            "mean per-sensor free-run R2",

        "test_used_for_optimization": False
    }

    with open(path, "w") as file:

        json.dump(

            existing,

            file,

            indent=4,

            allow_nan=False
        )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)

    print("ABLATION STUDY RESULTS")

    print("=" * 60)

    columns = [

        "configuration",

        "parameters",

        "window_s",

        "r2_train",

        "r2_validation",

        "r2_test",

        "rmse_test",

        "positive_test_sensors"
    ]

    print(

        summary[columns]

        .round(6)

        .to_string(index=False)
    )

    print("\n[Per-Sensor Test R2]")

    sensor_columns = [

        "channel",

        "baseline_r2_test",

        "symmetric_r2_test",

        "no_chamber_r2_test",

        "W_r2_test"
    ]

    print(

        sensor_table[sensor_columns]

        .round(5)

        .to_string(index=False)
    )

    print("\n[Focus Sensors]")

    print(

        sensor_table[

            sensor_table["channel"].isin(

                ["S9", "S10", "S13"]
            )

        ][sensor_columns]

        .round(5)

        .to_string(index=False)
    )

    print("\nTest data used for optimization: NO")

    print("Baseline checkpoint preserved: YES")

    print("\nSaved: part2_ablation_summary.csv")

    print("Saved: part2_ablation_sensors.csv")

    print("Updated part2_metrics.json")

    print("\nPART 2.4 COMPLETED")


if __name__ == "__main__":

    main()


"""
EAS SPS 2026/2027
Part 2.3 - P1 Free-Run Evaluation

Evaluate the frozen P1 physics model
with measured-state resets every 1000 s.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT

from eas_physics import MOXArray

from eas_part2_2 import (
    load_p1_data,
    split_data
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

RESET_INTERVAL = 1000

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

MODEL_NAME = "p1_asymmetric_chamber"

CHECKPOINT = (
    MODELS / f"{MODEL_NAME}.pt"
)

torch.set_num_threads(1)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_checkpoint(path):

    path = MODELS / path if isinstance(
        path, str
    ) else path

    if not path.exists():

        raise FileNotFoundError(path)

    checkpoint = torch.load(

        path,

        map_location=DEVICE,

        weights_only=True
    )

    model = MOXArray(

        n_sensors=checkpoint["n_sensors"],

        dt=checkpoint["dt"],

        asymmetric=checkpoint["asymmetric"],

        tau_min=checkpoint["tau_min"]

    ).to(DEVICE)

    model.load_state_dict(

        checkpoint["model_state_dict"]
    )

    model.eval()

    # Freeze physical parameters.

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    return model, checkpoint


# ==========================================
# 3. FREE-RUN SIMULATION
# ==========================================

@torch.no_grad()
def free_run(
    model,
    data,
    indices,
    reset_interval=1000
):

    indices = np.asarray(
        indices,
        dtype=np.int64
    )

    if len(indices) == 0:

        raise ValueError(
            "Empty evaluation split"
        )

    if not np.all(
        np.diff(indices) == 1
    ):

        raise ValueError(
            "Split is not contiguous"
        )

    measured = data["y"][
        indices
    ].cpu().numpy()

    simulated = np.empty_like(
        measured
    )

    valid = np.ones(
        len(indices),
        dtype=bool
    )

    reset_indices = []

    for start in range(
        0,
        len(indices),
        reset_interval
    ):

        end = min(
            start + reset_interval,
            len(indices)
        )

        selected = indices[
            start:end
        ]

        c = data[
            "concentrations"
        ][selected]

        y = data["y"][selected]

        # Only the initial state of
        # each 1000-s block is measured.

        y0 = y[0]

        prediction = model.simulate(

            c,

            y0
        )

        if prediction.shape != y.shape:

            raise RuntimeError(
                "Free-run shape mismatch"
            )

        simulated[start:end] = (

            prediction.cpu().numpy()
        )

        # Do not score the exact measured
        # initial state at each reset.

        valid[start] = False

        reset_indices.append(start)

    if not np.all(
        np.isfinite(simulated)
    ):

        raise RuntimeError(
            "Nonfinite free-run prediction"
        )

    return {

        "time": data["time"][indices],

        "measured": measured,

        "simulated": simulated,

        "valid": valid,

        "reset_indices":
            np.asarray(reset_indices)
    }


# ==========================================
# 4. CUSTOM PERFORMANCE METRICS
# ==========================================

def calculate_metrics(
    measured,
    simulated,
    valid
):

    measured = np.asarray(

        measured[valid],

        dtype=np.float64
    )

    simulated = np.asarray(

        simulated[valid],

        dtype=np.float64
    )

    error = simulated - measured

    sse = np.sum(
        error ** 2,
        axis=0
    )

    sst = np.sum(

        (
            measured
            - np.mean(
                measured,
                axis=0
            )
        ) ** 2,

        axis=0
    )

    r2 = np.full(
        sst.shape,
        np.nan
    )

    usable = sst > 1e-30

    r2[usable] = (

        1 - sse[usable] / sst[usable]
    )

    rmse = np.sqrt(

        np.mean(
            error ** 2,
            axis=0
        )
    )

    mae = np.mean(

        np.abs(error),

        axis=0
    )

    bias = np.mean(
        error,
        axis=0
    )

    return {

        "r2": r2,

        "rmse": rmse,

        "mae": mae,

        "bias": bias
    }


# ==========================================
# 5. EXTRACT MODEL PARAMETERS
# ==========================================

def extract_parameters(model):

    def values(name):

        value = getattr(
            model,
            name
        )

        if callable(value):

            value = value()

        return (

            torch.as_tensor(value)

            .detach()

            .cpu()

            .numpy()

            .reshape(-1)
        )

    return {

        "g0": values("g0"),

        "kX": values("kX"),

        "kE": values("kE"),

        "beta": values("beta"),

        "tau_up": values("tau_up"),

        "tau_down": values("tau_down")
    }


# ==========================================
# 6. EVALUATE ALL SPLITS
# ==========================================

def evaluate_model(
    model,
    data,
    splits
):

    outputs = {}
    metrics = {}

    for name, indices in splits.items():

        print(f"\nEvaluating {name}...")

        output = free_run(

            model,

            data,

            indices,

            reset_interval=RESET_INTERVAL
        )

        score = calculate_metrics(

            output["measured"],

            output["simulated"],

            output["valid"]
        )

        outputs[name] = output

        metrics[name] = score

        print(

            "Number of resets:",

            len(output["reset_indices"])
        )

        print(

            "Mean R2:",

            f'{np.nanmean(score["r2"]):.6f}'
        )

        print(

            "Mean RMSE:",

            f'{np.mean(score["rmse"]):.6f}'
        )

    return outputs, metrics


# ==========================================
# 7. MAIN PROGRAM
# ==========================================

def main():

    print("=" * 60)
    print("PART 2.3 - FREE-RUN EVALUATION")
    print("=" * 60)

    model, checkpoint = load_checkpoint(
        CHECKPOINT
    )

    print("\n[Checkpoint]")

    print("Model:", MODEL_NAME)

    print(

        "Best training step:",

        checkpoint["best_step"]
    )

    print(

        "Best validation loss:",

        checkpoint["best_validation_loss"]
    )

    frozen = all(

        not p.requires_grad

        for p in model.parameters()
    )

    print("Model frozen:", frozen)

    if not frozen:

        raise RuntimeError(
            "Model parameters are not frozen"
        )

    # Reuse the exact chamber configuration
    # used during P1 training.

    data = load_p1_data(

        use_chamber=checkpoint["use_chamber"],

        delay_s=checkpoint["delay_s"]
    )

    if data["channels"] != checkpoint["channels"]:

        raise RuntimeError(
            "Sensor channel order mismatch"
        )

    train, validation, test = split_data(
        data
    )

    splits = {

        "train": train,

        "validation": validation,

        "test": test
    }

    # No optimization in this program.

    outputs, metrics = evaluate_model(

        model,

        data,

        splits
    )

    channels = data["channels"]

    parameters = extract_parameters(
        model
    )

    # ======================================
    # 8. PER-SENSOR METRICS TABLE
    # ======================================

    table = pd.DataFrame({

        "channel": channels,

        "r2_train":
            metrics["train"]["r2"],

        "r2_validation":
            metrics["validation"]["r2"],

        "r2_test":
            metrics["test"]["r2"],

        "rmse_train":
            metrics["train"]["rmse"],

        "rmse_validation":
            metrics["validation"]["rmse"],

        "rmse_test":
            metrics["test"]["rmse"],

        "mae_test":
            metrics["test"]["mae"],

        "bias_test":
            metrics["test"]["bias"],

        **parameters
    })

    table.to_csv(

        RESULTS / "part2_sensor_metrics.csv",

        index=False
    )

    print("\n[Per-Sensor Performance]")

    display_columns = [

        "channel",

        "r2_train",

        "r2_validation",

        "r2_test",

        "rmse_test"
    ]

    print(

        table[display_columns]

        .round(5)

        .to_string(index=False)
    )

    # ======================================
    # 9. COMPARE WITH PART 1.5
    # ======================================

    with open(

        RESULTS / "part1_metrics.json"

    ) as file:

        part1 = json.load(file)

    step_summary = part1[

        "part1_5"

    ]["training_only_summary"]

    records = []

    for i, channel in enumerate(channels):

        reference = step_summary[channel]

        records.append({

            "channel": channel,

            "step_tau_up":
                reference["tau_up_median_s"],

            "p1_tau_up":
                float(parameters["tau_up"][i]),

            "step_tau_down":
                reference["tau_down_median_s"],

            "p1_tau_down":
                float(parameters["tau_down"][i]),

            "step_effective_delay":
                reference["delay_median_s"],

            "p1_transport_delay":
                checkpoint["delay_s"]
        })

    tau_table = pd.DataFrame(records)

    tau_table["tau_up_difference"] = (

        tau_table["p1_tau_up"]

        - tau_table["step_tau_up"]
    )

    tau_table["tau_down_difference"] = (

        tau_table["p1_tau_down"]

        - tau_table["step_tau_down"]
    )

    tau_table.to_csv(

        RESULTS / "part2_tau_comparison.csv",

        index=False
    )

    print("\n[Tau Comparison]")

    print(

        tau_table[[

            "channel",

            "step_tau_up",

            "p1_tau_up",

            "step_tau_down",

            "p1_tau_down"

        ]]

        .round(3)

        .to_string(index=False)
    )

    # ======================================
    # 10. R2 COMPARISON FIGURE
    # ======================================

    position = np.arange(
        len(channels)
    )

    width = 0.25

    plt.figure(figsize=(13, 6))

    for offset, name in [

        (-width, "train"),

        (0, "validation"),

        (width, "test")
    ]:

        plt.bar(

            position + offset,

            metrics[name]["r2"],

            width,

            label=name.capitalize()
        )

    plt.axhline(

        0,

        color="black",

        linewidth=1
    )

    plt.xticks(
        position,
        channels
    )

    plt.ylabel("R squared")

    plt.xlabel("Sensor channel")

    plt.title(

        "P1 Free-Run Performance "
        "(1000 s Reset Interval)"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_r2_comparison.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 11. TAU COMPARISON FIGURE
    # ======================================

    fig, axes = plt.subplots(

        2, 1,

        figsize=(12, 9),

        sharex=True
    )

    for ax, direction in zip(

        axes,

        ["up", "down"]
    ):

        ax.bar(

            position - 0.18,

            tau_table[
                f"step_tau_{direction}"
            ],

            0.36,

            label="Part 1.5 effective tau"
        )

        ax.bar(

            position + 0.18,

            tau_table[
                f"p1_tau_{direction}"
            ],

            0.36,

            label="P1 identified tau"
        )

        ax.set_ylabel(

            f"Tau {direction} (s)"
        )

        ax.grid(
            axis="y",
            alpha=0.3
        )

        ax.legend()

    axes[-1].set_xticks(
        position,
        channels
    )

    axes[-1].set_xlabel(
        "Sensor channel"
    )

    fig.suptitle(

        "Step Response vs "
        "P1 System Identification"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_tau_comparison.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 12. FIXED TEST WINDOW PLOT
    # ======================================

    test_output = outputs["test"]

    # Use the first complete 1000-s
    # block, rather than selecting
    # the best-performing test interval.

    window = slice(
        0, RESET_INTERVAL
    )

    fig, axes = plt.subplots(

        5, 3,

        figsize=(16, 14),

        sharex=True
    )

    for i, ax in enumerate(
        axes.ravel()
    ):

        ax.plot(

            test_output["time"][window],

            test_output["measured"][window, i],

            color="black",

            linewidth=0.9,

            label="Measured"
        )

        ax.plot(

            test_output["time"][window],

            test_output["simulated"][window, i],

            linestyle="--",

            linewidth=1.1,

            label="Simulated"
        )

        ax.set_title(

            f'{channels[i]} | '

            f'R2 test={metrics["test"]["r2"][i]:.3f}'
        )

        ax.set_ylabel("ln(G)")

        ax.grid(alpha=0.3)

    for ax in axes[-1]:

        ax.set_xlabel("Time (s)")

    handles, labels = (

        axes[0, 0].get_legend_handles_labels()
    )

    fig.legend(

        handles,

        labels,

        loc="upper center",

        ncol=2,

        bbox_to_anchor=(0.5, 0.975)
    )

    fig.suptitle(

        "P1 Measured vs Simulated - "

        "First 1000 s Test Block",

        y=0.995
    )

    plt.tight_layout(

        rect=[0, 0, 1, 0.95]
    )

    plt.savefig(

        FIGURES / "part2_test_1000s.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # 13. SAVE PREDICTION CACHE
    # ======================================

    np.savez_compressed(

        RESULTS / "part2_free_run_predictions.npz",

        channels=np.asarray(
            channels,
            dtype=str
        ),

        **{

            f"{name}_{key}": value

            for name, output in outputs.items()

            for key, value in output.items()
        }
    )

    # ======================================
    # 14. SAVE REQUIRED JSON STRUCTURE
    # ======================================

    def serializable(values):

        return [

            float(v)

            if np.isfinite(v)

            else None

            for v in np.asarray(values)
        ]

    metrics_json = {

        "channels": channels,

        "r2_train":
            serializable(
                metrics["train"]["r2"]
            ),

        "r2_validation":
            serializable(
                metrics["validation"]["r2"]
            ),

        "r2_test":
            serializable(
                metrics["test"]["r2"]
            ),

        "tau_up":
            serializable(parameters["tau_up"]),

        "tau_down":
            serializable(parameters["tau_down"]),

        "beta":
            serializable(parameters["beta"]),

        "g0":
            serializable(parameters["g0"]),

        "kX":
            serializable(parameters["kX"]),

        "kE":
            serializable(parameters["kE"]),

        "rmse_train":
            serializable(
                metrics["train"]["rmse"]
            ),

        "rmse_validation":
            serializable(
                metrics["validation"]["rmse"]
            ),

        "rmse_test":
            serializable(
                metrics["test"]["rmse"]
            ),

        "mean_r2_train":
            float(
                np.nanmean(
                    metrics["train"]["r2"]
                )
            ),

        "mean_r2_validation":
            float(
                np.nanmean(
                    metrics["validation"]["r2"]
                )
            ),

        "mean_r2_test":
            float(
                np.nanmean(
                    metrics["test"]["r2"]
                )
            ),

        "reset_interval_s":
            RESET_INTERVAL,

        "guard_s": 22,

        "test_used_for_optimization":
            False,

        "ablation": {

            "symmetric": {},

            "no_chamber": {},

            "W": {}
        }
    }

    with open(

        RESULTS / "part2_metrics.json",

        "w"

    ) as file:

        json.dump(

            metrics_json,

            file,

            indent=4,

            allow_nan=False
        )

    # ======================================
    # 15. FINAL SUMMARY
    # ======================================

    ranked = table.sort_values(
        "r2_test"
    )

    print("\n[Lowest Test R2 Sensors]")

    print(

        ranked[display_columns]

        .head(3)

        .round(5)

        .to_string(index=False)
    )

    print("\n" + "=" * 60)

    print("FREE-RUN EVALUATION RESULTS")

    print("=" * 60)

    print(

        "Mean training R2:",

        f'{metrics_json["mean_r2_train"]:.6f}'
    )

    print(

        "Mean validation R2:",

        f'{metrics_json["mean_r2_validation"]:.6f}'
    )

    print(

        "Mean testing R2:",

        f'{metrics_json["mean_r2_test"]:.6f}'
    )

    print(

        "Positive test R2 sensors:",

        int(
            np.sum(
                metrics["test"]["r2"] > 0
            )
        ),

        "/", len(channels)
    )

    print("Model frozen:", frozen)

    print("Optimizer used: NO")

    print("Test data used for optimization: NO")

    print("\nSaved: part2_sensor_metrics.csv")

    print("Saved: part2_tau_comparison.csv")

    print("Saved: part2_metrics.json")

    print("Saved: part2_free_run_predictions.npz")

    print("\nPART 2.3 COMPLETED")


if __name__ == "__main__":

    main()

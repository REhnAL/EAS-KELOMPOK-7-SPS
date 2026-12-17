
"""
EAS SPS 2026/2027
Part 3.3 - Physics-Only Baseline

Pointwise nonnegative concentration inversion.

No neural network.
No concentration labels used during inversion.
Frozen P1 physical parameters.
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
    physics_residual,
    GAS_SCALE
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

SEED = 2026

BATCH_SIZE = 1024

MAX_STEPS = 300

LEARNING_RATE = 0.03

torch.set_num_threads(1)


# ==========================================
# 2. PHYSICS OBJECTIVE
# ==========================================

def pointwise_objective(
    concentration,
    y,
    dy,
    physics,
    scale
):

    residual = physics_residual(
        physics,
        concentration,
        y,
        dy
    )

    objective = torch.mean(

        (residual / scale) ** 2,

        dim=-1
    )

    return objective


# ==========================================
# 3. POINTWISE INVERSION
# ==========================================

def invert_batch(
    y,
    dy,
    physics,
    residual_scale,
    steps=MAX_STEPS
):

    n_samples = len(y)

    best_objective = torch.full(
        (n_samples,),
        float("inf")
    )

    best_concentration = torch.zeros(
        n_samples, 2
    )

    # Fixed initial guesses in
    # normalized concentration units.
    #
    # Multiple starts reduce sensitivity
    # to the initial concentration guess.

    initial_guesses = [

        [0.1, 0.1],

        [0.5, 0.5],

        [1.0, 1.0]
    ]

    for initial in initial_guesses:

        z = torch.tensor(
            initial,
            dtype=torch.float32
        ).repeat(n_samples, 1)

        z.requires_grad_(True)

        optimizer = torch.optim.Adam(
            [z],
            lr=LEARNING_RATE
        )

        for step in range(steps + 1):

            concentration = (
                z * GAS_SCALE
            )

            objectives = pointwise_objective(

                concentration,

                y,

                dy,

                physics,

                residual_scale
            )

            if not torch.isfinite(
                objectives
            ).all():

                raise RuntimeError(
                    "Nonfinite inversion objective"
                )

            with torch.no_grad():

                improved = (
                    objectives
                    < best_objective
                )

                best_objective[improved] = (

                    objectives.detach()[improved]
                )

                best_concentration[improved] = (

                    concentration.detach()[improved]
                )

            if step == steps:
                break

            optimizer.zero_grad(
                set_to_none=True
            )

            loss = objectives.sum()

            loss.backward()

            if not torch.isfinite(
                z.grad
            ).all():

                raise RuntimeError(
                    "Nonfinite inversion gradient"
                )

            optimizer.step()

            # Project onto nonnegative
            # concentrations after each update.

            with torch.no_grad():

                z.clamp_(min=0.0)

    return (

        best_concentration.detach(),

        best_objective.detach()
    )


# ==========================================
# 4. INVERT COMPLETE DATA SPLIT
# ==========================================

def invert_split(
    data,
    indices,
    steps=MAX_STEPS
):

    predictions = []

    objectives = []

    total_batches = (

        len(indices)
        + BATCH_SIZE - 1

    ) // BATCH_SIZE

    for number, start in enumerate(

        range(
            0,
            len(indices),
            BATCH_SIZE
        ),

        start=1
    ):

        selected = indices[

            start:start + BATCH_SIZE
        ]

        pred, objective = invert_batch(

            data["y"][selected],

            data["dy"][selected],

            data["physics"],

            data["residual_scale"],

            steps=steps
        )

        predictions.append(pred)

        objectives.append(objective)

        print(

            f"Batch {number}/{total_batches} | "

            f"Mean physics objective: "

            f"{objective.mean().item():.6f}",

            flush=True
        )

    return (

        torch.cat(
            predictions,
            dim=0
        ).numpy(),

        torch.cat(
            objectives,
            dim=0
        ).numpy()
    )


# ==========================================
# 5. EVALUATION METRICS
# ==========================================


def calculate_metrics(reference, prediction):

    reference = np.asarray(
        reference, dtype=np.float64
    )

    prediction = np.asarray(
        prediction, dtype=np.float64
    )

    error = prediction - reference

    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    bias = np.mean(error, axis=0)

    sse = np.sum(error ** 2, axis=0)

    sst = np.sum(
        (reference - reference.mean(axis=0)) ** 2,
        axis=0
    )

    variance = np.var(reference, axis=0)

    r2 = [
        float(1 - sse[i] / sst[i])
        if variance[i] > 1e-8
        else None
        for i in range(reference.shape[1])
    ]

    return {
        "rmse_ppm": rmse.tolist(),
        "mae_ppm": mae.tolist(),
        "bias_ppm": bias.tolist(),
        "r2": r2
    }



# ==========================================
# 6. SYNTHETIC INVERSION TEST
# ==========================================

def synthetic_test(data):

    physics = data["physics"]

    # These are synthetic concentrations,
    # not measurements or test labels.

    true_c = torch.tensor([

        [50.0, 2.0],

        [150.0, 5.0],

        [300.0, 10.0],

        [500.0, 15.0]

    ], dtype=torch.float32)

    with torch.no_grad():

        equilibrium = physics.equilibrium(
            true_c
        )

        y = equilibrium.clone()

        dy = torch.zeros_like(y)

    predicted, objectives = invert_batch(

        y,

        dy,

        physics,

        data["residual_scale"],

        steps=600
    )

    print("\n[Synthetic Inversion Test]")

    table = pd.DataFrame({

        "true_CO":
            true_c[:, 0].numpy(),

        "pred_CO":
            predicted[:, 0].numpy(),

        "true_C2H4":
            true_c[:, 1].numpy(),

        "pred_C2H4":
            predicted[:, 1].numpy(),

        "physics_objective":
            objectives.numpy()
    })

    print(

        table.round(6)

        .to_string(index=False)
    )

    relative_error = (

        (
            predicted - true_c
        ).abs() / GAS_SCALE

    ).max().item()

    print(

        "Maximum normalized absolute error:",

        relative_error
    )

    assert torch.isfinite(
        predicted
    ).all()

    assert torch.all(
        predicted >= 0
    )

    assert torch.isfinite(
        objectives
    ).all()

    if relative_error > 0.05:

        raise RuntimeError(

            "Synthetic inversion accuracy "
            "did not reach the tolerance"
        )

    print("SYNTHETIC INVERSION: PASS")

    return relative_error


# ==========================================
# 7. SAVE FIGURES
# ==========================================

def plot_prediction(
    time_axis,
    reference,
    prediction,
    split
):

    n = min(
        1200,
        len(time_axis)
    )

    fig, axes = plt.subplots(

        2, 1,

        figsize=(12, 7),

        sharex=True
    )

    for i, name in enumerate(
        ["CO", "C2H4"]
    ):

        axes[i].plot(

            time_axis[:n],

            reference[:n, i],

            color="black",

            label="Chamber reference"
        )

        axes[i].plot(

            time_axis[:n],

            prediction[:n, i],

            "--",

            label="Physics-only estimate"
        )

        axes[i].set_ylabel(
            f"{name} (ppm)"
        )

        axes[i].legend()

        axes[i].grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    fig.suptitle(

        f"Physics-only inversion - {split}"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / f"part3_physics_only_{split}.png",

        dpi=300
    )

    plt.close()


# ==========================================
# 8. MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--smoke",

        action="store_true"
    )

    args = parser.parse_args()

    print("=" * 60)

    print("PART 3.3 - PHYSICS-ONLY BASELINE")

    print("=" * 60)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    data = prepare_p2_data()

    frozen = all(

        not p.requires_grad

        for p in data["physics"].parameters()
    )

    assert frozen

    print("P1 frozen:", frozen)

    print("Neural network: NONE")

    print("Labels used for inversion: NO")

    synthetic_error = synthetic_test(data)

    start_clock = time.perf_counter()

    if args.smoke:

        splits = {

            "validation":

                data["validation"][:200]
        }

        steps = 150

    else:

        splits = {

            "validation":
                data["validation"],

            "test":
                data["test"]
        }

        steps = MAX_STEPS

    outputs = {}

    scores = {}

    for split, indices in splits.items():

        print("\n" + "=" * 60)

        print("INVERTING:", split)

        print("Samples:", len(indices))

        print("=" * 60)

        # No labels passed into inversion.

        prediction, objective = invert_split(

            data,

            indices,

            steps=steps
        )

        # Labels accessed only AFTER inversion
        # to calculate evaluation metrics.

        reference = data["c"][
            indices
        ].numpy()

        score = calculate_metrics(

            reference,

            prediction
        )

        score["mean_physics_objective"] = (

            float(np.mean(objective))
        )

        score["median_physics_objective"] = (

            float(np.median(objective))
        )

        score["samples"] = len(indices)

        outputs[split] = {

            "time":
                data["time"][indices],

            "reference":
                reference,

            "prediction":
                prediction,

            "physics_objective":
                objective
        }

        scores[split] = score

        
        for gas, name in enumerate(["CO", "C2H4"]):

            r2_value = score["r2"][gas]

            r2_text = (
                f"{r2_value:.6f}"
                if r2_value is not None
                else "N/A"
            )

            print(
                f"{name} | "
                f"RMSE = {score['rmse_ppm'][gas]:.6f} ppm | "
                f"R2 = {r2_text}"
            )

        print(

            "Mean physics objective:",

            score["mean_physics_objective"]
        )

        figure_name = (

            f"{split}_smoke"

            if args.smoke

            else split
        )

        plot_prediction(

            outputs[split]["time"],

            reference,

            prediction,

            figure_name
        )

    name = (

        "part3_physics_only_smoke"

        if args.smoke

        else "part3_physics_only"
    )

    # ======================================
    # SAVE PREDICTIONS
    # ======================================

    np.savez_compressed(

        RESULTS / f"{name}_predictions.npz",

        **{

            f"{split}_{key}": value

            for split, output in outputs.items()

            for key, value in output.items()
        }
    )

    # ======================================
    # SAVE METRICS
    # ======================================

    summary = {

        "method":
            "pointwise nonnegative physics inversion",

        "neural_network": False,

        "p1_frozen": frozen,

        "gas_order": ["CO", "C2H4"],

        "steps_per_initial_guess": steps,

        "initial_guess_count": 3,

        "synthetic_normalized_max_error":
            synthetic_error,

        "labels_used_for_inversion": False,

        "test_used_for_optimization": False,

        "metrics": scores
    }

    with open(

        RESULTS / f"{name}_metrics.json",

        "w"

    ) as f:

        json.dump(

            summary,

            f,

            indent=4,

            allow_nan=False
        )

    print("\n" + "=" * 60)

    print("PHYSICS-ONLY BASELINE RESULTS")

    print("=" * 60)

    for split, score in scores.items():

        print("\nSplit:", split)

        print("RMSE ppm:", score["rmse_ppm"])

        print("R2:", score["r2"])

        print(

            "Physics objective:",

            score["mean_physics_objective"]
        )

    print("\nP1 frozen:", frozen)

    print("Neural network trained: NO")

    print("Concentration labels used for inversion: NO")

    print(

        "Elapsed:",

        f"{time.perf_counter() - start_clock:.2f} s"
    )

    if args.smoke:

        print("\nPART 3.3 SMOKE TEST COMPLETED")

    else:

        print("\nPART 3.3 COMPLETED")


if __name__ == "__main__":

    main()

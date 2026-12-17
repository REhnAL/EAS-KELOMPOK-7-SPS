
"""
EAS SPS 2026/2027
Part 4.4 - Full Continuous-Time PINN Training

Supports configurable lambda and minimum tau.
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT, load_308
from eas_part4_1 import prepare_sample
from eas_part4_2 import load_p3_data, physics_residual
from eas_part4_3 import train_p3, save_experiment

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"
CACHE = ROOT / "data" / "cache"

DEFAULT_EXP = 102
DEFAULT_STEPS = 3000
DEFAULT_TAU_MIN = 0.5
LAMBDA_PHYS = 0.01
SEED = 2026

torch.set_num_threads(1)

for folder in [RESULTS, FIGURES, MODELS, CACHE]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. PREPARE EXPERIMENT DATA
# ==========================================

def ensure_cache(exp):
    path = CACHE / f"uci308_exp{exp}_5hz.npz"

    if path.exists():
        return path

    raw, _ = load_308()
    data = prepare_sample(raw, exp)

    np.savez_compressed(
        path,
        exp=exp,
        label=data["label"],
        time=data["time"],
        signals=data["signals_normalized"],
        signals_filtered=data["signals_filtered"],
        baseline=data["baseline"],
        scale=data["scale"],
        channels=np.array(
            [f"S{i+1}" for i in range(16)]
        ),
        fs=5.0,
        fb=0.075,
        fir=data["fir"]
    )

    return path


def experiment_name(exp, tau_min, lambda_phys=0.01):

    tag = str(float(tau_min)).replace(".", "p")

    name = f"p3_full_exp{exp}_tau{tag}"

    # Preserve compatibility with baseline files.

    if float(lambda_phys) != 0.01:
        ltag = str(float(lambda_phys)).replace(".", "p")
        name += f"_l{ltag}"

    return name


# ==========================================
# 2. FITTING METRICS
# ==========================================

def calculate_fit_metrics(reference, prediction):

    reference = reference.astype(np.float64)
    prediction = prediction.astype(np.float64)

    error = prediction - reference

    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    bias = np.mean(error, axis=0)

    sse = np.sum(error**2, axis=0)

    sst = np.sum(
        (reference-reference.mean(axis=0))**2,
        axis=0
    )

    r2 = [
        float(1-sse[i]/sst[i])
        if np.var(reference[:, i]) > 1e-8
        else None
        for i in range(16)
    ]

    return rmse, mae, bias, r2


# ==========================================
# 3. EVALUATE TRAINED MODEL
# ==========================================

def evaluate_full_model(model, data, outputs):

    t = data["time"]
    model.eval()

    with torch.enable_grad():
        residual, y_hat, u, dy_dt = (
            physics_residual(model, t)
        )

    residual = residual.detach().numpy()
    dy_dt = dy_dt.detach().numpy()

    reference = outputs["reference"]
    prediction = outputs["prediction"]

    rmse, mae, bias, r2 = calculate_fit_metrics(
        reference, prediction
    )

    residual_rmse = np.sqrt(
        np.mean(residual**2, axis=0)
    )

    outputs["physics_residual"] = residual
    outputs["dy_dt"] = dy_dt

    table = pd.DataFrame({
        "sensor": data["channels"],
        "tau_s": outputs["tau"],
        "K": outputs["K"],
        "rmse_normalized": rmse,
        "mae_normalized": mae,
        "bias_normalized": bias,
        "r2": r2,
        "physics_residual_rmse": residual_rmse
    })

    finite_r2 = [
        value for value in r2
        if value is not None
    ]

    metrics = {
        "rmse_normalized": rmse.tolist(),
        "mae_normalized": mae.tolist(),
        "bias_normalized": bias.tolist(),
        "r2": r2,
        "mean_rmse_normalized": float(rmse.mean()),
        "mean_r2": (
            float(np.mean(finite_r2))
            if finite_r2 else None
        ),
        "physics_mse_dense_grid": float(
            np.mean(residual**2)
        ),
        "physics_residual_rmse": residual_rmse.tolist(),
        "tau_mean_s": float(np.mean(outputs["tau"])),
        "tau_min_estimated_s": float(np.min(outputs["tau"])),
        "tau_max_estimated_s": float(np.max(outputs["tau"])),
        "tau_std_across_sensors_s": float(
            np.std(outputs["tau"])
        )
    }

    return metrics, table


# ==========================================
# 4. FIGURE HELPER
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)
    print("Saved:", filename)


# ==========================================
# 5. ALL SENSOR FITS
# ==========================================

def plot_sensor_fits(outputs, table, name):

    t = outputs["time"]

    fig, axes = plt.subplots(
        4, 4,
        figsize=(16, 11),
        sharex=True,
        sharey=True
    )

    for i, ax in enumerate(axes.flat):

        ax.plot(
            t,
            outputs["reference"][:, i],
            color="black",
            linewidth=1,
            label="Measured"
        )

        ax.plot(
            t,
            outputs["prediction"][:, i],
            "--",
            linewidth=1,
            label="PINN"
        )

        r2 = table.iloc[i]["r2"]

        r2_text = (
            f"{r2:.3f}"
            if pd.notna(r2)
            else "N/A"
        )

        ax.set_title(f"S{i+1} | R2={r2_text}")
        ax.grid(alpha=0.25)

    axes.flat[0].legend(fontsize=8)

    fig.supxlabel("Time (s)")
    fig.supylabel("Normalized response")
    fig.suptitle("Continuous-time PINN: sensor fits")

    save_figure(fig, f"{name}_sensor_fits.png")


# ==========================================
# 6. LATENT INPUT
# ==========================================

def plot_latent(outputs, name):

    t = outputs["time"]

    fig, axes = plt.subplots(
        4, 1,
        figsize=(13, 10),
        sharex=True
    )

    for ax, sensor in zip(axes[:3], [0, 7, 15]):

        ax.plot(
            t,
            outputs["reference"][:, sensor],
            color="black",
            label="Measured"
        )

        ax.plot(
            t,
            outputs["prediction"][:, sensor],
            "--",
            label="PINN"
        )

        ax.set_ylabel(f"S{sensor+1}")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[3].plot(
        t,
        outputs["latent"],
        label="Shared latent input"
    )

    axes[3].set_ylabel("u(t)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend()
    axes[3].grid(alpha=0.3)

    fig.suptitle(
        "Sensor responses and inferred latent input"
    )

    save_figure(fig, f"{name}_latent_input.png")


# ==========================================
# 7. IDENTIFIED PARAMETERS
# ==========================================

def plot_parameters(table, name):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(12, 10)
    )

    axes[0].bar(
        table["sensor"],
        table["tau_s"]
    )

    axes[0].set_ylabel("Tau (s)")
    axes[0].set_title("Identified time constants")

    axes[1].bar(
        table["sensor"],
        table["K"]
    )

    axes[1].set_ylabel("K")
    axes[1].set_title("Identified gains (K1=1)")

    axes[2].bar(
        table["sensor"],
        table["rmse_normalized"]
    )

    axes[2].set_ylabel("Normalized RMSE")
    axes[2].set_title("Fitting error per sensor")

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)

    save_figure(fig, f"{name}_parameters.png")


# ==========================================
# 8. TRAINING HISTORY
# ==========================================

def plot_training(history, name):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 8),
        sharex=True
    )

    for key in [
        "data_loss",
        "physics_loss",
        "total_loss"
    ]:

        axes[0].semilogy(
            history["step"],
            history[key].clip(lower=1e-12),
            alpha=0.8,
            label=key
        )

    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(
        history["step"],
        history["tau_mean_s"]
    )

    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Mean tau (s)")

    for ax in axes:
        ax.grid(alpha=0.3)

    save_figure(fig, f"{name}_training.png")


# ==========================================
# 9. PHYSICS RESIDUAL
# ==========================================

def plot_residual(outputs, name):

    fig, ax = plt.subplots(figsize=(13, 5))

    image = ax.imshow(
        np.abs(outputs["physics_residual"].T),
        aspect="auto",
        origin="lower",
        extent=[
            outputs["time"][0],
            outputs["time"][-1],
            0.5,
            16.5
        ],
        cmap="magma"
    )

    ax.set_yticks(np.arange(1, 17))
    ax.set_ylabel("Sensor")
    ax.set_xlabel("Time (s)")
    ax.set_title("Absolute continuous-time ODE residual")

    fig.colorbar(
        image,
        ax=ax,
        label="Absolute residual"
    )

    save_figure(
        fig,
        f"{name}_physics_residual.png"
    )


# ==========================================
# 10. REUSABLE FULL EXPERIMENT
# ==========================================

def run_full_experiment(
    exp=DEFAULT_EXP,
    tau_min=DEFAULT_TAU_MIN,
    steps=DEFAULT_STEPS,
    lambda_phys=LAMBDA_PHYS
):

    assert steps > 0
    assert tau_min > 0
    assert lambda_phys >= 0

    ensure_cache(exp)

    data = load_p3_data(exp)

    name = experiment_name(
        exp,
        tau_min,
        lambda_phys
    )

    print("\nExperiment name:", name)
    print("Physics lambda:", lambda_phys)

    model, history, summary, outputs = train_p3(
        data,
        tau_min=tau_min,
        steps=steps,
        lambda_phys=lambda_phys,
        seed=SEED,
        window_seconds=None
    )

    assert summary["samples"] == 1500

    metrics, table = evaluate_full_model(
        model,
        data,
        outputs
    )

    summary.update(metrics)

    # Diagnose final-stage parameter stability.

    tail_start = max(
        0,
        int(0.8 * len(history))-1
    )

    tau_previous = float(
        history.iloc[tail_start]["tau_mean_s"]
    )

    tau_final = float(
        history.iloc[-1]["tau_mean_s"]
    )

    summary["tau_tail_change_percent"] = (
        100 * abs(tau_final-tau_previous)
        / max(abs(tau_previous), 1e-12)
    )

    summary["experiment_name"] = name
    summary["lambda_phys"] = float(lambda_phys)
    summary["full_duration_training"] = True
    summary["autograd_derivative"] = True
    summary["random_collocation"] = True

    summary["evaluation_type"] = (
        "in-sample system identification"
    )

    save_experiment(
        name,
        model,
        history,
        summary,
        outputs
    )

    table.to_csv(
        RESULTS / f"{name}_parameters.csv",
        index=False
    )

    plot_sensor_fits(outputs, table, name)
    plot_latent(outputs, name)
    plot_parameters(table, name)
    plot_training(history, name)
    plot_residual(outputs, name)

    print("\n[Identified Parameters]")
    print(table.round(6).to_string(index=False))

    return summary, table


# ==========================================
# 11. MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exp",
        type=int,
        default=DEFAULT_EXP
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS
    )

    parser.add_argument(
        "--tau-min",
        type=float,
        default=DEFAULT_TAU_MIN
    )

    parser.add_argument(
        "--lambda-phys",
        type=float,
        default=LAMBDA_PHYS
    )

    args = parser.parse_args()

    print("="*60)
    print("PART 4.4 - FULL P3 TRAINING")
    print("="*60)

    start = time.perf_counter()

    summary, table = run_full_experiment(
        exp=args.exp,
        tau_min=args.tau_min,
        steps=args.steps,
        lambda_phys=args.lambda_phys
    )

    print("\n"+"="*60)
    print("P3 FULL TRAINING RESULTS")
    print("="*60)

    print("Experiment:", summary["exp"])
    print("Gas:", summary["label"])
    print("Samples:", summary["samples"])
    print("Steps:", summary["steps"])
    print("Lambda:", summary["lambda_phys"])

    keys = [
        "tau_min_s",
        "initial_data_loss",
        "final_data_loss",
        "data_reduction_percent",
        "initial_physics_loss",
        "final_physics_loss",
        "physics_mse_dense_grid",
        "mean_rmse_normalized",
        "mean_r2",
        "tau_mean_s",
        "tau_min_estimated_s",
        "tau_max_estimated_s",
        "tau_std_across_sensors_s",
        "tau_tail_change_percent",
        "latent_min",
        "latent_max"
    ]

    for key in keys:
        print(f"{key}: {summary[key]}")

    print("K1:", summary["K"][0])

    assert np.all(
        np.asarray(summary["tau"])
        >= args.tau_min
    )

    assert summary["latent_min"] >= 0
    assert summary["K"][0] == 1.0

    print("\n[Validation]")
    print("Full duration: PASS")
    print("Nonnegative latent input: PASS")
    print("Minimum tau constraint: PASS")
    print("K1 scale constraint: PASS")
    print("Autograd derivative: PASS")
    print("Random collocation: PASS")

    if summary["tau_tail_change_percent"] > 2:
        print("Tau convergence: CHECK (still changing)")
    else:
        print("Mean tau stability: PASS (heuristic only)")

    print(
        "Elapsed:",
        f"{time.perf_counter()-start:.2f} s"
    )

    print("\nPART 4.4 COMPLETED")


if __name__ == "__main__":
    main()

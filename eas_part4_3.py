
"""
EAS SPS 2026/2027
Part 4.3 - P3 Smoke Training
Scale ambiguity and tau sensitivity.
"""

import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT
from eas_part4_2 import (
    FourierNet,
    load_p3_data,
    random_collocation,
    loss_components,
    physics_residual
)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

SEED = 2026
LAMBDA_PHYS = 0.01
LEARNING_RATE = 0.001
BATCH_SIZE = 128
N_COLLOCATION = 128
TAU_LIMITS = [0.1, 0.5, 2.0]

torch.set_num_threads(1)


# 1. REUSABLE TRAINING FUNCTION

def train_p3(
    data,
    tau_min=0.5,
    steps=400,
    lambda_phys=LAMBDA_PHYS,
    seed=SEED,
    window_seconds=None
):
    np.random.seed(seed)
    torch.manual_seed(seed)

    duration = data["duration"]

    model = FourierNet(
        duration=duration,
        tau_min=tau_min
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    if window_seconds is None:
        end = duration
    else:
        end = min(
            float(window_seconds),
            duration
        )

    mask = data["time"][:, 0] <= end

    t_data = data["time"][mask]
    y_data = data["y"][mask]

    history = []

    warmup = max(1, steps // 5)

    fixed_col = torch.linspace(
        0, end, 256
    ).reshape(-1, 1)

    def assess():
        with torch.enable_grad():
            total, ld, lp = loss_components(
                model,
                t_data,
                y_data,
                fixed_col,
                lambda_phys=lambda_phys
            )

        return (
            total.item(),
            ld.item(),
            lp.item()
        )

    initial_total, initial_data, initial_phys = (
        assess()
    )

    print(
        f"\nTraining tau_min={tau_min:g} s"
    )
    print("Samples:", len(t_data))
    print("Window end:", end)
    print("Initial data loss:", initial_data)
    print("Initial physics loss:", initial_phys)

    for step in range(1, steps + 1):

        ids = torch.randint(
            0, len(t_data), (BATCH_SIZE,)
        )

        tb = t_data[ids]
        yb = y_data[ids]

        # New random collocation points
        # at every iteration.

        tc = random_collocation(
            duration,
            n_points=N_COLLOCATION,
            start=0.0,
            end=end
        )

        # Gradually introduce physics loss.

        weight = lambda_phys * min(
            1.0, step / warmup
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        total, ld, lp = loss_components(
            model, tb, yb, tc,
            lambda_phys=weight
        )

        assert torch.isfinite(total)

        total.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        optimizer.step()

        history.append({
            "step": step,
            "lambda_phys": weight,
            "data_loss": ld.item(),
            "physics_loss": lp.item(),
            "total_loss": total.item(),
            "tau_mean_s": (
                model.tau().mean().item()
            )
        })

        if step == 1 or step % 100 == 0:
            print(
                f"Step {step:4d}/{steps} | "
                f"Data={ld.item():.6e} | "
                f"Physics={lp.item():.6e} | "
                f"Tau mean="
                f"{model.tau().mean().item():.3f}",
                flush=True
            )

    final_total, final_data, final_phys = (
        assess()
    )

    model.eval()

    with torch.no_grad():
        y_hat, u = model(t_data)

        tau = model.tau().numpy()
        K = model.K().numpy()

        prediction = y_hat.numpy()
        latent = u.numpy()

    reference = y_data.numpy()

    rmse = np.sqrt(
        np.mean(
            (prediction - reference)**2,
            axis=0
        )
    )

    assert np.isfinite(prediction).all()
    assert np.isfinite(tau).all()
    assert np.isfinite(K).all()
    assert np.isfinite(latent).all()
    assert np.all(tau >= tau_min)
    assert np.all(latent >= 0)
    assert K[0] == 1.0

    summary = {
        "exp": data["exp"],
        "label": data["label"],
        "seed": seed,
        "steps": steps,
        "samples": len(t_data),
        "window_end_s": end,
        "tau_min_s": tau_min,
        "lambda_phys": lambda_phys,
        "initial_total_loss": initial_total,
        "initial_data_loss": initial_data,
        "initial_physics_loss": initial_phys,
        "final_total_loss": final_total,
        "final_data_loss": final_data,
        "final_physics_loss": final_phys,
        "data_reduction_percent": (
            100 * (
                1 - final_data /
                max(initial_data, 1e-12)
            )
        ),
        "tau": tau.tolist(),
        "K": K.tolist(),
        "latent_min": float(latent.min()),
        "latent_max": float(latent.max()),
        "rmse_normalized": rmse.tolist(),
        "mean_rmse_normalized": float(
            rmse.mean()
        )
    }

    outputs = {
        "time": t_data.numpy().ravel(),
        "reference": reference,
        "prediction": prediction,
        "latent": latent.ravel(),
        "tau": tau,
        "K": K
    }

    return (
        model,
        pd.DataFrame(history),
        summary,
        outputs
    )


# 2. SAVE EXPERIMENT

def save_experiment(
    name, model, history, summary, outputs
):
    torch.save({
        "model_state_dict": model.state_dict(),
        "duration": model.duration,
        "tau_min": model.tau_min,
        "exp": summary["exp"],
        "seed": summary["seed"],
        "steps": summary["steps"]
    }, MODELS / f"{name}.pt")

    history.to_csv(
        RESULTS / f"{name}_history.csv",
        index=False
    )

    with open(
        RESULTS / f"{name}_training.json", "w"
    ) as f:
        json.dump(
            summary, f,
            indent=4, allow_nan=False
        )

    np.savez_compressed(
        RESULTS / f"{name}_predictions.npz",
        **outputs
    )


# 3. SYNTHETIC AMBIGUITY TEST

def test_scale_ambiguity():
    K = torch.tensor(
        [0.5, 1.0, 2.0],
        dtype=torch.float64
    )

    u = torch.linspace(
        0, 1, 100,
        dtype=torch.float64
    ).reshape(-1, 1)

    a = 3.0

    original = K * u

    alternative = (a * K) * (u / a)

    error = (
        original - alternative
    ).abs().max().item()

    print("\n[Scale Ambiguity Test]")
    print("Scale invariance error:", error)

    assert error < 1e-12

    print("SCALE AMBIGUITY: VERIFIED")

    return error


# 4. PLOT SMOKE RESULTS

def plot_smoke(outputs, history):
    t = outputs["time"]

    fig, axes = plt.subplots(
        4, 1, figsize=(11, 9),
        sharex=True
    )

    for ax, sensor in zip(
        axes[:3], [0, 7, 15]
    ):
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
        t, outputs["latent"],
        label="Shared latent input"
    )

    axes[3].set_ylabel("u(t)")
    axes[3].set_xlabel("Time (s)")
    axes[3].legend()
    axes[3].grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "part4_smoke_fit.png",
        dpi=300
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))

    for key in [
        "data_loss",
        "physics_loss",
        "total_loss"
    ]:
        ax.semilogy(
            history["step"],
            history[key].clip(lower=1e-12),
            label=key
        )

    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "part4_smoke_loss.png",
        dpi=300
    )

    plt.close(fig)


# 5. MAIN PROGRAM

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--steps", type=int, default=400
    )

    parser.add_argument(
        "--sensitivity", action="store_true"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PART 4.3 - AMBIGUITY AND SMOKE TRAINING")
    print("=" * 60)

    data = load_p3_data(102)

    ambiguity_error = test_scale_ambiguity()

    start = time.perf_counter()

    limits = (
        TAU_LIMITS
        if args.sensitivity
        else [0.5]
    )

    summaries = []

    for tau_min in limits:

        model, history, summary, outputs = (
            train_p3(
                data,
                tau_min=tau_min,
                steps=args.steps,
                window_seconds=100.0
            )
        )

        tag = str(tau_min).replace(".", "p")

        name = f"p3_smoke_tau{tag}"

        save_experiment(
            name, model,
            history, summary, outputs
        )

        summaries.append(summary)

        if tau_min == 0.5:
            plot_smoke(outputs, history)

        print("\n[Training Summary]")
        print(
            "Initial data loss:",
            summary["initial_data_loss"]
        )
        print(
            "Final data loss:",
            summary["final_data_loss"]
        )
        print(
            "Data loss reduction (%):",
            summary["data_reduction_percent"]
        )
        print(
            "Final physics loss:",
            summary["final_physics_loss"]
        )
        print(
            "Mean normalized RMSE:",
            summary["mean_rmse_normalized"]
        )
        print(
            "Tau range:",
            min(summary["tau"]),
            "to",
            max(summary["tau"])
        )
        print(
            "Latent range:",
            summary["latent_min"],
            "to",
            summary["latent_max"]
        )
        print("K1:", summary["K"][0])

    if args.sensitivity:

        table = pd.DataFrame([{
            "tau_min_s": s["tau_min_s"],
            "tau_mean_s": np.mean(s["tau"]),
            "tau_std_s": np.std(s["tau"]),
            "data_loss": s["final_data_loss"],
            "physics_loss": (
                s["final_physics_loss"]
            ),
            "mean_rmse": (
                s["mean_rmse_normalized"]
            )
        } for s in summaries])

        table.to_csv(
            RESULTS /
            "part4_tau_sensitivity_smoke.csv",
            index=False
        )

        print("\n[Tau Sensitivity]")
        print(
            table.round(6).to_string(index=False)
        )

    filename = (
        "part4_tau_sensitivity_smoke.json"
        if args.sensitivity
        else "part4_smoke_summary.json"
    )

    with open(RESULTS / filename, "w") as f:
        json.dump({
            "scale_ambiguity_error": (
                ambiguity_error
            ),
            "experiments": summaries
        }, f, indent=4, allow_nan=False)

    print("\n" + "=" * 60)
    print("P3 SMOKE TRAINING RESULTS")
    print("=" * 60)

    print("Experiments:", len(summaries))
    print("Steps per experiment:", args.steps)
    print("Nonnegative latent input: PASS")
    print("Minimum tau constraint: PASS")
    print("K1 fixed: PASS")
    print("Random collocation: YES")
    print(
        "Elapsed:",
        f"{time.perf_counter()-start:.2f} s"
    )

    if all(
        s["final_data_loss"]
        < s["initial_data_loss"]
        for s in summaries
    ):
        print("Data fitting improvement: PASS")
    else:
        print("Data fitting improvement: CHECK")

    print("Full duration training: NO")
    print("\nPART 4.3 SMOKE COMPLETED")


if __name__ == "__main__":
    main()

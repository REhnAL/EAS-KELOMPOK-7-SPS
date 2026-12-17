
"""
EAS SPS 2026/2027
Part 3.1 - P2 Inverse Problem

Dataset preparation, block labels,
neural estimator and physics-informed loss.
"""

import argparse
import copy
import inspect
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.nn import functional as F

from eas_data import ROOT
from eas_part2_2 import load_p1_data
from eas_part2_3 import load_checkpoint


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026
DEVICE = torch.device("cpu")

H = 20
WINDOW = 2 * H + 1

GUARD = 52
BLOCK_SIZE = 200

BATCH_SIZE = 256
LEARNING_RATE = 0.001

TRAIN_START = 1200
VAL_START = 19440
TEST_START = 24000

RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"

GAS_SCALE = torch.tensor(
    [600.0, 20.0],
    dtype=torch.float32
)

torch.set_num_threads(1)


def set_seed(seed):

    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# 1. LOAD P1 AND P2 DATA
# ==========================================

def prepare_p2_data():

    model, checkpoint = load_checkpoint(

        MODELS / "p1_asymmetric_chamber.pt"
    )

    data = load_p1_data(

        use_chamber=checkpoint["use_chamber"],

        delay_s=checkpoint["delay_s"]
    )

    path = (

        ROOT / "data" / "cache"

        / "uci322_co_derivatives.npz"
    )

    with np.load(path) as f:

        time = f["time"]

        channels = f["channels"].tolist()

        y = torch.tensor(

            f["log_conductance"],

            dtype=torch.float32
        )

        dy = torch.tensor(

            f["derivative_sg21"],

            dtype=torch.float32
        )

    if not np.array_equal(
        time, data["time"]
    ):

        raise RuntimeError(
            "Timestamp mismatch"
        )

    if channels != checkpoint["channels"]:

        raise RuntimeError(
            "Channel order mismatch"
        )

    if not torch.allclose(
        y, data["y"],
        atol=1e-6, rtol=1e-6
    ):

        raise RuntimeError(
            "Log conductance mismatch"
        )

    c = data["concentrations"].float()

    train = np.flatnonzero(

        (time >= TRAIN_START + GUARD)

        & (time < VAL_START - GUARD)
    )

    validation = np.flatnonzero(

        (time >= VAL_START + GUARD)

        & (time < TEST_START - GUARD)
    )

    test = np.flatnonzero(

        (time >= TEST_START + GUARD)

        & (time < time[-1] - GUARD)
    )

    # Training-only normalization.

    y_mean = y[train].mean(dim=0)

    y_std = y[train].std(
        dim=0, unbiased=False
    ).clamp_min(1e-6)

    # Normalize residual by RMS of
    # measured training derivatives.

    residual_scale = torch.sqrt(

        torch.mean(
            dy[train] ** 2,
            dim=0
        )

    ).clamp_min(1e-4)

    y_normalized = (

        (y - y_mean) / y_std
    )

    model.eval()

    for p in model.parameters():

        p.requires_grad_(False)

    return {

        "physics": model,

        "time": time,

        "channels": channels,

        "y": y,

        "dy": dy,

        "y_normalized": y_normalized,

        "c": c,

        "y_mean": y_mean,

        "y_std": y_std,

        "residual_scale": residual_scale,

        "train": train,

        "validation": validation,

        "test": test
    }


# ==========================================
# 2. BLOCK-WISE LABEL SAMPLING
# ==========================================

def select_label_blocks(
    train_indices,
    fraction,
    seed
):

    if not 0 < fraction <= 1:

        raise ValueError(
            "Invalid label fraction"
        )

    train_indices = np.asarray(
        train_indices
    )

    if not np.all(
        np.diff(train_indices) == 1
    ):

        raise ValueError(
            "Training must be contiguous"
        )

    n_blocks = (

        len(train_indices) // BLOCK_SIZE
    )

    blocks = train_indices[

        :n_blocks * BLOCK_SIZE

    ].reshape(n_blocks, BLOCK_SIZE)

    if n_blocks == 0:

        raise RuntimeError(
            "No complete label blocks"
        )

    rng = np.random.default_rng(seed)

    # Use a common random ordering so
    # smaller label sets are nested.

    order = rng.permutation(n_blocks)

    n_selected = min(

        n_blocks,

        max(
            1,
            int(np.floor(
                fraction * n_blocks + 0.5
            ))
        )
    )

    chosen = np.sort(
        order[:n_selected]
    )

    labeled = np.sort(

        blocks[chosen].ravel()
    )

    actual_fraction = (

        len(labeled)
        / (n_blocks * BLOCK_SIZE)
    )

    return labeled, {

        "requested_fraction": fraction,

        "actual_fraction":
            float(actual_fraction),

        "fraction_of_all_train_centers":
            float(
                len(labeled)
                / len(train_indices)
            ),

        "total_blocks": n_blocks,

        "selected_blocks": n_selected,

        "block_size_s": BLOCK_SIZE,

        "selected_block_ids":
            chosen.tolist(),

        "selected_block_starts":
            blocks[chosen, 0].tolist(),

        "labeled_samples": len(labeled),

        "unused_tail_samples":
            len(train_indices)
            - n_blocks * BLOCK_SIZE
    }


# ==========================================
# 3. NEURAL ESTIMATOR
# ==========================================

class GasEstimator(nn.Module):

    def __init__(
        self,
        n_sensors=15,
        half_window=H
    ):

        super().__init__()

        input_size = (

            (2 * half_window + 1)

            * n_sensors
        )

        self.network = nn.Sequential(

            nn.Linear(input_size, 128),
            nn.SiLU(),

            nn.Linear(128, 64),
            nn.SiLU(),

            nn.Linear(64, 32),
            nn.SiLU(),

            nn.Linear(32, 2)
        )

        self.register_buffer(

            "gas_scale",

            GAS_SCALE.clone()
        )

    def forward(self, x):

        x = x.flatten(start_dim=1)

        output = self.network(x)

        # Return nonnegative concentrations
        # in physical units (ppm).

        return (

            F.softplus(output)

            * self.gas_scale
        )


# ==========================================
# 4. SENSOR WINDOWS
# ==========================================

def make_windows(data, centers):

    centers = torch.as_tensor(

        centers,

        dtype=torch.long
    )

    offsets = torch.arange(
        -H, H + 1
    )

    indices = (

        centers[:, None]

        + offsets[None, :]
    )

    return data["y_normalized"][
        indices
    ]


# ==========================================
# 5. PHYSICS RESIDUAL
# ==========================================

def physics_residual(model, concentrations, y, dy):
    return model.residual(y, dy, concentrations)
    return residual

    # Equation (3) and (5) in the module.

    y_eq = model.equilibrium(
        concentrations
    )

    tau_up = model.tau_up
    tau_down = model.tau_down

    if callable(tau_up):
        tau_up = tau_up()

    if callable(tau_down):
        tau_down = tau_down()

    difference = y_eq - y

    tau = torch.where(

        difference >= 0,

        tau_up,

        tau_down
    )

    predicted_derivative = (

        difference / tau
    )

    return dy - predicted_derivative


# ==========================================
# 6. DATA AND PHYSICS LOSSES
# ==========================================

def loss_components(
    estimator,
    data,
    labeled_centers,
    physics_centers
):

    # Supervised loss:
    # only selected labeled blocks.

    x_label = make_windows(
        data,
        labeled_centers
    )

    c_pred = estimator(x_label)

    target = data["c"][
        labeled_centers
    ]

    data_loss = torch.mean(

        (
            (c_pred - target)
            / GAS_SCALE
        ) ** 2
    )

    # Physics loss:
    # any valid training center,
    # including unlabeled samples.

    x_phys = make_windows(

        data,
        physics_centers
    )

    c_phys = estimator(x_phys)

    residual = physics_residual(

        data["physics"],

        c_phys,

        data["y"][physics_centers],

        data["dy"][physics_centers]
    )

    physics_loss = torch.mean(

        (
            residual
            / data["residual_scale"]
        ) ** 2
    )

    return data_loss, physics_loss


# ==========================================
# 7. PREDICTION AND VALIDATION
# ==========================================

@torch.no_grad()
def predict(
    estimator,
    data,
    centers,
    batch_size=1024
):

    estimator.eval()

    outputs = []

    for start in range(
        0, len(centers), batch_size
    ):

        indices = centers[

            start:start + batch_size
        ]

        x = make_windows(
            data, indices
        )

        outputs.append(

            estimator(x).cpu()
        )

    return torch.cat(outputs, dim=0)


def validation_loss(
    estimator,
    data
):

    indices = data["validation"]

    prediction = predict(

        estimator,

        data,

        indices
    )

    target = data["c"][indices]

    return float(

        torch.mean(

            (
                (prediction - target)
                / GAS_SCALE
            ) ** 2
        )
    )


# ==========================================
# 8. REUSABLE TRAINING FUNCTION
# ==========================================

def train_estimator(
    data,
    fraction=0.1,
    lambda_phys=0.01,
    seed=2026,
    steps=200,
    model_name="p2_smoke"
):

    set_seed(seed)

    rng = np.random.default_rng(
        seed + 1000
    )

    labeled, label_info = (

        select_label_blocks(

            data["train"],

            fraction,

            seed
        )
    )

    estimator = GasEstimator(

        n_sensors=len(data["channels"])

    ).to(DEVICE)

    optimizer = torch.optim.Adam(

        estimator.parameters(),

        lr=LEARNING_RATE
    )

    initial_val = validation_loss(

        estimator,
        data
    )

    best_val = initial_val
    best_step = 0

    best_state = copy.deepcopy(

        estimator.state_dict()
    )

    history = []

    print("\n[Training Configuration]")

    print("Label fraction:", fraction)

    print(

        "Actual fraction:",

        label_info["actual_fraction"]
    )

    print(

        "Selected blocks:",

        label_info["selected_blocks"],

        "/",

        label_info["total_blocks"]
    )

    print(

        "Labeled samples:",

        len(labeled)
    )

    print("Lambda:", lambda_phys)

    print("Seed:", seed)

    print("Steps:", steps)

    print(

        "Initial validation loss:",

        f"{initial_val:.8e}"
    )

    for step in range(1, steps + 1):

        estimator.train()

        label_batch = rng.choice(

            labeled,

            BATCH_SIZE,

            replace=True
        )

        physics_batch = rng.choice(

            data["train"],

            BATCH_SIZE,

            replace=True
        )

        optimizer.zero_grad(

            set_to_none=True
        )

        loss_d, loss_p = loss_components(

            estimator,

            data,

            label_batch,

            physics_batch
        )

        if lambda_phys == 0:

            loss = loss_d

        else:

            loss = (

                loss_d

                + lambda_phys * loss_p
            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Nonfinite training loss"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(

            estimator.parameters(),

            max_norm=5.0,

            error_if_nonfinite=True
        )

        optimizer.step()

        row = {

            "step": step,

            "data_loss":
                float(loss_d.detach()),

            "physics_loss":
                float(loss_p.detach()),

            "total_loss":
                float(loss.detach()),

            "validation_loss": None
        }

        if (

            step == 1

            or step % 50 == 0

            or step == steps
        ):

            val = validation_loss(

                estimator,
                data
            )

            if not np.isfinite(val):

                raise RuntimeError(
                    "Nonfinite validation loss"
                )

            row["validation_loss"] = val

            if val < best_val:

                best_val = val

                best_step = step

                best_state = copy.deepcopy(

                    estimator.state_dict()
                )

            print(

                f"Step {step:4d} | "

                f"Data {row['data_loss']:.6e} | "

                f"Physics {row['physics_loss']:.6e} | "

                f"Val {val:.6e}",

                flush=True
            )

        history.append(row)

    estimator.load_state_dict(best_state)

    estimator.eval()

    frozen = all(

        not p.requires_grad

        for p in data["physics"].parameters()
    )

    if not frozen:

        raise RuntimeError(
            "P1 parameters are not frozen"
        )

    torch.save({

        "model_state_dict": best_state,

        "half_window": H,

        "channels": data["channels"],

        "y_mean": data["y_mean"],

        "y_std": data["y_std"],

        "residual_scale":
            data["residual_scale"],

        "gas_scale": GAS_SCALE,

        "label_fraction": fraction,

        "lambda_phys": lambda_phys,

        "seed": seed,

        "best_step": best_step

    }, MODELS / f"{model_name}.pt")

    history_df = pd.DataFrame(history)

    history_df.to_csv(

        RESULTS / f"{model_name}_history.csv",

        index=False
    )

    summary = {

        "initial_validation_loss":
            initial_val,

        "best_validation_loss":
            best_val,

        "best_step": best_step,

        "steps": steps,

        "lambda_phys": lambda_phys,

        "seed": seed,

        "labels": label_info,

        "p1_frozen": frozen,

        "test_used_for_optimization":
            False
    }

    with open(

        RESULTS / f"{model_name}_training.json",

        "w"

    ) as f:

        json.dump(

            summary,

            f,

            indent=4,

            allow_nan=False
        )

    return estimator, summary, history_df


# ==========================================
# 9. IMPLEMENTATION TESTS
# ==========================================

def run_tests(data):

    print("\n[Implementation Tests]")

    estimator = GasEstimator(
        len(data["channels"])
    )

    centers = data["train"][:16]

    x = make_windows(
        data, centers
    )

    c = estimator(x)

    residual = physics_residual(

        data["physics"],

        c,

        data["y"][centers],

        data["dy"][centers]
    )

    assert x.shape == (
        16, 41, 15
    )

    assert c.shape == (16, 2)

    assert residual.shape == (
        16, 15
    )

    assert torch.isfinite(c).all()

    
    assert torch.isfinite(residual).all()

    y_eq = data["physics"].equilibrium(c)
    diff = y_eq - data["y"][centers]

    tau_up = data["physics"].tau_up
    tau_down = data["physics"].tau_down

    if callable(tau_up):
        tau_up = tau_up()

    if callable(tau_down):
        tau_down = tau_down()

    tau = torch.where(
        diff >= 0,
        tau_up,
        tau_down
    )

    manual = data["dy"][centers] - diff / tau

    max_error = (residual - manual).abs().max().item()

    print("Residual method verification:", max_error)

    assert torch.allclose(
        residual,
        manual,
        atol=1e-6,
        rtol=1e-5
    )

    assert torch.all(c >= 0)


    print("Input shape:", tuple(x.shape))

    print("Output shape:", tuple(c.shape))

    print(

        "Residual shape:",

        tuple(residual.shape)
    )

    print("NONNEGATIVE OUTPUT: PASS")

    # Check that physics loss can train
    # the estimator even with frozen P1.

    estimator.zero_grad(
        set_to_none=True
    )

    loss = torch.mean(

        (
            residual
            / data["residual_scale"]
        ) ** 2
    )

    loss.backward()

    gradient_norm = sum(

        float(p.grad.detach().norm())

        for p in estimator.parameters()

        if p.grad is not None
    )

    assert np.isfinite(gradient_norm)

    assert gradient_norm > 0

    assert all(

        not p.requires_grad

        for p in data["physics"].parameters()
    )

    print(

        "Physics gradient norm:",

        f"{gradient_norm:.6e}"
    )

    print("PHYSICS AUTOGRAD: PASS")

    print("FROZEN P1: PASS")

    print(

        "Existing residual signature:",

        inspect.signature(
            data["physics"].residual
        )
    )

    # Label selection tests.

    train_set = set(data["train"])

    for fraction in [1.0, 0.1, 0.03]:

        labeled, info = select_label_blocks(

            data["train"],

            fraction,

            SEED
        )

        assert set(labeled).issubset(
            train_set
        )

        assert len(labeled) % BLOCK_SIZE == 0

        print(

            f"Label fraction {fraction}: "

            f"{info['selected_blocks']} blocks | "

            f"{len(labeled)} samples"
        )

    print("BLOCK LABEL SAMPLING: PASS")

    print("ALL IMPLEMENTATION TESTS PASSED")


# ==========================================
# 10. SMOKE TEST
# ==========================================

def part3():

    print("=" * 60)

    print("PART 3.1 - P2 ESTIMATOR")

    print("=" * 60)

    set_seed(SEED)

    data = prepare_p2_data()

    print("\n[Dataset]")

    for name in [

        "train",
        "validation",
        "test"
    ]:

        indices = data[name]

        print(

            f"{name}: "

            f"{len(indices)} samples | "

            f"{data['time'][indices[0]]:.0f}"

            f" - "

            f"{data['time'][indices[-1]]:.0f} s"
        )

    print("Window:", WINDOW)

    print("Guard:", GUARD, "s")

    print(

        "Residual scale min/max:",

        float(data["residual_scale"].min()),

        float(data["residual_scale"].max())
    )

    run_tests(data)

    estimator, summary, history = (

        train_estimator(

            data,

            fraction=0.1,

            lambda_phys=0.01,

            seed=SEED,

            steps=200,

            model_name="p2_smoke"
        )
    )

    # ======================================
    # SMOKE VALIDATION FIGURES
    # ======================================

    fig, axes = plt.subplots(

        2, 1,

        figsize=(10, 8)
    )

    axes[0].semilogy(

        history["step"],

        history["data_loss"],

        label="Data loss"
    )

    axes[0].semilogy(

        history["step"],

        0.01 * history["physics_loss"],

        label="Weighted physics loss"
    )

    axes[0].legend()

    axes[0].set_ylabel("Loss")

    val = history.dropna(

        subset=["validation_loss"]
    )

    axes[1].semilogy(

        val["step"],

        val["validation_loss"],

        "o-",

        label="Validation data loss"
    )

    axes[1].legend()

    axes[1].set_xlabel("Iteration")

    axes[1].set_ylabel("Normalized MSE")

    for ax in axes:

        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part3_smoke_loss.png",

        dpi=300
    )

    plt.close()

    # Plot validation only, not testing.

    indices = data["validation"][:1200]

    prediction = predict(

        estimator,

        data,

        indices
    ).numpy()

    target = data["c"][
        indices
    ].numpy()

    fig, axes = plt.subplots(

        2, 1,

        figsize=(12, 7),

        sharex=True
    )

    for i, name in enumerate(
        ["CO", "C2H4"]
    ):

        axes[i].plot(

            data["time"][indices],

            target[:, i],

            color="black",

            label="Chamber reference"
        )

        axes[i].plot(

            data["time"][indices],

            prediction[:, i],

            "--",

            label="Estimated"
        )

        axes[i].set_ylabel(
            f"{name} (ppm)"
        )

        axes[i].legend()

        axes[i].grid(alpha=0.3)

    axes[-1].set_xlabel("Time (s)")

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part3_smoke_prediction.png",

        dpi=300
    )

    plt.close()

    print("\n" + "=" * 60)

    print("P2 SMOKE TEST RESULTS")

    print("=" * 60)

    print(

        "Initial validation loss:",

        summary["initial_validation_loss"]
    )

    print(

        "Best validation loss:",

        summary["best_validation_loss"]
    )

    print("Best step:", summary["best_step"])

    print("P1 frozen:", summary["p1_frozen"])

    print("Test evaluation: NOT RUN")

    print("Checkpoint: p2_smoke.pt")

    if summary["best_step"] == 0:

        print(
            "WARNING: Validation did not improve"
        )

    print("\nPART 3.1 SMOKE TEST COMPLETED")


if __name__ == "__main__":

    part3()

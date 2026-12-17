
"""
EAS SPS 2026/2027
Part 2.2 - P1 System Identification

Multiple shooting with differentiable
MOX sensor simulation.
"""

import argparse
import copy
import json
import time as clock

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from eas_data import ROOT
from eas_physics import (
    MOXArray,
    chamber_response
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 2026

DEVICE = torch.device("cpu")

DT = 1.0

TRAIN_START = 1200
VAL_START = 19440
TEST_START = 24000

GUARD = 22

WINDOW = 120
BATCH_SIZE = 32

LEARNING_RATE = 0.01

MAX_STEPS = 1200
CHECK_EVERY = 50
PATIENCE = 8

TAU_CHAMBER = 12.0
TRANSPORT_DELAY = 0.0

CACHE = (
    ROOT / "data" / "cache"
    / "uci322_co_1hz.npz"
)

MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

for directory in [
    MODELS, RESULTS, FIGURES
]:

    directory.mkdir(exist_ok=True)

torch.set_num_threads(1)


def set_seed(seed=SEED):

    np.random.seed(seed)

    torch.manual_seed(seed)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_p1_data(
    use_chamber=True,
    delay_s=TRANSPORT_DELAY
):

    with np.load(CACHE) as data:

        df = pd.DataFrame(

            data["values"],

            columns=data[
                "columns"
            ].tolist()
        )

        fs = int(data["fs"])

    if fs != 1:

        raise ValueError(
            "Expected 1 Hz dataset"
        )

    time = df["time"].to_numpy()

    channels = [

        c for c in df.columns

        if c.startswith("S")
    ]

    concentrations = df[
        ["CO", "C2H4"]
    ].to_numpy(dtype=np.float64)

    G = df[channels].to_numpy(
        dtype=np.float64
    )

    if not np.all(
        np.isfinite(G) & (G > 0)
    ):

        raise ValueError(
            "Invalid conductance"
        )

    # Physics variable:
    # y = natural log of conductance.

    y = np.log(G)

    # Chamber is simulated before
    # cutting into shooting windows.

    if use_chamber:

        c_model = chamber_response(

            concentrations.copy(),

            dt=DT,

            tau_c=TAU_CHAMBER,

            delay_s=delay_s
        )

        c_model = torch.as_tensor(
            c_model,
            dtype=torch.float32,
            device=DEVICE
        ).detach()

    else:

        c_model = torch.as_tensor(

            concentrations.copy(),

            dtype=torch.float32,

            device=DEVICE
        )

    y = torch.as_tensor(

        y,

        dtype=torch.float32,

        device=DEVICE
    )

    if c_model.shape != (
        len(time), 2
    ):

        raise RuntimeError(
            "Chamber output shape mismatch"
        )

    if not torch.isfinite(c_model).all():

        raise ValueError(
            "Invalid chamber output"
        )

    if torch.any(c_model < 0):

        raise ValueError(
            "Negative concentration"
        )

    return {

        "time": time,

        "channels": channels,

        "concentrations": c_model,

        "y": y,

        "use_chamber": use_chamber,

        "delay_s": delay_s
    }


# ==========================================
# 3. CHRONOLOGICAL SPLIT
# ==========================================

def split_data(data):

    t = data["time"]

    train = np.flatnonzero(

        (t >= TRAIN_START + GUARD)

        & (t < VAL_START - GUARD)
    )

    validation = np.flatnonzero(

        (t >= VAL_START + GUARD)

        & (t < TEST_START - GUARD)
    )

    test = np.flatnonzero(

        t >= TEST_START + GUARD
    )

    return train, validation, test


def valid_window_starts(indices, window):

    if len(indices) < window:

        raise ValueError(
            "Split shorter than window"
        )

    if not np.all(
        np.diff(indices) == 1
    ):

        raise ValueError(
            "Non-contiguous split"
        )

    return indices[
        :len(indices) - window + 1
    ]


# ==========================================
# 4. MULTIPLE SHOOTING BATCH
# ==========================================

def make_batch(data, starts, window):

    starts = np.asarray(
        starts,
        dtype=np.int64
    )

    indices = (

        starts[:, None]

        + np.arange(window)[None, :]
    )

    indices = torch.as_tensor(

        indices,

        dtype=torch.long,

        device=DEVICE
    )

    # Shape: batch x time x 2 gases.

    c_batch = data[
        "concentrations"
    ][indices]

    # Shape: batch x time x sensors.

    y_batch = data["y"][indices]

    # Initial measured sensor states.

    y0 = y_batch[:, 0, :]

    return c_batch, y_batch, y0


# ==========================================
# 5. CREATE PHYSICS MODEL
# ==========================================

def create_model(
    data,
    train_indices,
    asymmetric=True
):

    model = MOXArray(

        n_sensors=len(
            data["channels"]
        ),

        dt=DT,

        asymmetric=asymmetric,

        tau_min=1.0

    ).to(DEVICE)

    # Initialize the baseline using
    # training data only.

    y_train = data["y"][
        train_indices
    ]

    baseline = torch.quantile(
        y_train,
        0.05,
        dim=0
    )

    with torch.no_grad():

        model.g0.copy_(
            baseline.reshape_as(model.g0)
        )

    return model


# ==========================================
# 6. MULTIPLE SHOOTING LOSS
# ==========================================

def shooting_loss(
    model,
    concentrations,
    y_measured,
    y0
):

    prediction = model.simulate(

        concentrations,

        y0
    )

    if prediction.shape != (
        y_measured.shape
    ):

        raise RuntimeError(

            f"Prediction shape "
            f"{prediction.shape} "
            f"!= target "
            f"{y_measured.shape}"
        )

    # Exclude the initial state from
    # loss because it is already given.

    loss = torch.mean(

        (

            prediction[:, 1:, :]

            - y_measured[:, 1:, :]

        ) ** 2
    )

    return loss, prediction


# ==========================================
# 7. VALIDATION LOSS
# ==========================================

@torch.no_grad()
def evaluate_windows(

    model,

    data,

    starts,

    window,

    batch_size=16
):

    model.eval()

    losses = []

    counts = []

    for offset in range(
        0, len(starts), batch_size
    ):

        selected = starts[
            offset:offset + batch_size
        ]

        c, y, y0 = make_batch(

            data,

            selected,

            window
        )

        loss, _ = shooting_loss(

            model,

            c,

            y,

            y0
        )

        losses.append(float(loss))

        counts.append(len(selected))

    return float(
        np.average(
            losses,
            weights=counts
        )
    )


# ==========================================
# 8. ONE-WINDOW OVERFIT TEST
# ==========================================

def overfit_test(
    data,
    train_indices
):

    print("\n[One-Window Overfit Test]")

    set_seed()

    model = create_model(

        data,

        train_indices,

        asymmetric=True
    )

    # Choose a training window with
    # sufficient concentration variation.

    candidates = valid_window_starts(

        train_indices,

        WINDOW
    )[::WINDOW]

    scores = []

    for start in candidates:

        c = data["concentrations"][
            start:start + WINDOW
        ]

        score = torch.std(

            c / torch.tensor(
                [600.0, 20.0]
            ),

            dim=0

        ).sum()

        scores.append(float(score))

    start = candidates[
        np.argmax(scores)
    ]

    c, y, y0 = make_batch(

        data,

        [start],

        WINDOW
    )

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE
    )

    losses = []

    initial_loss, initial_prediction = (
        shooting_loss(

            model,

            c,

            y,

            y0
        )
    )

    initial_prediction = (
        initial_prediction
        .detach()
        .cpu()
        .numpy()
    )

    initial_loss = float(
        initial_loss.detach()
    )

    print(

        "Window start:",

        data["time"][start],

        "s"
    )

    print(

        "Initial loss:",

        f"{initial_loss:.8e}"
    )

    best_loss = initial_loss

    best_state = copy.deepcopy(
        model.state_dict()
    )

    for step in range(1, 151):

        optimizer.zero_grad(
            set_to_none=True
        )

        loss, _ = shooting_loss(

            model,

            c,

            y,

            y0
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Nonfinite overfit loss"
            )

        current_loss = float(
            loss.detach()
        )

        losses.append(current_loss)

        if current_loss < best_loss:

            best_loss = current_loss

            best_state = copy.deepcopy(
                model.state_dict()
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(

            model.parameters(),

            max_norm=5.0,

            error_if_nonfinite=True
        )

        optimizer.step()

        if step % 25 == 0:

            print(

                f"Step {step:3d} | "

                f"Loss {current_loss:.8e}"
            )

    model.load_state_dict(best_state)

    with torch.no_grad():

        final_loss, prediction = (

            shooting_loss(

                model,

                c,

                y,

                y0
            )
        )

    final_loss = float(final_loss)

    improvement = 100 * (

        1 - final_loss
        / max(initial_loss, 1e-30)
    )

    print(

        "Final loss:",

        f"{final_loss:.8e}"
    )

    print(

        "Loss reduction:",

        f"{improvement:.3f}%"
    )

    # ======================================
    # OVERFIT FIGURE
    # ======================================

    sensor = data[
        "channels"
    ].index("S4")

    local_time = np.arange(WINDOW)

    fig, axes = plt.subplots(

        2, 1,

        figsize=(11, 8)
    )

    axes[0].semilogy(losses)

    axes[0].set_xlabel("Iteration")

    axes[0].set_ylabel("MSE")

    axes[0].set_title(
        "One-Window Overfit Loss"
    )

    axes[1].plot(

        local_time,

        y[0, :, sensor].cpu().numpy(),

        color="black",

        label="Measured"
    )

    axes[1].plot(

        local_time,

        initial_prediction[
            0, :, sensor
        ],

        linestyle=":",

        label="Before training"
    )

    axes[1].plot(

        local_time,

        prediction[
            0, :, sensor
        ].cpu().numpy(),

        linestyle="--",

        label="After training"
    )

    axes[1].set_xlabel("Time (s)")

    axes[1].set_ylabel("ln(G)")

    axes[1].set_title(
        "One-Window Response - S4"
    )

    axes[1].legend()

    for ax in axes:

        ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURES / "part2_overfit_test.png",

        dpi=300
    )

    plt.close()

    if improvement <= 0:

        raise RuntimeError(

            "Overfit loss did not improve"
        )

    print("OVERFIT TEST: PASS")

    return {

        "initial_loss": initial_loss,

        "final_loss": final_loss,

        "reduction_percent":
            improvement,

        "window_start_s":
            float(data["time"][start])
    }


# ==========================================
# 9. FULL MULTIPLE SHOOTING TRAINING
# ==========================================

def train_p1(

    data,

    train_indices,

    validation_indices,

    window=120,

    asymmetric=True,

    max_steps=1200,

    seed=2026,

    model_name="p1_asymmetric_chamber"
):

    set_seed(seed)

    rng = np.random.default_rng(seed)

    model = create_model(

        data,

        train_indices,

        asymmetric
    )

    train_starts = valid_window_starts(

        train_indices,

        window
    )

    val_starts = valid_window_starts(

        validation_indices,

        window

    )[::window]

    if len(val_starts) == 0:

        raise RuntimeError(
            "No validation windows"
        )

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE
    )

    scheduler = (
        torch.optim.lr_scheduler
        .ReduceLROnPlateau(

            optimizer,

            mode="min",

            factor=0.5,

            patience=3,

            min_lr=1e-5
        )
    )

    history = []

    initial_val = evaluate_windows(

        model,

        data,

        val_starts,

        window
    )

    best_val = initial_val

    best_step = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    patience_count = 0

    checkpoint = (

        MODELS

        / f"{model_name}.pt"
    )

    def save_checkpoint():

        torch.save({

            "model_state_dict":
                best_state,

            "channels":
                data["channels"],

            "n_sensors":
                len(data["channels"]),

            "dt": DT,

            "asymmetric": asymmetric,

            "tau_min": 1.0,

            "use_chamber":
                data["use_chamber"],

            "tau_chamber":
                TAU_CHAMBER,

            "delay_s":
                data["delay_s"],

            "window": window,

            "seed": seed,

            "best_step": best_step,

            "best_validation_loss":
                best_val

        }, checkpoint)

    save_checkpoint()

    print("\n[Full Training]")

    print("Model:", model_name)

    print("Window:", window)

    print("Batch size:", BATCH_SIZE)

    print(

        "Validation windows:",

        len(val_starts)
    )

    print(

        "Initial validation loss:",

        f"{initial_val:.8e}"
    )

    start_clock = clock.perf_counter()

    for step in range(
        1, max_steps + 1
    ):

        model.train()

        # New random windows at
        # every optimization iteration.

        starts = rng.choice(

            train_starts,

            size=BATCH_SIZE,

            replace=True
        )

        c, y, y0 = make_batch(

            data,

            starts,

            window
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        loss, _ = shooting_loss(

            model,

            c,

            y,

            y0
        )

        if not torch.isfinite(loss):

            raise RuntimeError(

                f"Nonfinite loss "
                f"at step {step}"
            )

        loss.backward()

        grad_norm = (
            torch.nn.utils.clip_grad_norm_(

                model.parameters(),

                max_norm=5.0,

                error_if_nonfinite=True
            )
        )

        optimizer.step()

        record = {

            "step": step,

            "train_loss":
                float(loss.detach()),

            "gradient_norm":
                float(grad_norm),

            "validation_loss": None,

            "learning_rate":
                optimizer.param_groups[0]["lr"]
        }

        if (

            step == 1

            or step % CHECK_EVERY == 0

            or step == max_steps
        ):

            val_loss = evaluate_windows(

                model,

                data,

                val_starts,

                window
            )

            if not np.isfinite(val_loss):

                raise RuntimeError(
                    "Nonfinite validation loss"
                )

            record[
                "validation_loss"
            ] = val_loss

            scheduler.step(val_loss)

            improved = val_loss < best_val

            if improved:

                best_val = val_loss

                best_step = step

                best_state = copy.deepcopy(
                    model.state_dict()
                )

                save_checkpoint()

                patience_count = 0

            else:

                patience_count += 1

            elapsed = (

                clock.perf_counter()

                - start_clock
            )

            marker = (
                "BEST" if improved else ""
            )

            print(

                f"Step {step:4d} | "

                f"Train {float(loss.detach()):.6e} | "

                f"Val {val_loss:.6e} | "

                f"{elapsed:.1f}s | "

                f"{marker}",

                flush=True
            )

            if patience_count >= PATIENCE:

                print("Early stopping")

                history.append(record)

                break

        history.append(record)

    model.load_state_dict(
        best_state
    )

    model.eval()

    # ======================================
    # SAVE TRAINING HISTORY
    # ======================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(

        RESULTS

        / f"{model_name}_history.csv",

        index=False
    )

    # ======================================
    # TRAINING LOSS FIGURE
    # ======================================

    val_history = history_df.dropna(

        subset=["validation_loss"]
    )

    rolling = (

        history_df["train_loss"]

        .rolling(
            25,
            min_periods=1
        )

        .mean()
    )

    plt.figure(figsize=(11, 6))

    plt.semilogy(

        history_df["step"],

        history_df["train_loss"],

        alpha=0.25,

        label="Training batch MSE"
    )

    plt.semilogy(

        history_df["step"],

        rolling,

        label="Training moving average"
    )

    plt.semilogy(

        val_history["step"],

        val_history["validation_loss"],

        "o-",

        label="Validation MSE"
    )

    plt.axvline(

        best_step,

        linestyle="--",

        color="black",

        label="Best checkpoint"
    )

    plt.xlabel("Optimization iteration")

    plt.ylabel("MSE")

    plt.title(

        f"P1 Multiple Shooting - W={window}"
    )

    plt.grid(alpha=0.3)

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        FIGURES

        / f"{model_name}_loss.png",

        dpi=300
    )

    plt.close()

    # ======================================
    # EXTRACT PHYSICAL PARAMETERS
    # ======================================

    def parameter_values(name):

        value = getattr(
            model, name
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

    parameters = {

        "channel": data["channels"],

        "g0": parameter_values("g0"),

        "kX": parameter_values("kX"),

        "kE": parameter_values("kE"),

        "beta": parameter_values("beta"),

        "tau_up_s":
            parameter_values("tau_up"),

        "tau_down_s":
            parameter_values("tau_down")
    }

    parameter_table = pd.DataFrame(
        parameters
    )

    parameter_table.to_csv(

        RESULTS

        / f"{model_name}_parameters.csv",

        index=False
    )

    print("\n[Identified Parameters]")

    print(

        parameter_table.round(5)

        .to_string(index=False)
    )

    # ======================================
    # TRAINING SUMMARY
    # ======================================

    elapsed = (

        clock.perf_counter()

        - start_clock
    )

    summary = {

        "model_name": model_name,

        "seed": seed,

        "window": window,

        "batch_size": BATCH_SIZE,

        "asymmetric": asymmetric,

        "use_chamber":
            data["use_chamber"],

        "transport_delay_s":
            data["delay_s"],

        "guard_s": GUARD,

        "initial_validation_loss":
            initial_val,

        "best_validation_loss":
            best_val,

        "best_step": best_step,

        "training_steps":
            len(history),

        "elapsed_seconds":
            elapsed,

        "checkpoint":
            str(checkpoint.relative_to(ROOT))
    }

    with open(

        RESULTS

        / f"{model_name}_training.json",

        "w"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,

            allow_nan=False
        )

    print("\n[Training Summary]")

    print(

        "Initial validation MSE:",

        f"{initial_val:.8e}"
    )

    print(

        "Best validation MSE:",

        f"{best_val:.8e}"
    )

    print("Best step:", best_step)

    print(

        "Validation loss reduction:",

        f"{100 * (1 - best_val / max(initial_val, 1e-30)):.3f}%"
    )

    print("Checkpoint:", checkpoint)

    print(

        "Test data used for training: NO"
    )

    if best_step == 0:

        print(

            "WARNING: No validation "

            "improvement over initialization"
        )

    return model, summary


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--smoke",

        action="store_true",

        help="Run short training test"
    )

    parser.add_argument(

        "--steps",

        type=int,

        default=MAX_STEPS
    )

    args = parser.parse_args()

    print("=" * 60)

    print(
        "PART 2.2 - MULTIPLE SHOOTING"
    )

    print("=" * 60)

    print("Device:", DEVICE)

    print("PyTorch:", torch.__version__)

    data = load_p1_data(

        use_chamber=True,

        delay_s=TRANSPORT_DELAY
    )

    train, validation, test = (

        split_data(data)
    )

    t = data["time"]

    print("\n[Dataset Split]")

    for name, indices in [

        ("Train", train),

        ("Validation", validation),

        ("Test", test)
    ]:

        print(

            f"{name}: "

            f"{len(indices)} samples | "

            f"{t[indices[0]]:.0f} - "

            f"{t[indices[-1]]:.0f} s"
        )

    print("Sensors:", len(data["channels"]))

    print("Guard interval:", GUARD, "s")

    overfit = overfit_test(

        data,

        train
    )

    steps = (

        100 if args.smoke

        else args.steps
    )

    if steps < 1:

        raise ValueError(
            "Steps must be positive"
        )

    name = (

        "p1_smoke"

        if args.smoke

        else "p1_asymmetric_chamber"
    )

    model, summary = train_p1(

        data,

        train,

        validation,

        window=WINDOW,

        asymmetric=True,

        max_steps=steps,

        seed=SEED,

        model_name=name
    )

    with open(

        RESULTS

        / f"{name}_overfit.json",

        "w"

    ) as file:

        json.dump(

            overfit,

            file,

            indent=4
        )

    print("\n" + "=" * 60)

    if args.smoke:

        print("SMOKE TRAINING COMPLETED")

    else:

        print("PART 2.2 COMPLETED")

    print("=" * 60)


if __name__ == "__main__":

    main()

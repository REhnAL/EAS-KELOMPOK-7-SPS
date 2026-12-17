import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent

CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"

for folder in [RESULTS, MODELS, FIGURES]:
    folder.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)

GAS_NAMES = {
    1: "Ethanol",
    2: "Ethylene",
    3: "Ammonia",
    4: "Acetaldehyde",
    5: "Acetone",
    6: "Toluene",
}

SEED = 2026


# ==========================================================
# REPRODUCIBILITY
# ==========================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor(x):
    return torch.tensor(x, dtype=torch.float32)


def batch_tensor(x):
    return torch.tensor(x, dtype=torch.long)


# ==========================================================
# FEATURE TRANSFORMATION
# ==========================================================

def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def resistance_features(x):

    # First feature of each sensor's eight features
    dr = x[:, ::8].astype(np.float64)

    valid = np.isfinite(dr) & (dr > 0)

    log_dr = np.zeros_like(dr)

    log_dr[valid] = np.log(dr[valid])

    return log_dr, valid


# ==========================================================
# DATA PREPARATION
# ==========================================================

def prepare_data(gas_id, seed=SEED):

    labeled = np.load(
        CACHE / "uci270_bonus_train.npz"
    )

    unlabeled = np.load(
        CACHE / "uci270_bonus_unlabeled.npz"
    )

    if "concentration" in unlabeled.files:
        raise RuntimeError(
            "Unlabeled cache contains concentration labels."
        )

    selected_labeled = (
        labeled["gas_id"].reshape(-1) == gas_id
    )

    selected_unlabeled = (
        unlabeled["gas_id"].reshape(-1) == gas_id
    )

    x = labeled["X"][selected_labeled].astype(np.float64)

    c = labeled["concentration"].reshape(-1)[
        selected_labeled
    ].astype(np.float64)

    b = labeled["batch"].reshape(-1)[
        selected_labeled
    ]

    xu = unlabeled["X"][
        selected_unlabeled
    ].astype(np.float64)

    bu = unlabeled["batch"].reshape(-1)[
        selected_unlabeled
    ]

    assert x.shape[1] == 128
    assert xu.shape[1] == 128
    assert np.all(c > 0)
    assert np.all(np.isin(b, [1, 2]))
    assert np.all(bu >= 3)

    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    # Split within early batches
    for batch in [1, 2]:

        indices = np.flatnonzero(b == batch)
        indices = rng.permutation(indices)

        if len(indices) < 2:
            train_indices.extend(indices)
            continue

        n_val = max(
            1,
            int(round(0.2 * len(indices)))
        )

        n_val = min(n_val, len(indices) - 1)

        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])

    tr = np.array(train_indices, dtype=int)
    va = np.array(val_indices, dtype=int)

    assert len(np.intersect1d(tr, va)) == 0

    # Normalize using training labels/features only
    xt = signed_log(x)
    xut = signed_log(xu)

    x_mean = xt[tr].mean(axis=0)
    x_std = xt[tr].std(axis=0)

    x_std = np.maximum(x_std, 1e-6)

    xn = np.clip(
        (xt - x_mean) / x_std,
        -10,
        10
    )

    xun = np.clip(
        (xut - x_mean) / x_std,
        -10,
        10
    )

    log_c = np.log(c)

    c_mean = float(log_c[tr].mean())

    c_std = max(
        float(log_c[tr].std()),
        1e-6
    )

    log_dr, valid = resistance_features(x)

    log_dru, valid_u = resistance_features(xu)

    # Physical residual scaling, training data only
    dr_scale = np.ones(16)

    for s in range(16):

        ok = valid[tr, s]

        if ok.sum() >= 2:

            dr_scale[s] = max(
                log_dr[tr, s][ok].std(),
                0.1
            )

    data = {
        "gas_id": gas_id,

        "x_train": tensor(xn[tr]),
        "x_val": tensor(xn[va]),
        "x_unlabeled": tensor(xun),

        "log_c_train": tensor(log_c[tr]),
        "log_c_val": tensor(log_c[va]),

        "b_train": batch_tensor(b[tr]),
        "b_val": batch_tensor(b[va]),
        "b_unlabeled": batch_tensor(bu),

        "dr_train": tensor(log_dr[tr]),
        "dr_unlabeled": tensor(log_dru),

        "mask_train": torch.tensor(valid[tr]),
        "mask_unlabeled": torch.tensor(valid_u),

        "dr_scale": tensor(dr_scale),

        "x_mean": x_mean,
        "x_std": x_std,

        "c_mean": c_mean,
        "c_std": c_std,
    }

    return data


# ==========================================================
# CONCENTRATION REGRESSOR
# ==========================================================

class GasRegressor(nn.Module):

    def __init__(self, c_mean, c_std):

        super().__init__()

        self.register_buffer(
            "c_mean",
            torch.tensor(float(c_mean))
        )

        self.register_buffer(
            "c_std",
            torch.tensor(float(c_std))
        )

        self.network = nn.Sequential(
            nn.Linear(128, 64),
            nn.SiLU(),

            nn.Linear(64, 32),
            nn.SiLU(),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        z = self.network(x).squeeze(-1)

        log_c = self.c_mean + self.c_std * z

        return log_c


# ==========================================================
# PHYSICS DECODER
# ==========================================================

class DriftDecoder(nn.Module):

    def __init__(self, n_sensors=16, n_batches=10):

        super().__init__()

        self.n_sensors = n_sensors
        self.n_batches = n_batches

        self.alpha = nn.Parameter(
            torch.zeros(n_sensors)
        )

        self.beta = nn.Parameter(
            torch.ones(n_sensors)
        )

        # Batch 1 is fixed as drift reference.
        # Only batches 2-10 are trainable.
        self.delta_rest = nn.Parameter(
            torch.zeros(n_batches - 1, n_sensors)
        )

    def drift_table(self):

        reference = self.delta_rest.new_zeros(
            (1, self.n_sensors)
        )

        return torch.cat(
            [reference, self.delta_rest],
            dim=0
        )

    def forward(self, log_c, batch):

        delta = self.drift_table()[batch - 1]

        prediction = (
            self.alpha.unsqueeze(0)
            + delta
            + self.beta.unsqueeze(0)
            * log_c.unsqueeze(-1)
        )

        return prediction

    def smoothness_loss(self):

        delta = self.drift_table()

        difference = delta[1:] - delta[:-1]

        return difference.square().mean()


# ==========================================================
# DECODER INITIALIZATION
# ==========================================================

def initialize_decoder(decoder, data):

    c = data["log_c_train"].numpy()

    dr = data["dr_train"].numpy()

    mask = data["mask_train"].numpy()

    alpha = np.zeros(16)
    beta = np.ones(16)

    for s in range(16):

        valid = mask[:, s]

        if valid.sum() >= 2:

            design = np.column_stack([
                np.ones(valid.sum()),
                c[valid]
            ])

            coef = np.linalg.lstsq(
                design,
                dr[valid, s],
                rcond=None
            )[0]

            alpha[s] = coef[0]
            beta[s] = coef[1]

    with torch.no_grad():

        decoder.alpha.copy_(
            tensor(alpha)
        )

        decoder.beta.copy_(
            tensor(beta)
        )


# ==========================================================
# LOSS FUNCTIONS
# ==========================================================

def masked_physics_loss(
    predicted,
    measured,
    mask,
    scale
):

    residual = (
        predicted - measured
    ) / scale

    if not mask.any():
        return predicted.sum() * 0.0

    return residual[mask].square().mean()


# ==========================================================
# IMPLEMENTATION TESTS
# ==========================================================

def implementation_tests(data):

    set_seed()

    model = GasRegressor(
        data["c_mean"],
        data["c_std"]
    )

    decoder = DriftDecoder()

    initialize_decoder(decoder, data)

    x = data["x_train"][:16]
    b = data["b_train"][:16]

    log_c = model(x)

    dr_pred = decoder(log_c, b)

    assert log_c.shape == (16,)
    assert dr_pred.shape == (16, 16)

    print("Regressor output:", tuple(log_c.shape))
    print("Decoder output:", tuple(dr_pred.shape))
    print("OUTPUT DIMENSIONS: PASS")

    # Synthetic physical equation test
    synthetic = DriftDecoder()

    with torch.no_grad():

        synthetic.alpha.fill_(2.0)
        synthetic.beta.fill_(0.7)
        synthetic.delta_rest.fill_(0.3)

    c_test = tensor([1.0, 2.0, 3.0])

    b_test = batch_tensor([1, 2, 10])

    actual = synthetic(c_test, b_test)

    expected = torch.tensor([
        [2.7] * 16,
        [3.7] * 16,
        [4.4] * 16
    ])

    error = (
        actual - expected
    ).abs().max().item()

    assert error < 1e-5

    print("Synthetic decoder error:", error)
    print("PHYSICS EQUATION: PASS")

    # Batch 1 reference
    reference = decoder.drift_table()[0]

    assert torch.all(reference == 0)

    print("BATCH 1 REFERENCE: PASS")

    # Gradient test using unlabeled later batches
    xu = data["x_unlabeled"][:32]
    bu = data["b_unlabeled"][:32]

    prediction = decoder(
        model(xu),
        bu
    )

    loss = masked_physics_loss(
        prediction,
        data["dr_unlabeled"][:32],
        data["mask_unlabeled"][:32],
        data["dr_scale"]
    )

    loss.backward()

    encoder_grad = sum(
        p.grad.abs().sum().item()
        for p in model.parameters()
        if p.grad is not None
    )

    drift_grad = (
        decoder.delta_rest.grad
        .abs().sum().item()
    )

    assert encoder_grad > 0
    assert drift_grad > 0

    print("Encoder gradient:", encoder_grad)
    print("Drift gradient:", drift_grad)

    print("PHYSICS AUTOGRAD: PASS")

    smooth = decoder.smoothness_loss()

    assert smooth.item() >= 0

    print("DRIFT SMOOTHNESS: PASS")

    invalid_fraction = (
        1.0
        - data["mask_train"]
        .float().mean().item()
    )

    print(
        "Masked nonpositive resistance:",
        f"{100 * invalid_fraction:.4f}%"
    )

    print("UNLABELED SEPARATION: PASS")

    print("ALL IMPLEMENTATION TESTS PASSED")


# ==========================================================
# MODEL TRAINING
# ==========================================================

def train_model(
    data,
    lambda_phys=0.1,
    gamma=0.01,
    steps=400,
    batch_size=64,
    seed=SEED
):

    set_seed(seed)

    model = GasRegressor(
        data["c_mean"],
        data["c_std"]
    )

    decoder = DriftDecoder()

    initialize_decoder(decoder, data)

    use_physics = lambda_phys > 0

    params = list(model.parameters())

    if use_physics:
        params += list(decoder.parameters())

    optimizer = torch.optim.Adam(
        params,
        lr=1e-3
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    def validation_loss():

        model.eval()

        with torch.no_grad():

            p = model(data["x_val"])

            loss = (
                (
                    p - data["log_c_val"]
                ) / data["c_std"]
            ).square().mean()

        model.train()

        return loss.item()

    initial_val = validation_loss()

    best_val = initial_val
    best_step = 0

    best_model = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
    }

    best_decoder = {
        k: v.detach().clone()
        for k, v in decoder.state_dict().items()
    }

    print("Initial validation loss:", initial_val)

    history = []

    for step in range(1, steps + 1):

        ids = torch.randint(
            len(data["x_train"]),
            (batch_size,),
            generator=generator
        )

        log_c = model(
            data["x_train"][ids]
        )

        data_loss = (
            (
                log_c - data["log_c_train"][ids]
            ) / data["c_std"]
        ).square().mean()

        physics_loss = torch.tensor(0.0)
        smooth_loss = torch.tensor(0.0)

        if use_physics:

            dr_label = decoder(
                log_c,
                data["b_train"][ids]
            )

            phys_labeled = masked_physics_loss(
                dr_label,
                data["dr_train"][ids],
                data["mask_train"][ids],
                data["dr_scale"]
            )

            uid = torch.randint(
                len(data["x_unlabeled"]),
                (batch_size,),
                generator=generator
            )

            log_cu = model(
                data["x_unlabeled"][uid]
            )

            dr_unlabel = decoder(
                log_cu,
                data["b_unlabeled"][uid]
            )

            phys_unlabeled = masked_physics_loss(
                dr_unlabel,
                data["dr_unlabeled"][uid],
                data["mask_unlabeled"][uid],
                data["dr_scale"]
            )

            physics_loss = 0.5 * (
                phys_labeled
                + phys_unlabeled
            )

            smooth_loss = decoder.smoothness_loss()

        total_loss = (
            data_loss
            + lambda_phys * physics_loss
            + gamma * smooth_loss
        )

        optimizer.zero_grad()

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            params,
            10.0
        )

        optimizer.step()

        if step == 1 or step % 20 == 0 or step == steps:

            val = validation_loss()

            record = {
                "step": step,
                "data_loss": data_loss.item(),
                "physics_loss": physics_loss.item(),
                "smooth_loss": smooth_loss.item(),
                "total_loss": total_loss.item(),
                "validation_loss": val
            }

            history.append(record)

            if val < best_val:

                best_val = val
                best_step = step

                best_model = {
                    k: v.detach().clone()
                    for k, v in model.state_dict().items()
                }

                best_decoder = {
                    k: v.detach().clone()
                    for k, v in decoder.state_dict().items()
                }

            if step == 1 or step % 100 == 0 or step == steps:

                print(
                    f"Step {step:4d}/{steps} | "
                    f"Data={data_loss.item():.6e} | "
                    f"Physics={physics_loss.item():.6e} | "
                    f"Val={val:.6e}"
                )

    model.load_state_dict(best_model)

    decoder.load_state_dict(best_decoder)

    model.eval()
    decoder.eval()

    summary = {
        "gas_id": int(data["gas_id"]),
        "lambda_phys": float(lambda_phys),
        "gamma": float(gamma),
        "seed": int(seed),
        "steps": int(steps),
        "best_step": int(best_step),

        "initial_validation_loss": float(initial_val),
        "best_validation_loss": float(best_val),

        "train_samples": len(data["x_train"]),
        "validation_samples": len(data["x_val"]),

        "unlabeled_samples_used": (
            len(data["x_unlabeled"])
            if use_physics else 0
        ),

        "late_batch_concentration_labels_used": False
    }

    return model, decoder, pd.DataFrame(history), summary


# ==========================================================
# MAIN SMOKE TEST
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gas",
        type=int,
        default=1
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=400
    )

    args = parser.parse_args()

    set_seed()

    print("=" * 60)
    print("BONUS 5.3 - PHYSICS DECODER")
    print("=" * 60)

    gas_name = GAS_NAMES[args.gas]

    data = prepare_data(args.gas)

    print("\n[Dataset]")

    print("Gas:", gas_name)

    print(
        "Training samples:",
        len(data["x_train"])
    )

    print(
        "Validation samples:",
        len(data["x_val"])
    )

    print(
        "Unlabeled samples:",
        len(data["x_unlabeled"])
    )

    print("Input features: 128")
    print("Physical sensor features: 16")
    print("Drift batches: 10")

    print("\n[Implementation Tests]")

    implementation_tests(data)

    print("\n[Smoke Training]")

    model, decoder, history, summary = train_model(
        data,
        lambda_phys=0.1,
        gamma=0.01,
        steps=args.steps
    )

    history.to_csv(
        RESULTS / "bonus_smoke_history.csv",
        index=False
    )

    drift = (
        decoder.drift_table()
        .detach().numpy()
    )

    drift_df = pd.DataFrame(
        drift,
        columns=[
            f"S{i}" for i in range(1, 17)
        ]
    )

    drift_df.insert(
        0,
        "batch",
        np.arange(1, 11)
    )

    drift_df.to_csv(
        RESULTS / "bonus_smoke_drift.csv",
        index=False
    )

    checkpoint = {
        "model": model.state_dict(),
        "decoder": decoder.state_dict(),

        "x_mean": data["x_mean"].tolist(),
        "x_std": data["x_std"].tolist(),

        "c_mean": data["c_mean"],
        "c_std": data["c_std"],

        "summary": summary
    }

    torch.save(
        checkpoint,
        MODELS / "bonus_smoke.pt"
    )

    reference_ok = np.all(drift[0] == 0)

    assert reference_ok

    assert np.isfinite(drift).all()

    summary["batch1_reference"] = bool(
        reference_ok
    )

    summary["validation_improved"] = bool(
        summary["best_validation_loss"]
        < summary["initial_validation_loss"]
    )

    with open(
        RESULTS / "bonus_smoke_results.json",
        "w"
    ) as f:

        json.dump(summary, f, indent=4)

    # Training loss figure
    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.semilogy(
        history["step"],
        history["data_loss"],
        label="Data loss"
    )

    ax.semilogy(
        history["step"],
        history["physics_loss"],
        label="Physics loss"
    )

    ax.semilogy(
        history["step"],
        history["validation_loss"],
        label="Validation loss"
    )

    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title(
        f"Bonus Smoke Training - {gas_name}"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "bonus_smoke_loss.png",
        dpi=200
    )

    plt.close(fig)

    # Drift figure
    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    for s in range(16):

        ax.plot(
            np.arange(1, 11),
            drift[:, s],
            marker="o",
            markersize=3,
            label=f"S{s+1}"
        )

    ax.set_xlabel("Batch")
    ax.set_ylabel("Log-resistance drift offset")
    ax.set_title(
        f"Estimated Sensor Drift - {gas_name}"
    )

    ax.grid(alpha=0.3)

    ax.legend(
        ncol=4,
        fontsize=8
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / "bonus_smoke_drift.png",
        dpi=200
    )

    plt.close(fig)

    print("\n" + "=" * 60)
    print("BONUS PHYSICS DECODER RESULTS")
    print("=" * 60)

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nBatch 1 drift reference: PASS")
    print("Finite drift parameters: PASS")
    print("Late batch concentration labels: NOT USED")
    print("Full six-gas training: NOT RUN")

    print("\nBONUS 5.3 COMPLETED")


if __name__ == "__main__":
    main()
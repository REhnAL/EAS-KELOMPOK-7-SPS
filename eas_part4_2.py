
"""
EAS SPS 2026/2027
Part 4.2 - Continuous-Time PINN

Fourier embedding, shared latent input,
automatic differentiation and random collocation.
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eas_data import ROOT

RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "cache"

SEED = 2026
N_SENSORS = 16
HIDDEN = 64
TAU_MIN = 0.5
INITIAL_TAU = 15.0

FREQUENCIES = [
    0.005, 0.01, 0.025, 0.075,
    0.15, 0.225, 0.30, 0.45
]

torch.set_num_threads(1)


# 1. LOAD PREPROCESSED DATA

def load_p3_data(exp=102):
    path = CACHE / f"uci308_exp{exp}_5hz.npz"

    with np.load(path) as f:
        time = f["time"].copy()
        signals = f["signals"].copy()
        label = str(f["label"].item())
        channels = f["channels"].tolist()
        fs = float(f["fs"])
        fb = float(f["fb"])

    t = torch.tensor(
        time, dtype=torch.float32
    ).reshape(-1, 1)

    y = torch.tensor(
        signals.T, dtype=torch.float32
    )

    assert t.shape == (1500, 1)
    assert y.shape == (1500, 16)
    assert torch.isfinite(y).all()

    return {
        "exp": exp,
        "label": label,
        "time": t,
        "y": y,
        "channels": channels,
        "fs": fs,
        "fb": fb,
        "duration": float(t[-1].item())
    }


# 2. FOURIER EMBEDDING

class FourierEmbedding(nn.Module):

    def __init__(self, duration):
        super().__init__()

        self.duration = float(duration)

        self.register_buffer(
            "frequencies",
            torch.tensor(
                FREQUENCIES,
                dtype=torch.float32
            ).reshape(1, -1)
        )

        self.output_dim = (
            1 + 2 * len(FREQUENCIES)
        )

    def forward(self, t):
        normalized_time = (
            2 * t / self.duration - 1
        )

        phase = (
            2 * torch.pi
            * t * self.frequencies
        )

        return torch.cat([
            normalized_time,
            torch.sin(phase),
            torch.cos(phase)
        ], dim=1)


# 3. CONTINUOUS-TIME PINN

class FourierNet(nn.Module):

    def __init__(
        self,
        duration,
        n_sensors=N_SENSORS,
        hidden=HIDDEN,
        tau_min=TAU_MIN
    ):
        super().__init__()

        self.duration = float(duration)
        self.n_sensors = n_sensors
        self.tau_min = float(tau_min)

        self.embedding = FourierEmbedding(
            duration
        )

        self.network = nn.Sequential(
            nn.Linear(
                self.embedding.output_dim,
                hidden
            ),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_sensors + 1)
        )

        initial_tau = max(
            INITIAL_TAU,
            self.tau_min + 1.0
        )

        self.log_tau = nn.Parameter(
            torch.full(
                (n_sensors,),
                np.log(
                    initial_tau - self.tau_min
                ),
                dtype=torch.float32
            )
        )

        # K1 = 1 fixes the scale ambiguity
        # between K and the latent input.

        self.log_k_rest = nn.Parameter(
            torch.zeros(n_sensors - 1)
        )

    def tau(self):
        return (
            self.tau_min
            + torch.exp(self.log_tau)
        )

    def K(self):
        first = torch.ones(
            1,
            device=self.log_k_rest.device,
            dtype=self.log_k_rest.dtype
        )

        return torch.cat([
            first,
            torch.exp(self.log_k_rest)
        ])

    def forward(self, t):
        features = self.embedding(t)
        output = self.network(features)

        y_hat = output[:, :self.n_sensors]

        u = F.softplus(
            output[:, self.n_sensors:]
        )

        return y_hat, u


# 4. AUTOGRAD TIME DERIVATIVES

def time_derivative(y_hat, t):
    derivatives = []

    for i in range(y_hat.shape[1]):

        derivative = torch.autograd.grad(
            outputs=y_hat[:, i:i+1],
            inputs=t,
            grad_outputs=torch.ones_like(
                y_hat[:, i:i+1]
            ),
            create_graph=True,
            retain_graph=True
        )[0]

        derivatives.append(derivative)

    return torch.cat(
        derivatives, dim=1
    )


# 5. PHYSICS RESIDUAL

def physics_residual(model, t):
    t = (
        t.detach()
        .clone()
        .requires_grad_(True)
    )

    y_hat, u = model(t)

    dy_dt = time_derivative(
        y_hat, t
    )

    tau = model.tau()
    K = model.K()

    residual = (
        tau * dy_dt
        + y_hat
        - K * u
    )

    return residual, y_hat, u, dy_dt


# 6. RANDOM COLLOCATION POINTS

def random_collocation(
    duration,
    n_points=128,
    start=0.0,
    end=None
):
    if end is None:
        end = duration

    assert 0 <= start < end <= duration

    return (
        start
        + (end - start)
        * torch.rand(n_points, 1)
    )


# 7. LOSS FUNCTION

def loss_components(
    model,
    t_data,
    y_data,
    t_collocation,
    lambda_phys=0.01
):
    y_hat, _ = model(t_data)

    data_loss = F.mse_loss(
        y_hat, y_data
    )

    residual, _, _, _ = (
        physics_residual(
            model, t_collocation
        )
    )

    physics_loss = torch.mean(
        residual ** 2
    )

    total_loss = (
        data_loss
        + lambda_phys * physics_loss
    )

    return (
        total_loss,
        data_loss,
        physics_loss
    )


# 8. ANALYTIC AUTOGRAD TEST

def test_autograd():
    f = 0.075

    t = torch.linspace(
        0, 100, 512,
        dtype=torch.float64
    ).reshape(-1, 1)

    t.requires_grad_(True)

    omega = 2 * torch.pi * f

    y = torch.cat([
        torch.sin(omega * t),
        torch.cos(omega * t)
    ], dim=1)

    expected = torch.cat([
        omega * torch.cos(omega * t),
        -omega * torch.sin(omega * t)
    ], dim=1)

    calculated = time_derivative(y, t)

    error = (
        calculated - expected
    ).abs().max().item()

    print("\n[Analytic Autograd Test]")
    print("Maximum absolute error:", error)

    assert error < 1e-10

    print("AUTOGRAD: PASS")

    return error


# 9. ANALYTIC PHYSICS TEST

def test_physics_equation():
    # Exact solution:
    # tau * dy/dt + y = K * u
    #
    # Constant u, initial y = 0.

    tau = 12.0
    K = 0.8
    u = 0.6

    t = torch.linspace(
        0, 100, 500,
        dtype=torch.float64
    ).reshape(-1, 1)

    t.requires_grad_(True)

    y = K * u * (
        1 - torch.exp(-t / tau)
    )

    dy_dt = time_derivative(y, t)

    residual = (
        tau * dy_dt
        + y
        - K * u
    )

    error = residual.abs().max().item()

    print("\n[Analytic ODE Test]")
    print("Maximum residual:", error)

    assert error < 1e-10

    print("PHYSICS EQUATION: PASS")

    return error


# 10. MODEL AND BACKPROPAGATION TEST

def test_model(data):
    model = FourierNet(
        duration=data["duration"]
    )

    t = data["time"][:32]

    y_hat, u = model(t)

    t_col = random_collocation(
        data["duration"],
        n_points=64
    )

    t_col_next = random_collocation(
        data["duration"],
        n_points=64
    )

    residual, _, _, derivative = (
        physics_residual(
            model, t_col
        )
    )

    print("\n[Model Architecture Test]")
    print("Time input:", tuple(t.shape))
    print("Sensor output:", tuple(y_hat.shape))
    print("Latent output:", tuple(u.shape))
    print("Residual:", tuple(residual.shape))
    print("Derivative:", tuple(derivative.shape))

    assert y_hat.shape == (32, 16)
    assert u.shape == (32, 1)
    assert residual.shape == (64, 16)
    assert derivative.shape == (64, 16)
    assert torch.all(u >= 0)
    assert torch.all(model.tau() >= TAU_MIN)
    assert model.K()[0].item() == 1.0

    assert not torch.equal(
        t_col, t_col_next
    )

    assert torch.isfinite(residual).all()

    print("Output dimensions: PASS")
    print("Nonnegative latent input: PASS")
    print("Minimum tau constraint: PASS")
    print("K1 scale constraint: PASS")
    print("Random collocation: PASS")

    total, loss_data, loss_phys = (
        loss_components(
            model,
            t,
            data["y"][:32],
            t_col
        )
    )

    total.backward()

    gradients = [
        p.grad
        for p in model.parameters()
    ]

    assert all(
        g is not None
        for g in gradients
    )

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    tau_grad = (
        model.log_tau.grad.norm().item()
    )

    k_grad = (
        model.log_k_rest.grad.norm().item()
    )

    assert tau_grad > 0
    assert k_grad > 0

    n_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\n[Backpropagation Test]")
    print("Data loss:", loss_data.item())
    print("Physics loss:", loss_phys.item())
    print("Total loss:", total.item())
    print("Tau gradient norm:", tau_grad)
    print("K gradient norm:", k_grad)
    print("Trainable parameters:", n_parameters)
    print("BACKPROPAGATION: PASS")

    return {
        "trainable_parameters": n_parameters,
        "initial_data_loss": loss_data.item(),
        "initial_physics_loss": loss_phys.item(),
        "initial_total_loss": total.item(),
        "tau_gradient_norm": tau_grad,
        "K_gradient_norm": k_grad,
        "output_shapes_correct": True,
        "latent_nonnegative": True,
        "K1_fixed": True,
        "random_collocation": True,
        "finite_gradients": True
    }


# 11. MAIN PROGRAM

def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("=" * 60)
    print("PART 4.2 - FOURIERNET AND AUTOGRAD")
    print("=" * 60)

    data = load_p3_data(exp=102)

    print("Experiment:", data["exp"])
    print("Gas:", data["label"])
    print("Duration:", data["duration"])
    print("Input samples:", len(data["time"]))
    print("Sensors:", N_SENSORS)
    print("Fourier frequencies:", FREQUENCIES)

    autograd_error = test_autograd()
    physics_error = test_physics_equation()
    architecture = test_model(data)

    summary = {
        "exp": data["exp"],
        "label": data["label"],
        "seed": SEED,
        "sensors": N_SENSORS,
        "hidden_width": HIDDEN,
        "hidden_layers": 3,
        "fourier_frequencies": FREQUENCIES,
        "embedding_dimension": 17,
        "tau_min_s": TAU_MIN,
        "initial_tau_s": INITIAL_TAU,
        "scale_constraint": "K1=1",
        "autograd_max_error": autograd_error,
        "analytic_ode_max_residual": physics_error,
        "architecture_tests": architecture
    }

    path = RESULTS / "part4_architecture_tests.json"

    with open(path, "w") as f:
        json.dump(
            summary, f,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 60)
    print("P3 ARCHITECTURE VALIDATION")
    print("=" * 60)

    print("Fourier embedding: PASS")
    print("Autograd derivative: PASS")
    print("Analytic physics equation: PASS")
    print("Random collocation: PASS")
    print("Parameter constraints: PASS")
    print("Backpropagation: PASS")
    print("Full training performed: NO")
    print("Saved:", path.name)

    print("\nPART 4.2 COMPLETED")


if __name__ == "__main__":
    main()

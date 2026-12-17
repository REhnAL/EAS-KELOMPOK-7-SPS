
"""
EAS SPS 2026/2027
Physics Model - Chamber and MOX Sensor Array

P1: System Identification
P2: Physics-Informed Inverse Problem
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt

from eas_data import ROOT


# ==========================================
# CONFIGURATION
# ==========================================

SEED = 2026

torch.manual_seed(SEED)
np.random.seed(SEED)

DT = 1.0

CHAMBER_VOLUME_ML = 60.0

FLOW_RATE_ML_MIN = 300.0

CHAMBER_TAU = (
    CHAMBER_VOLUME_ML
    / FLOW_RATE_ML_MIN
    * 60.0
)

FIGURES = ROOT / "figures"

FIGURES.mkdir(exist_ok=True)


# ==========================================
# 1. CHAMBER RESPONSE
# ==========================================

def chamber_response(
    concentrations,
    dt=1.0,
    tau_c=12.0,
    delay_s=0.0,
    initial=None
):

    """
    Exact ZOH chamber model.

    Input shape:
        (time, 2)

    Output shape:
        (time, 2)

    Gas order:
        CO, C2H4
    """

    x = torch.as_tensor(
        concentrations
    )

    if not x.is_floating_point():

        x = x.float()

    if x.ndim != 2 or x.shape[1] != 2:

        raise ValueError(
            "Expected shape (time, 2)"
        )

    if len(x) == 0:

        raise ValueError(
            "Empty concentration input"
        )

    if dt <= 0 or tau_c <= 0:

        raise ValueError(
            "dt and tau_c must be positive"
        )

    if delay_s < 0:

        raise ValueError(
            "Delay cannot be negative"
        )

    delay_steps = int(
        round(delay_s / dt)
    )

    a = math.exp(
        -dt / tau_c
    )

    if initial is None:

        previous = x[0]

    else:

        previous = torch.as_tensor(
            initial,
            dtype=x.dtype,
            device=x.device
        )

    output = []

    for n in range(len(x)):

        index = max(
            n - delay_steps,
            0
        )

        previous = (

            a * previous

            + (1 - a) * x[index]
        )

        output.append(previous)

    return torch.stack(
        output,
        dim=0
    )


# ==========================================
# 2. POSITIVE PARAMETER INITIALIZATION
# ==========================================

def inverse_softplus(x):

    x = torch.as_tensor(
        x,
        dtype=torch.float32
    )

    if torch.any(x <= 0):

        raise ValueError(
            "Positive initialization required"
        )

    return x + torch.log(
        -torch.expm1(-x)
    )


# ==========================================
# 3. MOX SENSOR ARRAY MODEL
# ==========================================

class MOXArray(nn.Module):

    def __init__(
        self,
        n_sensors=15,
        dt=1.0,
        asymmetric=True,
        tau_min=1.0
    ):

        super().__init__()

        self.n_sensors = n_sensors

        self.dt = float(dt)

        self.asymmetric = asymmetric

        self.tau_min = float(tau_min)

        if not (
            0 < self.dt
            < 2 * self.tau_min
        ):

            raise ValueError(
                "Euler stability condition "
                "is not satisfied"
            )

        # Baseline log-conductance.

        self.g0 = nn.Parameter(
            torch.full(
                (n_sensors,),
                8.0
            )
        )

        # Positive sensitivity parameters.

        self.raw_kX = nn.Parameter(

            inverse_softplus(
                torch.full(
                    (n_sensors,),
                    0.005
                )
            )
        )

        self.raw_kE = nn.Parameter(

            inverse_softplus(
                torch.full(
                    (n_sensors,),
                    0.05
                )
            )
        )

        # Positive response scaling.

        self.raw_beta = nn.Parameter(

            inverse_softplus(
                torch.full(
                    (n_sensors,),
                    0.5
                )
            )
        )

        # Positive rise time constants.

        self.raw_tau_up = nn.Parameter(

            inverse_softplus(
                torch.full(
                    (n_sensors,),
                    12.0 - self.tau_min
                )
            )
        )

        # Positive fall time constants.

        if asymmetric:

            self.raw_tau_down = nn.Parameter(

                inverse_softplus(
                    torch.full(
                        (n_sensors,),
                        35.0 - self.tau_min
                    )
                )
            )

    # ======================================
    # PHYSICAL PARAMETERS
    # ======================================

    @property
    def kX(self):

        return F.softplus(
            self.raw_kX
        )

    @property
    def kE(self):

        return F.softplus(
            self.raw_kE
        )

    @property
    def beta(self):

        return F.softplus(
            self.raw_beta
        )

    @property
    def tau_up(self):

        return (

            self.tau_min

            + F.softplus(
                self.raw_tau_up
            )
        )

    @property
    def tau_down(self):

        if not self.asymmetric:

            return self.tau_up

        return (

            self.tau_min

            + F.softplus(
                self.raw_tau_down
            )
        )

    # ======================================
    # EQUILIBRIUM RESPONSE
    # ======================================

    def equilibrium(self, concentrations):

        c = torch.as_tensor(

            concentrations,

            dtype=self.g0.dtype,

            device=self.g0.device
        )

        if c.shape[-1] != 2:

            raise ValueError(
                "Expected two gas concentrations"
            )

        # Supports both:
        # (time, 2)
        # (batch, time, 2)

        cX = c[..., 0:1]

        cE = c[..., 1:2]

        response = (

            self.kX * cX

            + self.kE * cE
        )

        return (

            self.g0

            + self.beta
            * torch.log1p(response)
        )

    # ======================================
    # SELECT ASYMMETRIC TAU
    # ======================================

    def select_tau(self, y, y_eq):

        return torch.where(

            y_eq >= y,

            self.tau_up,

            self.tau_down
        )

    # ======================================
    # DYNAMIC SIMULATION
    # ======================================

    def simulate(
        self,
        concentrations,
        y0
    ):

        """
        Forward Euler simulation.

        Single trajectory:
            concentrations: (T, 2)
            y0: (15,)

        Multiple shooting batch:
            concentrations: (B, T, 2)
            y0: (B, 15)

        Output:
            (T, 15) or (B, T, 15)
        """

        c = torch.as_tensor(

            concentrations,

            dtype=self.g0.dtype,

            device=self.g0.device
        )

        initial = torch.as_tensor(

            y0,

            dtype=self.g0.dtype,

            device=self.g0.device
        )

        if c.ndim not in (2, 3):

            raise ValueError(
                "Expected 2D or 3D concentration"
            )

        expected_shape = (
            c.shape[:-2]
            + (self.n_sensors,)
        )

        if initial.shape != expected_shape:

            raise ValueError(
                f"Expected y0 shape "
                f"{expected_shape}"
            )

        if c.shape[-2] < 1:

            raise ValueError(
                "Empty time dimension"
            )

        y_eq = self.equilibrium(c)

        y = initial

        outputs = [y]

        # Calculate positive parameters once
        # per simulation.

        tau_up = self.tau_up

        tau_down = self.tau_down

        for n in range(
            c.shape[-2] - 1
        ):

            target = y_eq[..., n, :]

            tau = torch.where(

                target >= y,

                tau_up,

                tau_down
            )

            y = y + self.dt * (
                target - y
            ) / tau

            outputs.append(y)

        return torch.stack(
            outputs,
            dim=-2
        )

    # ======================================
    # PHYSICS RESIDUAL
    # ======================================

    def residual(
        self,
        y,
        y_dot,
        concentrations
    ):

        """
        Residual for P2:

        r = dy/dt - (y_eq - y) / tau
        """

        y_eq = self.equilibrium(
            concentrations
        )

        tau = self.select_tau(
            y, y_eq
        )

        return (

            y_dot

            - (y_eq - y) / tau
        )

    # ======================================
    # EXPORT PHYSICAL PARAMETERS
    # ======================================

    def physical_parameters(self):

        return {

            "g0":
                self.g0.detach().cpu().tolist(),

            "kX":
                self.kX.detach().cpu().tolist(),

            "kE":
                self.kE.detach().cpu().tolist(),

            "beta":
                self.beta.detach().cpu().tolist(),

            "tau_up":
                self.tau_up.detach().cpu().tolist(),

            "tau_down":
                self.tau_down.detach().cpu().tolist()
        }

    def forward(
        self,
        concentrations,
        y0
    ):

        return self.simulate(
            concentrations,
            y0
        )


# ==========================================
# 4. UNIT TEST - CHAMBER
# ==========================================

def test_chamber():

    print("\n[Chamber Test]")

    time = torch.arange(
        0, 200,
        dtype=torch.float64
    )

    c = torch.zeros(
        (len(time), 2),
        dtype=torch.float64
    )

    c[20:, 0] = 200

    c[20:, 1] = 10

    output = chamber_response(

        c,

        dt=1,

        tau_c=12,

        delay_s=5
    )

    expected_632 = (

        200

        * (1 - math.exp(-1))
    )

    measured_632 = float(
        output[36, 0]
    )

    error = abs(
        measured_632
        - expected_632
    )

    print("Chamber tau:", CHAMBER_TAU)

    print(
        "Expected 63.2% response:",
        expected_632
    )

    print(
        "Simulated 63.2% response:",
        measured_632
    )

    print(
        "Absolute error:",
        error
    )

    assert error < 1e-8

    assert torch.all(
        output >= 0
    )

    print("CHAMBER TEST: PASS")

    return time, c, output


# ==========================================
# 5. UNIT TEST - MOX MODEL
# ==========================================

def test_mox():

    print("\n[MOX Model Test]")

    model = MOXArray(
        n_sensors=15,
        asymmetric=True
    )

    c = torch.zeros(
        (300, 2)
    )

    c[30:170, 0] = 200

    c[30:170, 1] = 10

    y0 = model.g0.detach().clone()

    prediction = model.simulate(
        c, y0
    )

    params = model.physical_parameters()

    count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    print(
        "Output shape:",
        tuple(prediction.shape)
    )

    print(
        "Trainable parameters:",
        count
    )

    print(
        "Initial tau up:",
        params["tau_up"][0]
    )

    print(
        "Initial tau down:",
        params["tau_down"][0]
    )

    assert prediction.shape == (
        300, 15
    )

    assert count == 90

    assert torch.isfinite(
        prediction
    ).all()

    assert torch.all(
        model.tau_up > 0
    )

    assert torch.all(
        model.tau_down > 0
    )

    # Validate batched simulation.

    c_batch = c.unsqueeze(0).repeat(
        4, 1, 1
    )

    y0_batch = y0.unsqueeze(0).repeat(
        4, 1
    )

    batch_prediction = model.simulate(
        c_batch,
        y0_batch
    )

    print(
        "Batched output shape:",
        tuple(batch_prediction.shape)
    )

    assert batch_prediction.shape == (
        4, 300, 15
    )

    assert torch.allclose(
        prediction,
        batch_prediction[0]
    )

    print("MOX MODEL TEST: PASS")

    return model, c, prediction


# ==========================================
# 6. UNIT TEST - PHYSICS RESIDUAL
# ==========================================

def test_residual(
    model,
    c,
    prediction
):

    print("\n[Physics Residual Test]")

    y = prediction[:-1]

    y_dot = (
        prediction[1:]
        - prediction[:-1]
    ) / model.dt

    residual = model.residual(

        y,

        y_dot,

        c[:-1]
    )

    error = float(

        residual.abs()
        .max()
        .detach()
    )

    print(
        "Maximum residual:",
        f"{error:.6e}"
    )

    # Euler simulation and residual
    # should agree within float32 precision.

    assert error < 1e-5

    print("RESIDUAL TEST: PASS")


# ==========================================
# 7. UNIT TEST - AUTOGRAD
# ==========================================

def test_gradients(
    model,
    prediction
):

    print("\n[Autograd Test]")

    model.zero_grad()

    target = torch.full_like(
        prediction,
        8.5
    )

    loss = torch.mean(
        (prediction - target) ** 2
    )

    loss.backward()

    for name, parameter in (
        model.named_parameters()
    ):

        assert parameter.grad is not None

        assert torch.isfinite(
            parameter.grad
        ).all()

        norm = float(
            parameter.grad.norm()
        )

        print(

            f"{name}: "
            f"gradient norm={norm:.6e}"
        )

    print("AUTOGRAD TEST: PASS")


# ==========================================
# 8. UNIT TEST - SYMMETRIC MODEL
# ==========================================

def test_symmetric():

    print("\n[Symmetric Model Test]")

    model = MOXArray(

        n_sensors=15,

        asymmetric=False
    )

    count = sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad
    )

    assert count == 75

    assert torch.allclose(

        model.tau_up,

        model.tau_down
    )

    print(
        "Trainable parameters:",
        count
    )

    print("SYMMETRIC MODEL TEST: PASS")


# ==========================================
# 9. FIGURE - CHAMBER MODEL
# ==========================================

def plot_chamber(time, c, output):

    t = time.detach().cpu().numpy()

    c = c.detach().cpu().numpy()

    output = (
        output.detach().cpu().numpy()
    )

    fig, axes = plt.subplots(

        2, 1,

        figsize=(10, 7),

        sharex=True
    )

    for i, gas in enumerate(
        ["CO", "C2H4"]
    ):

        axes[i].step(

            t,

            c[:, i],

            where="post",

            label="Inlet concentration"
        )

        axes[i].plot(

            t,

            output[:, i],

            label="Chamber concentration"
        )

        axes[i].set_ylabel(
            f"{gas} (ppm)"
        )

        axes[i].legend()

        axes[i].grid(alpha=0.3)

    axes[-1].set_xlabel(
        "Time (s)"
    )

    fig.suptitle(
        "Chamber Physics Model - Synthetic Test"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part2_chamber_test.png",

        dpi=300
    )

    plt.close()


# ==========================================
# 10. FIGURE - MOX RESPONSE
# ==========================================

def plot_mox(model, c, prediction):

    time = np.arange(len(c))

    c_np = c.detach().cpu().numpy()

    pred = (
        prediction.detach().cpu().numpy()
    )

    eq = (

        model.equilibrium(c)

        .detach()

        .cpu()

        .numpy()
    )

    fig, axes = plt.subplots(

        3, 1,

        figsize=(10, 9),

        sharex=True
    )

    axes[0].step(

        time,

        c_np[:, 0],

        where="post",

        label="CO"
    )

    axes[1].step(

        time,

        c_np[:, 1],

        where="post",

        label="C2H4"
    )

    axes[2].plot(

        time,

        eq[:, 0],

        "--",

        label="Equilibrium response"
    )

    axes[2].plot(

        time,

        pred[:, 0],

        label="Dynamic response"
    )

    axes[0].set_ylabel("CO (ppm)")

    axes[1].set_ylabel("C2H4 (ppm)")

    axes[2].set_ylabel("ln(G)")

    axes[2].set_xlabel("Time (s)")

    for ax in axes:

        ax.legend()

        ax.grid(alpha=0.3)

    fig.suptitle(
        "MOX Asymmetric Dynamics - Synthetic Test"
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES
        / "part2_mox_test.png",

        dpi=300
    )

    plt.close()


# ==========================================
# 11. MAIN
# ==========================================

def main():

    print("=" * 60)

    print(
        "PART 2.1 - PHYSICS MODEL VALIDATION"
    )

    print("=" * 60)

    print("PyTorch:", torch.__version__)

    print("Device: CPU")

    time, c, chamber = test_chamber()

    model, c_mox, prediction = test_mox()

    test_residual(
        model, c_mox, prediction
    )

    test_gradients(
        model, prediction
    )

    test_symmetric()

    plot_chamber(
        time, c, chamber
    )

    plot_mox(
        model, c_mox, prediction
    )

    print("\n" + "=" * 60)

    print("PHYSICS MODEL RESULTS")

    print("=" * 60)

    print("Chamber response: PASS")

    print("MOX simulation: PASS")

    print("Batched simulation: PASS")

    print("Physics residual: PASS")

    print("Autograd: PASS")

    print("Symmetric model: PASS")

    print(
        "\nALL PHYSICS MODEL TESTS PASSED"
    )

    print("PART 2.1 COMPLETED")


if __name__ == "__main__":

    main()

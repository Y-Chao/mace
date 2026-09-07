"""Tests for the adaptive (force-norm-weighted) forces loss, its CLI wiring,
and the loss classes."""

import numpy as np
import pytest
import torch

from mace.data import AtomicData, Configuration
from mace.modules import (
    WeightedEnergyForcesAdaptiveLoss,
    WeightedEnergyForcesLoss,
    WeightedHuberEnergyForcesAdaptiveLoss,
)
from mace.modules.loss import (
    mean_force_norm_weighted_huber_forces,
    mean_force_norm_weighted_squared_error_forces,
    mean_squared_error_forces,
    weighted_mean_squared_error_energy,
)
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.scripts_utils import get_loss_fn, get_swa


@pytest.fixture(name="config")
def _config():
    return Configuration(
        atomic_numbers=np.array([8, 1, 1]),
        positions=np.array(
            [
                [0.0, -2.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        ),
        properties={
            "forces": np.array(
                [
                    [0.0, -1.3, 0.0],
                    [1.0, 0.2, 0.0],
                    [0.0, 1.1, 0.3],
                ]
            ),
            "energy": -1.5,
            "stress": np.array([1.0, 0.0, 0.5, 0.0, -1.0, 0.0]),
        },
        property_weights={
            "forces": 1.0,
            "energy": 1.0,
            "stress": 1.0,
        },
    )


@pytest.fixture(name="table")
def _table():
    return AtomicNumberTable([1, 8])


@pytest.fixture(autouse=True)
def _set_torch_default_dtype():
    torch.set_default_dtype(torch.float64)


@pytest.fixture(name="batch")
def _batch(config, table):
    data = AtomicData.from_config(config, z_table=table, cutoff=3.0)
    data_loader = torch_geometric.dataloader.DataLoader(
        dataset=[data, data],
        batch_size=2,
        shuffle=False,
        drop_last=False,
    )
    return next(iter(data_loader))


# ---------------------------------------------------------------------------
# Adaptive forces loss helper correctness
# ---------------------------------------------------------------------------


def test_adaptive_forces_zero_when_aligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces}
    loss = mean_force_norm_weighted_squared_error_forces(
        batch, pred, alpha=1.0, decay_type="exponential"
    )
    assert loss.item() == pytest.approx(0.0)


def test_adaptive_forces_alpha_zero_equals_plain_mse(batch):
    """With alpha=0 the modulation is 1 everywhere: adaptive == plain MSE."""
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    adaptive = mean_force_norm_weighted_squared_error_forces(
        batch, pred, alpha=0.0, decay_type="exponential"
    ).item()
    plain = mean_squared_error_forces(batch, pred).item()
    assert adaptive == pytest.approx(plain)


def test_adaptive_forces_matches_manual_formula(batch):
    """Per-atom loss = exp(-alpha*||F_ref||) * mean_c(err_c^2)."""
    alpha = 1.5
    batch_mod = batch.clone()
    # Known per-atom reference norms: [1, 2, 3, 4, 5, 6] along z
    batch_mod.forces = torch.zeros_like(batch.forces)
    batch_mod.forces[:, 2] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=batch.forces.dtype
    )
    # Same absolute error of 0.2 in x for every atom
    err = torch.zeros_like(batch.forces)
    err[:, 0] = 0.2
    pred = {"energy": batch.energy, "forces": batch_mod.forces + err}

    loss = mean_force_norm_weighted_squared_error_forces(
        batch_mod, pred, alpha=alpha, decay_type="exponential"
    ).item()

    ref_norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    weights = np.exp(-alpha * ref_norms)
    expected = np.mean(weights * (0.2**2 / 3.0))
    assert loss == pytest.approx(expected)


def test_adaptive_forces_inverse_and_sigmoid_forms(batch):
    """Inverse and sigmoid modulations follow their closed-form expressions."""
    alpha = 0.8
    batch_mod = batch.clone()
    batch_mod.forces = torch.zeros_like(batch.forces)
    batch_mod.forces[:, 2] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=batch.forces.dtype
    )
    err = torch.zeros_like(batch.forces)
    err[:, 0] = 0.2
    pred = {"energy": batch.energy, "forces": batch_mod.forces + err}

    ref_norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    err_sq = 0.2**2 / 3.0

    loss_inv = mean_force_norm_weighted_squared_error_forces(
        batch_mod, pred, alpha=alpha, decay_type="inverse"
    ).item()
    expected_inv = np.mean((1.0 / (1.0 + alpha * ref_norms)) * err_sq)
    assert loss_inv == pytest.approx(expected_inv)

    c = 1.0 / alpha
    expected_sig = np.mean(
        (2.0 * torch.sigmoid(torch.tensor(alpha * (c - ref_norms))).numpy()) * err_sq
    )
    loss_sig = mean_force_norm_weighted_squared_error_forces(
        batch_mod, pred, alpha=alpha, decay_type="sigmoid"
    ).item()
    assert loss_sig == pytest.approx(expected_sig)


def test_adaptive_forces_unknown_decay_type_raises(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.1}
    with pytest.raises(ValueError):
        mean_force_norm_weighted_squared_error_forces(
            batch, pred, alpha=1.0, decay_type="banana"
        )


# ---------------------------------------------------------------------------
# Baseline-preserving modulation (decay_type="baseline")
# ---------------------------------------------------------------------------


def test_adaptive_forces_baseline_matches_manual_formula(batch):
    """w_i = 1 + beta * exp(-(||F_ref_i||/sigma)^2); alpha is unused."""
    beta = 2.0
    sigma = 1.5
    batch_mod = batch.clone()
    batch_mod.forces = torch.zeros_like(batch.forces)
    batch_mod.forces[:, 2] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=batch.forces.dtype
    )
    err = torch.zeros_like(batch.forces)
    err[:, 0] = 0.2
    pred = {"energy": batch.energy, "forces": batch_mod.forces + err}

    loss = mean_force_norm_weighted_squared_error_forces(
        batch_mod, pred, alpha=0.0, decay_type="baseline", beta=beta, sigma=sigma
    ).item()

    ref_norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    weights = 1.0 + beta * np.exp(-((ref_norms / sigma) ** 2))
    expected = np.mean(weights * (0.2**2 / 3.0))
    assert loss == pytest.approx(expected)


def test_adaptive_forces_baseline_beta_zero_equals_plain_mse(batch):
    """beta=0 gives w_i = 1 everywhere: baseline == plain MSE."""
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    baseline = mean_force_norm_weighted_squared_error_forces(
        batch, pred, alpha=1.0, decay_type="baseline", beta=0.0, sigma=0.5
    ).item()
    plain = mean_squared_error_forces(batch, pred).item()
    assert baseline == pytest.approx(plain)


def test_adaptive_forces_baseline_large_forces_keep_unit_weight(batch):
    """For very large reference forces w_i -> 1: loss approaches plain MSE."""
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    batch_large = batch.clone()
    batch_large.forces = batch.forces * 100.0
    pred_large = {"energy": batch.energy, "forces": batch_large.forces + 0.3}

    baseline = mean_force_norm_weighted_squared_error_forces(
        batch_large, pred_large, alpha=1.0, decay_type="baseline",
        beta=2.0, sigma=1.0,
    ).item()
    plain = mean_squared_error_forces(batch_large, pred_large).item()
    # exp(-(130/1)^2) ~ 0: weight is 1 up to numerical precision
    assert baseline == pytest.approx(plain, abs=1e-12)


def test_adaptive_forces_baseline_amplifies_small_forces(batch):
    """Small forces get weight up to 1+beta: same abs error on weaker forces
    yields a larger loss than on stronger forces, while plain MSE is equal."""
    abs_err = 0.3
    beta = 1.0
    sigma = 1.0

    pred_strong = {"energy": batch.energy, "forces": batch.forces + abs_err}
    loss_strong = mean_force_norm_weighted_squared_error_forces(
        batch, pred_strong, alpha=1.0, decay_type="baseline",
        beta=beta, sigma=sigma,
    ).item()

    batch_weak = batch.clone()
    batch_weak.forces = batch.forces * 0.1
    pred_weak = {"energy": batch.energy, "forces": batch_weak.forces + abs_err}
    loss_weak = mean_force_norm_weighted_squared_error_forces(
        batch_weak, pred_weak, alpha=1.0, decay_type="baseline",
        beta=beta, sigma=sigma,
    ).item()

    assert loss_weak > loss_strong
    # Sanity check: plain MSE treats both cases identically
    assert mean_squared_error_forces(batch, pred_strong).item() == pytest.approx(
        mean_squared_error_forces(batch_weak, pred_weak).item()
    )


def test_adaptive_huber_baseline_matches_manual_formula(batch):
    beta = 2.0
    sigma = 1.0
    delta = 0.5
    batch_mod = batch.clone()
    batch_mod.forces = torch.zeros_like(batch.forces)
    batch_mod.forces[:, 2] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=batch.forces.dtype
    )
    err = torch.zeros_like(batch.forces)
    err[:, 0] = 0.2  # |err| = 0.2 < delta: quadratic regime
    pred_forces = batch_mod.forces + err

    loss = mean_force_norm_weighted_huber_forces(
        batch_mod.forces, pred_forces, alpha=0.0, decay_type="baseline",
        beta=beta, sigma=sigma, huber_delta=delta,
    ).item()

    ref_norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    weights = 1.0 + beta * np.exp(-((ref_norms / sigma) ** 2))
    expected = np.mean(weights * (0.2**2 / 2.0 / 3.0))
    assert loss == pytest.approx(expected)


def test_adaptive_forces_small_forces_amplified(batch):
    """Same absolute error gives a larger adaptive loss for weaker reference
    forces (weights increase monotonically as ||F_ref|| decreases)."""
    abs_err = 0.3
    alpha = 1.0

    pred_strong = {"energy": batch.energy, "forces": batch.forces + abs_err}
    loss_strong = mean_force_norm_weighted_squared_error_forces(
        batch, pred_strong, alpha=alpha, decay_type="exponential"
    ).item()

    batch_weak = batch.clone()
    batch_weak.forces = batch.forces * 0.1
    pred_weak = {"energy": batch.energy, "forces": batch_weak.forces + abs_err}
    loss_weak = mean_force_norm_weighted_squared_error_forces(
        batch_weak, pred_weak, alpha=alpha, decay_type="exponential"
    ).item()

    assert loss_weak > loss_strong


# ---------------------------------------------------------------------------
# Adaptive Huber forces loss helper
# ---------------------------------------------------------------------------


def test_adaptive_huber_alpha_zero_equals_plain_huber(batch):
    """With alpha=0 the modulation is 1: adaptive Huber == plain Huber."""
    delta = 0.01
    pred_forces = batch.forces + 0.3
    adaptive = mean_force_norm_weighted_huber_forces(
        batch.forces, pred_forces, alpha=0.0, decay_type="exponential",
        huber_delta=delta,
    ).item()
    plain = torch.nn.functional.huber_loss(
        batch.forces, pred_forces, reduction="mean", delta=delta
    ).item()
    assert adaptive == pytest.approx(plain)


def test_adaptive_huber_matches_manual_formula(batch):
    alpha = 1.0
    delta = 0.5
    batch_mod = batch.clone()
    batch_mod.forces = torch.zeros_like(batch.forces)
    batch_mod.forces[:, 2] = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=batch.forces.dtype
    )
    err = torch.zeros_like(batch.forces)
    err[:, 0] = 0.2  # |err| = 0.2 < delta: quadratic regime
    pred_forces = batch_mod.forces + err

    loss = mean_force_norm_weighted_huber_forces(
        batch_mod.forces, pred_forces, alpha=alpha, decay_type="exponential",
        huber_delta=delta,
    ).item()

    ref_norms = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    weights = np.exp(-alpha * ref_norms)
    expected = np.mean(weights * (0.2**2 / 2.0 / 3.0))
    assert loss == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Loss class integration
# ---------------------------------------------------------------------------


def test_adaptive_module_forward_matches_components(batch):
    """forward == energy_weight * energy + forces_weight * adaptive forces."""
    alpha = 1.2
    loss_fn = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=2.0,
        forces_weight=5.0,
        force_norm_alpha=alpha,
        force_norm_decay_type="exponential",
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.5}
    loss = loss_fn(batch, pred).item()

    expected = 2.0 * weighted_mean_squared_error_energy(batch, pred).item()
    expected += 5.0 * mean_force_norm_weighted_squared_error_forces(
        batch, pred, alpha=alpha, decay_type="exponential"
    ).item()
    assert loss == pytest.approx(expected)


def test_adaptive_module_get_terms_matches_forward(batch):
    loss_fn = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=1.0,
        forces_weight=3.0,
        stress_weight=2.0,
        force_norm_alpha=0.7,
        force_norm_decay_type="inverse",
    )
    pred = {
        "energy": batch.energy + 0.2,
        "forces": batch.forces + 0.4,
        "stress": batch.stress + 0.6,
    }
    terms = loss_fn.get_terms(batch, pred)
    assert set(terms.keys()) == {"energy", "forces", "stress"}
    assert sum(terms.values()).item() == pytest.approx(loss_fn(batch, pred).item())


def test_adaptive_module_forces_weight_zero_energy_only(batch):
    baseline = WeightedEnergyForcesLoss(energy_weight=2.0, forces_weight=0.0)
    adaptive = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=2.0, forces_weight=0.0
    )
    pred = {
        "energy": batch.energy + 0.3,
        "forces": batch.forces + 0.5,
        "stress": batch.stress,
    }
    assert adaptive(batch, pred).item() == pytest.approx(baseline(batch, pred).item())


def test_adaptive_module_stress_term_off_by_default(batch):
    loss_fn = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=1.0, forces_weight=1.0
    )
    pred = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress + 5.0,
    }
    assert loss_fn(batch, pred).item() == pytest.approx(0.0)


def test_adaptive_module_stress_term_contributes_when_weighted(batch):
    loss_fn = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=1.0, forces_weight=1.0, stress_weight=10.0
    )
    pred_exact = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress,
    }
    pred_wrong = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress + 1.0,
    }
    assert loss_fn(batch, pred_exact).item() == pytest.approx(0.0)
    assert loss_fn(batch, pred_wrong).item() > 0.0


def test_adaptive_module_baseline_params_are_passed_through(batch):
    """Module with decay_type="baseline" applies beta/sigma modulation."""
    beta = 2.0
    sigma = 1.5
    loss_fn = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=1.0,
        forces_weight=3.0,
        force_norm_alpha=0.0,
        force_norm_decay_type="baseline",
        force_norm_beta=beta,
        force_norm_sigma=sigma,
    )
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    loss = loss_fn(batch, pred).item()

    expected = weighted_mean_squared_error_energy(batch, pred).item()
    expected += 3.0 * mean_force_norm_weighted_squared_error_forces(
        batch, pred, alpha=0.0, decay_type="baseline", beta=beta, sigma=sigma
    ).item()
    assert loss == pytest.approx(expected)


def test_adaptive_module_baseline_beta_zero_equals_plain_loss(batch):
    """beta=0 makes the adaptive module identical to the plain forces loss."""
    baseline = WeightedEnergyForcesLoss(energy_weight=2.0, forces_weight=5.0)
    adaptive = WeightedEnergyForcesAdaptiveLoss(
        energy_weight=2.0,
        forces_weight=5.0,
        force_norm_decay_type="baseline",
        force_norm_beta=0.0,
    )
    pred = {
        "energy": batch.energy + 0.3,
        "forces": batch.forces + 0.5,
        "stress": batch.stress,
    }
    assert adaptive(batch, pred).item() == pytest.approx(baseline(batch, pred).item())


def test_adaptive_huber_module_runs_and_respects_weights(batch):
    loss_fn = WeightedHuberEnergyForcesAdaptiveLoss(
        energy_weight=1.0,
        forces_weight=4.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        huber_delta=0.01,
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)

    terms = loss_fn.get_terms(batch, pred)
    assert set(terms.keys()) == {"energy", "forces"}
    assert sum(terms.values()).item() == pytest.approx(loss)


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def test_loss_choices_accept_adaptive():
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test", "--loss", "adaptive"])
    assert args.loss == "adaptive"


def test_loss_choices_accept_huber_adaptive():
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test", "--loss", "huber_adaptive"])
    assert args.loss == "huber_adaptive"


def test_get_loss_fn_adaptive():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "adaptive",
            "--forces_weight", "50.0",
            "--force_norm_alpha", "0.4",
            "--force_norm_decay_type", "sigmoid",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesAdaptiveLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(50.0)
    assert loss_fn.force_norm_alpha == pytest.approx(0.4)
    assert loss_fn.force_norm_decay_type == "sigmoid"


def test_get_loss_fn_huber_adaptive():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "huber_adaptive",
            "--forces_weight", "25.0",
            "--huber_delta", "0.05",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesAdaptiveLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(25.0)
    assert loss_fn.huber_delta == pytest.approx(0.05)


def test_get_loss_fn_adaptive_baseline():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "adaptive",
            "--forces_weight", "30.0",
            "--force_norm_decay_type", "baseline",
            "--force_norm_beta", "2.5",
            "--force_norm_sigma", "0.8",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesAdaptiveLoss)
    assert loss_fn.force_norm_decay_type == "baseline"
    assert loss_fn.force_norm_beta == pytest.approx(2.5)
    assert loss_fn.force_norm_sigma == pytest.approx(0.8)


def test_get_swa_adaptive_baseline():
    """Stage-Two branch wires the adaptive loss with swa beta/sigma."""
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "adaptive",
            "--force_norm_decay_type", "baseline",
            "--swa_force_norm_beta", "3.0",
            "--swa_force_norm_sigma", "0.5",
            "--start_swa", "5",
            "--max_num_epochs", "10",
        ]
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    swa, swas = get_swa(args, model, optimizer, [False], dipole_only=False)
    assert isinstance(swa.loss_fn, WeightedEnergyForcesAdaptiveLoss)
    assert swa.loss_fn.force_norm_decay_type == "baseline"
    assert swa.loss_fn.force_norm_beta == pytest.approx(3.0)
    assert swa.loss_fn.force_norm_sigma == pytest.approx(0.5)


def test_get_swa_huber_adaptive():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "huber_adaptive",
            "--start_swa", "5",
            "--max_num_epochs", "10",
        ]
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    swa, swas = get_swa(args, model, optimizer, [False], dipole_only=False)
    assert isinstance(swa.loss_fn, WeightedHuberEnergyForcesAdaptiveLoss)
    assert swa.loss_fn.force_norm_decay_type == "exponential"

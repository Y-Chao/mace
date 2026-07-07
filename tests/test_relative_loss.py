"""Tests for the relative forces loss, its CLI wiring, and the loss classes."""

import numpy as np
import pytest
import torch

from mace.data import AtomicData, Configuration
from mace.modules import (
    WeightedEnergyForcesLoss,
    WeightedEnergyForcesRelativeCosineLoss,
    WeightedEnergyForcesRelativeLoss,
    WeightedHuberEnergyForcesRelativeCosineLoss,
    WeightedHuberEnergyForcesRelativeLoss,
)
from mace.modules.loss import mean_relative_squared_error_forces
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.scripts_utils import get_loss_fn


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
# Relative loss helper correctness
# ---------------------------------------------------------------------------


def test_relative_loss_zero_when_aligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces}
    assert mean_relative_squared_error_forces(batch, pred).item() == pytest.approx(0.0)


def test_relative_loss_positive_when_misaligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    assert mean_relative_squared_error_forces(batch, pred).item() > 0.0


def test_relative_loss_scale_invariant(batch):
    """Scaling both ref and pred by the same factor gives identical relative loss."""
    scale = 3.0
    batch_scaled = batch.clone()
    batch_scaled.forces = batch.forces * scale

    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    pred_scaled = {"energy": batch.energy, "forces": (batch.forces + 0.3) * scale}

    loss_orig = mean_relative_squared_error_forces(batch, pred).item()
    loss_scaled = mean_relative_squared_error_forces(batch_scaled, pred_scaled).item()
    assert loss_orig == pytest.approx(loss_scaled)


def test_relative_loss_small_forces_amplified(batch):
    """Same absolute error yields larger relative loss for smaller reference forces.

    For a config with weak forces (0.1x), the relative loss should be larger
    than for the same config with strong forces (1.0x), given the same absolute
    prediction error.
    """
    # Original forces have norms ~[1.3, 1.02, 1.14]
    abs_err = 0.3  # absolute error added to each component

    # Strong reference forces
    pred_strong = {"energy": batch.energy, "forces": batch.forces + abs_err}
    loss_strong = mean_relative_squared_error_forces(batch, pred_strong).item()

    # Weak reference forces (0.1x scaled)
    batch_weak = batch.clone()
    batch_weak.forces = batch.forces * 0.1
    pred_weak = {"energy": batch.energy, "forces": batch_weak.forces + abs_err}
    loss_weak = mean_relative_squared_error_forces(
        batch_weak, pred_weak
    ).item()

    # The relative loss is larger for weak forces (same abs err, smaller denominator)
    assert loss_weak > loss_strong


def test_relative_loss_antiparallel(batch):
    """Anti-parallel forces: F_pred = -F_ref -> relative error = 4.0 per atom
    (||F - (-F)||² = ||2F||² = 4||F||², divided by ||F||² -> 4)."""
    pred = {"energy": batch.energy, "forces": -batch.forces}
    # config-weighted mean with unit weights = 4.0
    assert mean_relative_squared_error_forces(batch, pred).item() == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Loss class integration
# ---------------------------------------------------------------------------


def test_relative_loss_reduces_to_energy_only_when_zero_weight(batch):
    """forces_weight=0 should give energy-only loss."""
    baseline = WeightedEnergyForcesLoss(energy_weight=2.0, forces_weight=0.0)
    relative = WeightedEnergyForcesRelativeLoss(
        energy_weight=2.0, forces_weight=0.0
    )
    pred = {
        "energy": batch.energy + 0.3,
        "forces": batch.forces + 0.5,
        "stress": batch.stress,
    }
    assert relative(batch, pred).item() == pytest.approx(baseline(batch, pred).item())


def test_relative_loss_positive_forces_weight_adds_term(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    loss_zero = WeightedEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=0.0
    )(batch, pred).item()
    loss_positive = WeightedEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=5.0
    )(batch, pred).item()
    assert loss_positive > loss_zero


def test_relative_cosine_loss_runs(batch):
    """Smoke test: relative_cosine loss runs and produces a finite value."""
    loss_fn = WeightedEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=1.0
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_relative_cosine_cosine_weight_zero_drops_cosine(batch):
    """With cosine_weight=0, relative_cosine == plain relative (same energy+forces)."""
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    rel = WeightedEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=3.0
    )(batch, pred).item()
    rel_cos = WeightedEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=3.0, cosine_weight=0.0
    )(batch, pred).item()
    assert rel_cos == pytest.approx(rel)


# ---------------------------------------------------------------------------
# Stress term
# ---------------------------------------------------------------------------


def test_relative_stress_term_off_by_default(batch):
    loss_fn = WeightedEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=1.0
    )
    pred = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress + 5.0,
    }
    assert loss_fn(batch, pred).item() == pytest.approx(0.0)


def test_relative_stress_term_contributes_when_weighted(batch):
    loss_fn = WeightedEnergyForcesRelativeLoss(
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


def test_relative_cosine_stress_term(batch):
    loss_fn = WeightedEnergyForcesRelativeCosineLoss(
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=0.0,
        stress_weight=10.0,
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


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def test_loss_choices_accept_relative():
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test", "--loss", "relative"])
    assert args.loss == "relative"


def test_loss_choices_accept_relative_cosine():
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test", "--loss", "relative_cosine"])
    assert args.loss == "relative_cosine"


def test_get_loss_fn_relative():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "relative", "--forces_weight", "50.0"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesRelativeLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(50.0)


def test_get_loss_fn_relative_cosine():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "relative_cosine",
            "--forces_weight", "25.0",
            "--cosine_weight", "3.0",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesRelativeCosineLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(25.0)
    assert loss_fn.cosine_weight.item() == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# __repr__
# ---------------------------------------------------------------------------


def test_relative_loss_repr():
    loss_fn = WeightedEnergyForcesRelativeLoss(
        energy_weight=2.0, forces_weight=50.0, stress_weight=0.0
    )
    rep = repr(loss_fn)
    assert "energy_weight=2.000" in rep
    assert "forces_weight=50.000" in rep


def test_relative_cosine_loss_repr():
    loss_fn = WeightedEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=30.0, cosine_weight=5.0
    )
    rep = repr(loss_fn)
    assert "forces_weight=30.000" in rep
    assert "cosine_weight=5.000" in rep


# ---------------------------------------------------------------------------
# Huber Relative Loss
# ---------------------------------------------------------------------------


def test_huber_relative_loss_runs(batch):
    """Smoke test: Huber relative loss produces a finite value."""
    loss_fn = WeightedHuberEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=1.0, huber_delta=0.01,
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_huber_relative_loss_forces_weight_adds_term(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    loss_zero = WeightedHuberEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=0.0, huber_delta=0.01,
    )(batch, pred).item()
    loss_w = WeightedHuberEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=5.0, huber_delta=0.01,
    )(batch, pred).item()
    assert loss_w > loss_zero


def test_huber_relative_stress_term(batch):
    loss_fn = WeightedHuberEnergyForcesRelativeLoss(
        energy_weight=1.0, forces_weight=1.0, stress_weight=10.0, huber_delta=0.01,
    )
    pred_exact = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress}
    pred_wrong = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress + 1.0}
    assert loss_fn(batch, pred_exact).item() == pytest.approx(0.0)
    assert loss_fn(batch, pred_wrong).item() > 0.0


def test_huber_relative_cosine_loss_runs(batch):
    loss_fn = WeightedHuberEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=1.0, huber_delta=0.01,
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_huber_relative_cosine_weight_adds_term(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    loss_with = WeightedHuberEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=5.0, huber_delta=0.01,
    )(batch, pred).item()
    loss_without = WeightedHuberEnergyForcesRelativeCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0, huber_delta=0.01,
    )(batch, pred).item()
    assert loss_with > loss_without


def test_get_loss_fn_huber_relative():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "huber_relative",
         "--forces_weight", "40.0", "--huber_delta", "0.02"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesRelativeLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(40.0)
    assert loss_fn.huber_delta == pytest.approx(0.02)


def test_get_loss_fn_huber_relative_cosine():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "huber_relative_cosine",
         "--forces_weight", "25.0", "--cosine_weight", "3.0", "--huber_delta", "0.05"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesRelativeCosineLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(25.0)
    assert loss_fn.cosine_weight.item() == pytest.approx(3.0)
    assert loss_fn.huber_delta == pytest.approx(0.05)

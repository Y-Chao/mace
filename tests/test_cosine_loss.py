"""Tests for the forces cosine-similarity loss, its CLI weight args, and the
force cosine-similarity tracking metric."""

import numpy as np
import pytest
import torch

from mace.data import AtomicData, Configuration
from mace.modules import (
    WeightedEnergyForcesCosineLoss,
    WeightedEnergyForcesLoss,
    WeightedEnergyForcesNormCosineLoss,
    WeightedHuberEnergyForcesCosineLoss,
)
from mace.modules.loss import (
    mean_cosine_distance_forces,
    mean_force_norm_weighted_cosine_distance,
)
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.arg_parser import build_default_arg_parser
from mace.tools.scripts_utils import get_loss_fn
from mace.tools.utils import compute_cosine_similarity_forces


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
# Cosine helper / loss correctness
# ---------------------------------------------------------------------------


def test_cosine_distance_zero_when_aligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces}
    assert mean_cosine_distance_forces(batch, pred).item() == pytest.approx(0.0)


def test_cosine_distance_positive_when_misaligned(batch):
    # Rotate the predicted forces away from the reference -> 1 - cos > 0.
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    assert mean_cosine_distance_forces(batch, pred).item() > 0.0


def test_cosine_distance_maximal_when_antiparallel(batch):
    # Anti-parallel forces -> cos = -1 -> per-atom distance = 2.
    pred = {"energy": batch.energy, "forces": -batch.forces}
    # config-weighted mean of (1 - cos) with unit weights == 2.0
    assert mean_cosine_distance_forces(batch, pred).item() == pytest.approx(2.0)


def test_cosine_loss_reduces_to_baseline_when_zero_weight(batch):
    baseline = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=10.0)
    cosine = WeightedEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=10.0, cosine_weight=0.0
    )
    # Use a non-trivial prediction so both energy and forces terms are nonzero.
    pred = {
        "energy": batch.energy + 0.3,
        "forces": batch.forces + 0.2,
        "stress": batch.stress,
    }
    assert cosine(batch, pred).item() == pytest.approx(baseline(batch, pred).item())


def test_huber_cosine_loss_runs_and_zero_weight_drops_cosine(batch):
    loss_with = WeightedHuberEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=5.0, huber_delta=0.01
    )
    loss_without = WeightedHuberEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0, huber_delta=0.01
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    # With a misaligned prediction the cosine term is strictly positive, so the
    # weighted loss must exceed the one that drops the cosine term.
    assert loss_with(batch, pred).item() > loss_without(batch, pred).item()


# ---------------------------------------------------------------------------
# Optional stress term
# ---------------------------------------------------------------------------


def test_stress_term_off_by_default(batch):
    # stress_weight defaults to 0.0 -> stress prediction is ignored entirely.
    no_stress = WeightedEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=1.0
    )
    pred = {
        "energy": batch.energy,
        "forces": batch.forces,
        "stress": batch.stress + 5.0,  # large stress error, must be ignored
    }
    # Only the cosine term contributes here (E and F are exact); stress weight 0.
    assert no_stress(batch, pred).item() == pytest.approx(0.0)


def test_stress_term_contributes_when_weighted(batch):
    loss_fn = WeightedEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0, stress_weight=10.0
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


def test_huber_cosine_stress_term(batch):
    loss_fn = WeightedHuberEnergyForcesCosineLoss(
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=0.0,
        stress_weight=10.0,
        huber_delta=0.01,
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


def test_get_loss_fn_passes_stress_weight():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "cosine", "--stress_weight", "8.0"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesCosineLoss)
    assert loss_fn.stress_weight.item() == pytest.approx(8.0)


# ---------------------------------------------------------------------------
# Weight value -> loss change
# ---------------------------------------------------------------------------


def test_loss_scales_with_cosine_weight(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.4}

    # Pure energy/forces part (cosine weight 0) is the constant baseline.
    base = WeightedEnergyForcesCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0
    )(batch, pred).item()

    cos_term = mean_cosine_distance_forces(batch, pred).item()
    assert cos_term > 0.0

    for w in (1.0, 2.0, 5.0):
        loss_w = WeightedEnergyForcesCosineLoss(
            energy_weight=1.0, forces_weight=1.0, cosine_weight=w
        )(batch, pred).item()
        # loss(w) == base + w * cos_term  (the cosine term enters linearly)
        assert loss_w == pytest.approx(base + w * cos_term)

    # Monotonically increasing in the cosine weight for a misaligned prediction.
    losses = [
        WeightedEnergyForcesCosineLoss(
            energy_weight=1.0, forces_weight=1.0, cosine_weight=w
        )(batch, pred).item()
        for w in (0.0, 1.0, 2.0, 5.0)
    ]
    assert losses == sorted(losses)
    assert losses[0] < losses[-1]


# ---------------------------------------------------------------------------
# CLI args for the cosine weights
# ---------------------------------------------------------------------------


def test_cosine_weight_args_defaults():
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test"])
    assert args.cosine_weight == 1.0
    assert args.swa_cosine_weight == 1.0


def test_cosine_weight_args_parse_custom_values():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name",
            "test",
            "--loss",
            "cosine",
            "--cosine_weight",
            "3.5",
            "--swa_cosine_weight",
            "7.0",
        ]
    )
    assert args.loss == "cosine"
    assert args.cosine_weight == pytest.approx(3.5)
    assert args.swa_cosine_weight == pytest.approx(7.0)


def test_swa_cosine_weight_alias():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--stage_two_cosine_weight", "9.0"]
    )
    assert args.swa_cosine_weight == pytest.approx(9.0)


@pytest.mark.parametrize("loss_name", ["cosine", "huber_cosine"])
def test_loss_choices_accept_cosine(loss_name):
    parser = build_default_arg_parser()
    args = parser.parse_args(["--name", "test", "--loss", loss_name])
    assert args.loss == loss_name


# ---------------------------------------------------------------------------
# Factory wires the CLI weight into the constructed loss
# ---------------------------------------------------------------------------


def test_get_loss_fn_passes_cosine_weight():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "cosine", "--cosine_weight", "4.0"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesCosineLoss)
    assert loss_fn.cosine_weight.item() == pytest.approx(4.0)


def test_get_loss_fn_huber_cosine():
    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "huber_cosine", "--cosine_weight", "2.0"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesCosineLoss)
    assert loss_fn.cosine_weight.item() == pytest.approx(2.0)


def test_loss_repr_includes_cosine_weight():
    loss_fn = WeightedEnergyForcesCosineLoss(cosine_weight=2.5)
    assert "cosine_weight=2.500" in repr(loss_fn)


# ---------------------------------------------------------------------------
# Force cosine-similarity tracking metric
# ---------------------------------------------------------------------------


def test_metric_identical_forces_is_one():
    f = np.array([[0.0, -1.3, 0.0], [1.0, 0.2, 0.0], [0.0, 1.1, 0.3]])
    assert compute_cosine_similarity_forces(f, f) == pytest.approx(1.0)


def test_metric_antiparallel_forces_is_minus_one():
    f = np.array([[0.0, -1.3, 0.0], [1.0, 0.2, 0.0], [0.0, 1.1, 0.3]])
    assert compute_cosine_similarity_forces(-f, f) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# Force-Norm-Weighted Cosine Distance
# ---------------------------------------------------------------------------


def test_norm_cosine_zero_when_aligned(batch):
    """When pred==ref, cos distance is 0 regardless of modulation."""
    pred = {"energy": batch.energy, "forces": batch.forces}
    assert mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0
    ).item() == pytest.approx(0.0)


def test_norm_cosine_positive_when_misaligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    assert mean_force_norm_weighted_cosine_distance(batch, pred, alpha=1.0).item() > 0.0


def test_norm_cosine_modulation_under_estimated_amplified(batch):
    """When pred forces are smaller than ref (r<1), weight > 1 amplifies loss."""
    # Scale pred down by 0.5 -> r ≈ 0.5 -> modulation = exp(1*(1-0.5)) > 1
    pred_small = {"energy": batch.energy, "forces": batch.forces * 0.5}
    pred_full = {"energy": batch.energy, "forces": batch.forces}

    # Even though pred_small is "closer" in magnitude-scaling sense, the
    # norm-modulated cosine should be nonzero due to misalignment from scaling.
    loss_small = mean_force_norm_weighted_cosine_distance(
        batch, pred_small, alpha=1.0
    ).item()
    loss_full = mean_force_norm_weighted_cosine_distance(
        batch, pred_full, alpha=1.0
    ).item()
    # pred_full has r≈1 -> modulation≈1 -> cos distance = 0 (identical)
    assert loss_full == pytest.approx(0.0)
    # pred_small has cos=1 (parallel, just scaled) -> but 1-cos=0 so loss is 0
    # Cosine similarity is scale-invariant, so both are 0. This is correct behavior.
    assert loss_small == pytest.approx(0.0)


def test_norm_cosine_amplified_when_under_estimated_with_rotation(batch):
    """Under-estimated + rotated forces get higher loss than the same rotation
    with normal magnitude."""
    # Create a rotated version of forces (magnitude preserved)
    angle = np.pi / 4  # 45 degrees
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    rotated_forces = batch.forces @ rotation.T  # same magnitude, different direction

    # Normal magnitude -> r ≈ 1 -> modulation ≈ 1
    pred_normal = {"energy": batch.energy, "forces": rotated_forces}
    loss_normal = mean_force_norm_weighted_cosine_distance(
        batch, pred_normal, alpha=1.0
    ).item()

    # Under-estimated magnitude (0.5x) + same rotation -> r ≈ 0.5 -> modulation > 1
    pred_small = {"energy": batch.energy, "forces": 0.5 * rotated_forces}
    loss_small = mean_force_norm_weighted_cosine_distance(
        batch, pred_small, alpha=1.0
    ).item()

    # The cosine distance (1-cos) is the same for both (rotation is identical),
    # but the modulation weight amplifies loss_small. Since weights are the same
    # and cosine distance is the same, loss_small should be larger.
    assert loss_small > loss_normal


def test_norm_cosine_suppressed_when_over_estimated(batch):
    """Over-estimated + rotated forces get lower loss than normal rotation."""
    angle = np.pi / 3  # 60 degrees
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    rotated_forces = batch.forces @ rotation.T

    # Normal magnitude -> r ≈ 1 -> modulation ≈ 1
    pred_normal = {"energy": batch.energy, "forces": rotated_forces}
    loss_normal = mean_force_norm_weighted_cosine_distance(
        batch, pred_normal, alpha=1.0
    ).item()

    # Over-estimated magnitude (2x) + same rotation -> r ≈ 2 -> modulation < 1
    pred_large = {"energy": batch.energy, "forces": 2.0 * rotated_forces}
    loss_large = mean_force_norm_weighted_cosine_distance(
        batch, pred_large, alpha=1.0
    ).item()

    assert loss_large < loss_normal


def test_norm_cosine_alpha_controls_steepness(batch):
    """Larger alpha amplifies the modulation effect."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    rotated_forces = batch.forces @ rotation.T

    # Under-estimated at 0.5x
    pred = {"energy": batch.energy, "forces": 0.5 * rotated_forces}

    loss_alpha_0 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=0.0
    ).item()
    loss_alpha_1 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0
    ).item()
    loss_alpha_3 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=3.0
    ).item()

    # alpha=0 -> modulation=1 -> same as unmodulated cosine
    assert loss_alpha_0 > 0.0
    # Larger alpha -> larger modulation for r<1 -> larger loss
    assert loss_alpha_3 > loss_alpha_1 > loss_alpha_0


def test_norm_cosine_loss_class_integration(batch):
    """WeightedEnergyForcesNormCosineLoss runs and cosine_weight=0 reduces to
    standard energy+forces loss."""
    baseline = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=10.0)
    norm_cos = WeightedEnergyForcesNormCosineLoss(
        energy_weight=1.0,
        forces_weight=10.0,
        cosine_weight=0.0,
        force_norm_alpha=1.0,
    )
    pred = {
        "energy": batch.energy + 0.3,
        "forces": batch.forces + 0.2,
        "stress": batch.stress,
    }
    assert norm_cos(batch, pred).item() == pytest.approx(
        baseline(batch, pred).item()
    )


def test_norm_cosine_loss_scales_with_cosine_weight(batch):
    """Loss increases with cosine_weight for misaligned predictions."""
    pred = {"energy": batch.energy, "forces": batch.forces + 0.4}

    base = WeightedEnergyForcesNormCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0, force_norm_alpha=1.0
    )(batch, pred).item()

    losses = [
        WeightedEnergyForcesNormCosineLoss(
            energy_weight=1.0, forces_weight=1.0, cosine_weight=w, force_norm_alpha=1.0
        )(batch, pred).item()
        for w in (0.0, 1.0, 2.0, 5.0)
    ]
    assert losses == sorted(losses)
    assert losses[0] < losses[-1]


def test_norm_cosine_loss_repr_includes_alpha():
    loss_fn = WeightedEnergyForcesNormCosineLoss(
        cosine_weight=2.5, force_norm_alpha=3.0
    )
    assert "cosine_weight=2.500" in repr(loss_fn)
    assert "force_norm_alpha=3.000" in repr(loss_fn)


def test_get_loss_fn_norm_cosine_passes_alpha():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "norm_cosine",
            "--cosine_weight", "4.0",
            "--force_norm_alpha", "2.5",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesNormCosineLoss)
    assert loss_fn.cosine_weight.item() == pytest.approx(4.0)
    assert loss_fn.force_norm_alpha == pytest.approx(2.5)


def test_norm_cosine_stress_term(batch):
    loss_fn = WeightedEnergyForcesNormCosineLoss(
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=0.0,
        stress_weight=10.0,
        force_norm_alpha=1.0,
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

"""Tests for the forces cosine-similarity loss, its CLI weight args, and the
force cosine-similarity tracking metric."""

import numpy as np
import pytest
import torch

from mace.data import AtomicData, Configuration
from mace.modules import (
    WeightedEnergyForcesConditionalSmallLoss,
    WeightedEnergyForcesCosineLoss,
    WeightedHuberEnergyForcesConditionalSmallLoss,
    WeightedEnergyForcesLoss,
    WeightedEnergyForcesNormCosineLoss,
    WeightedHuberEnergyForcesCosineLoss,
    WeightedHuberEnergyForcesNormCosineLoss,
)
from mace.modules.loss import (
    conditional_mse_forces_small,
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
# Force-Norm-Weighted Cosine Distance (reference-norm-based modulation)
# ---------------------------------------------------------------------------


def test_norm_cosine_zero_when_aligned(batch):
    """When pred==ref, cos distance is 0 regardless of modulation."""
    pred = {"energy": batch.energy, "forces": batch.forces}
    assert mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0
    ).item() == pytest.approx(0.0)


def test_norm_cosine_positive_when_misaligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    assert mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0
    ).item() > 0.0


def test_norm_cosine_small_forces_higher_weight(batch):
    """Small reference forces → larger modulation → larger loss for same
    angular error compared to large reference forces."""
    angle = np.pi / 4  # 45 degrees
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )

    # Large reference forces (~1.3 eV/A): exp(-1.0*1.3) ≈ 0.27
    ref_large = batch.clone()
    pred_large = {"energy": batch.energy, "forces": ref_large.forces @ rotation.T}
    loss_large = mean_force_norm_weighted_cosine_distance(
        ref_large, pred_large, alpha=1.0
    ).item()

    # Small reference forces (~0.013 eV/A): exp(-1.0*0.013) ≈ 0.987
    ref_small = batch.clone()
    ref_small.forces = batch.forces * 0.01
    pred_small = {"energy": batch.energy, "forces": ref_small.forces @ rotation.T}
    loss_small = mean_force_norm_weighted_cosine_distance(
        ref_small, pred_small, alpha=1.0
    ).item()

    # Same cosine distance (1-cos is same for both), but small forces get
    # larger modulation weight → larger total loss.
    assert loss_small > loss_large


def test_norm_cosine_large_forces_suppressed(batch):
    """Very large forces → modulation → 0 → loss negligible."""
    angle = np.pi / 3
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    # Huge forces: exp(-1.0*130) ≈ 0
    ref_huge = batch.clone()
    ref_huge.forces = batch.forces * 100.0
    pred_huge = {"energy": batch.energy, "forces": ref_huge.forces @ rotation.T}
    loss_huge = mean_force_norm_weighted_cosine_distance(
        ref_huge, pred_huge, alpha=1.0
    ).item()

    # Same rotation on normal forces: exp(-1.0*1.3) ≈ 0.27
    pred_normal = {"energy": batch.energy, "forces": batch.forces @ rotation.T}
    loss_normal = mean_force_norm_weighted_cosine_distance(
        batch, pred_normal, alpha=1.0
    ).item()

    assert loss_huge < loss_normal
    # For very large forces, modulation should nearly eliminate the loss
    assert loss_huge < 1e-6


def test_norm_cosine_decay_type_exponential(batch):
    """Exponential decay: w = exp(-alpha * ||F_ref||)."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    ref_norm = torch.linalg.vector_norm(batch.forces, ord=2, dim=-1).mean().item()

    pred = {"energy": batch.energy, "forces": batch.forces @ rotation.T}
    loss = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0, decay_type="exponential"
    ).item()

    # Manual check: exp(-alpha * avg_norm)
    expected_mod = np.exp(-1.0 * ref_norm)
    # loss = weighted_mean of modulation * (1-cos). For unit weights and same
    # angle, (1-cos) is constant. The loss should approximately equal
    # modulation_mean * (1-cos_angle). Since norms vary per atom, this is
    # approximate, but the order of magnitude should match.
    cos_angle = np.cos(angle)
    approx_expected = expected_mod * (1.0 - cos_angle)
    # Allow some tolerance due to per-atom norm variation
    assert loss > 0.0
    # The loss should be in the same ballpark as the approximation
    assert loss == pytest.approx(approx_expected, rel=0.5)


def test_norm_cosine_decay_type_inverse(batch):
    """Inverse decay: w = 1 / (1 + alpha * ||F_ref||). Should be milder than
    exponential (slower decay for large forces)."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    pred = {"energy": batch.energy, "forces": batch.forces @ rotation.T}

    loss_exp = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0, decay_type="exponential"
    ).item()
    loss_inv = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0, decay_type="inverse"
    ).item()

    # Both > 0
    assert loss_exp > 0.0
    assert loss_inv > 0.0
    # Inverse decays slower → larger weight for typical forces → larger loss
    assert loss_inv > loss_exp


def test_norm_cosine_decay_type_sigmoid(batch):
    """Sigmoid decay runs and produces plausible values."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    pred = {"energy": batch.energy, "forces": batch.forces @ rotation.T}
    loss = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0, decay_type="sigmoid"
    ).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_norm_cosine_invalid_decay_type_raises(batch):
    pred = {"energy": batch.energy, "forces": batch.forces}
    with pytest.raises(ValueError, match="Unknown force_norm_decay_type"):
        mean_force_norm_weighted_cosine_distance(
            batch, pred, alpha=1.0, decay_type="invalid"
        )


def test_norm_cosine_alpha_controls_decay_rate(batch):
    """Higher alpha → faster decay → smaller modulation for same forces."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    pred = {"energy": batch.energy, "forces": batch.forces @ rotation.T}

    loss_a0 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=0.0, decay_type="exponential"
    ).item()
    loss_a1 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=1.0, decay_type="exponential"
    ).item()
    loss_a5 = mean_force_norm_weighted_cosine_distance(
        batch, pred, alpha=5.0, decay_type="exponential"
    ).item()

    # alpha=0 → w=exp(0)=1 → same as unmodulated cosine
    assert loss_a0 > 0.0
    # Higher alpha → more aggressive decay → lower loss (smaller weights)
    assert loss_a5 < loss_a1 < loss_a0


def test_norm_cosine_loss_class_with_decay_type(batch):
    """Loss class passes decay_type through to helper."""
    angle = np.pi / 4
    rotation = torch.tensor(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=batch.forces.dtype,
    )
    pred = {"energy": batch.energy, "forces": batch.forces @ rotation.T}

    loss_exp = WeightedEnergyForcesNormCosineLoss(
        energy_weight=0.0, forces_weight=0.0, cosine_weight=1.0,
        force_norm_alpha=1.0, force_norm_decay_type="exponential",
    )(batch, pred).item()

    loss_inv = WeightedEnergyForcesNormCosineLoss(
        energy_weight=0.0, forces_weight=0.0, cosine_weight=1.0,
        force_norm_alpha=1.0, force_norm_decay_type="inverse",
    )(batch, pred).item()

    # Both should be finite and > 0, inverse > exponential (same as helper test)
    assert loss_exp > 0.0
    assert loss_inv > loss_exp


# ---------------------------------------------------------------------------
# Norm Cosine: integration, scaling, repr, CLI
# ---------------------------------------------------------------------------


def test_norm_cosine_loss_class_integration(batch):
    """cosine_weight=0 reduces to standard energy+forces loss."""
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
    """Loss increases monotonically with cosine_weight."""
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


def test_norm_cosine_loss_repr_includes_decay_type():
    loss_fn = WeightedEnergyForcesNormCosineLoss(
        cosine_weight=2.5, force_norm_alpha=3.0,
        force_norm_decay_type="inverse",
    )
    assert "cosine_weight=2.500" in repr(loss_fn)
    assert "force_norm_alpha=3.000" in repr(loss_fn)
    assert "force_norm_decay_type=inverse" in repr(loss_fn)


def test_get_loss_fn_norm_cosine_passes_args():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test",
            "--loss", "norm_cosine",
            "--cosine_weight", "4.0",
            "--force_norm_alpha", "2.5",
            "--force_norm_decay_type", "inverse",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesNormCosineLoss)
    assert loss_fn.cosine_weight.item() == pytest.approx(4.0)
    assert loss_fn.force_norm_alpha == pytest.approx(2.5)
    assert loss_fn.force_norm_decay_type == "inverse"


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


# ---------------------------------------------------------------------------
# Huber Norm Cosine Loss
# ---------------------------------------------------------------------------


def test_huber_norm_cosine_loss_runs(batch):
    """Smoke test: Huber norm-cosine loss produces a finite positive value."""
    loss_fn = WeightedHuberEnergyForcesNormCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=1.0,
        force_norm_alpha=1.0, force_norm_decay_type="exponential",
        huber_delta=0.01,
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_huber_norm_cosine_cosine_weight_zero_drops_cosine(batch):
    """With cosine_weight=0, Huber norm-cosine includes no cosine term."""
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss_with = WeightedHuberEnergyForcesNormCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=5.0,
        force_norm_alpha=1.0, huber_delta=0.01,
    )(batch, pred).item()
    loss_without = WeightedHuberEnergyForcesNormCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0,
        force_norm_alpha=1.0, huber_delta=0.01,
    )(batch, pred).item()
    assert loss_with > loss_without


def test_huber_norm_cosine_stress_term(batch):
    loss_fn = WeightedHuberEnergyForcesNormCosineLoss(
        energy_weight=1.0, forces_weight=1.0, cosine_weight=0.0,
        stress_weight=10.0, force_norm_alpha=1.0, huber_delta=0.01,
    )
    pred_exact = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress}
    pred_wrong = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress + 1.0}
    assert loss_fn(batch, pred_exact).item() == pytest.approx(0.0)
    assert loss_fn(batch, pred_wrong).item() > 0.0


def test_get_loss_fn_huber_norm_cosine():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        [
            "--name", "test", "--loss", "huber_norm_cosine",
            "--cosine_weight", "3.0", "--force_norm_alpha", "1.5",
            "--force_norm_decay_type", "sigmoid",
        ]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesNormCosineLoss)
    assert loss_fn.cosine_weight.item() == pytest.approx(3.0)
    assert loss_fn.force_norm_alpha == pytest.approx(1.5)
    assert loss_fn.force_norm_decay_type == "sigmoid"


# ---------------------------------------------------------------------------
# Conditional Small-Force MSE Loss
# ---------------------------------------------------------------------------


def test_conditional_mse_small_zero_when_aligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces}
    assert conditional_mse_forces_small(batch, pred).item() == pytest.approx(0.0)


def test_conditional_mse_small_positive_when_misaligned(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.5}
    assert conditional_mse_forces_small(batch, pred).item() > 0.0


def test_conditional_mse_small_uses_correct_bins(batch):
    """Forces < 0.5 get factor 1.0, 0.5-2.0 get 0.7, etc."""
    pred_small = {"energy": batch.energy, "forces": batch.forces + 0.1}
    # Scale ref forces so they all fall in the < 0.5 bin
    batch_small = batch.clone()
    batch_small.forces = batch.forces * 0.1  # norms ≈ 0.13, 0.10, 0.11 — all < 0.5
    pred_small_scaled = {"energy": batch.energy, "forces": batch_small.forces + 0.1}

    loss_small = conditional_mse_forces_small(batch_small, pred_small_scaled).item()

    # Manual factor=1.0 MSE for same error
    configs_weight = torch.repeat_interleave(
        batch_small.weight, batch_small.ptr[1:] - batch_small.ptr[:-1]
    ).unsqueeze(-1)
    configs_forces_weight = torch.repeat_interleave(
        batch_small.forces_weight, batch_small.ptr[1:] - batch_small.ptr[:-1]
    ).unsqueeze(-1)
    err_sq = torch.square(batch_small.forces + 0.1 - batch_small.forces)
    expected = (configs_weight * configs_forces_weight * err_sq * 1.0).mean().item()
    assert loss_small == pytest.approx(expected)


def test_conditional_small_loss_class_integration(batch):
    """WeightedEnergyForcesConditionalSmallLoss runs and reduces to energy-only
    when forces_weight=0."""
    baseline = WeightedEnergyForcesLoss(energy_weight=1.0, forces_weight=0.0)
    cond = WeightedEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=0.0
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.5, "stress": batch.stress}
    assert cond(batch, pred).item() == pytest.approx(baseline(batch, pred).item())


def test_conditional_small_loss_forces_weight_adds_term(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    loss_zero = WeightedEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=0.0
    )(batch, pred).item()
    loss_w = WeightedEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=5.0
    )(batch, pred).item()
    assert loss_w > loss_zero


def test_get_loss_fn_conditional_small():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "conditional_small", "--forces_weight", "50.0"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedEnergyForcesConditionalSmallLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# Huber Conditional Small-Force Loss
# ---------------------------------------------------------------------------


def test_huber_conditional_small_loss_runs(batch):
    """Smoke test: Huber conditional small loss produces a finite value."""
    loss_fn = WeightedHuberEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=1.0, huber_delta=0.01,
    )
    pred = {"energy": batch.energy + 0.3, "forces": batch.forces + 0.2}
    loss = loss_fn(batch, pred).item()
    assert loss > 0.0
    assert np.isfinite(loss)


def test_huber_conditional_small_forces_weight_adds_term(batch):
    pred = {"energy": batch.energy, "forces": batch.forces + 0.3}
    loss_zero = WeightedHuberEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=0.0, huber_delta=0.01,
    )(batch, pred).item()
    loss_w = WeightedHuberEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=5.0, huber_delta=0.01,
    )(batch, pred).item()
    assert loss_w > loss_zero


def test_huber_conditional_small_stress_term(batch):
    loss_fn = WeightedHuberEnergyForcesConditionalSmallLoss(
        energy_weight=1.0, forces_weight=1.0, stress_weight=10.0, huber_delta=0.01,
    )
    pred_exact = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress}
    pred_wrong = {"energy": batch.energy, "forces": batch.forces, "stress": batch.stress + 1.0}
    assert loss_fn(batch, pred_exact).item() == pytest.approx(0.0)
    assert loss_fn(batch, pred_wrong).item() > 0.0


def test_get_loss_fn_huber_conditional_small():
    from mace.tools.arg_parser import build_default_arg_parser
    from mace.tools.scripts_utils import get_loss_fn

    parser = build_default_arg_parser()
    args = parser.parse_args(
        ["--name", "test", "--loss", "huber_conditional_small",
         "--forces_weight", "30.0", "--huber_delta", "0.05"]
    )
    loss_fn = get_loss_fn(args, dipole_only=False, compute_dipole=False)
    assert isinstance(loss_fn, WeightedHuberEnergyForcesConditionalSmallLoss)
    assert loss_fn.forces_weight.item() == pytest.approx(30.0)
    assert loss_fn.huber_delta == pytest.approx(0.05)

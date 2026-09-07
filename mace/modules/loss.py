###########################################################################################
# Implementation of different loss functions
# Authors: Ilyes Batatia, Gregor Simm
# This program is distributed under the MIT License (see MIT.md)
###########################################################################################

from typing import Optional

import torch
import torch.distributed as dist

from mace.tools import TensorDict
from mace.tools.torch_geometric import Batch


# ------------------------------------------------------------------------------
# Helper function for loss reduction that handles DDP correction
# ------------------------------------------------------------------------------
def is_ddp_enabled():
    return dist.is_initialized() and dist.get_world_size() > 1


def reduce_loss(raw_loss: torch.Tensor, ddp: Optional[bool] = None) -> torch.Tensor:
    """
    Reduces an element-wise loss tensor.

    If ddp is True and distributed is initialized, the function computes:

        loss = (local_sum * world_size) / global_num_elements

    Otherwise, it returns the regular mean.
    """
    ddp = is_ddp_enabled() if ddp is None else ddp
    if ddp and dist.is_initialized():
        world_size = dist.get_world_size()
        n_local = raw_loss.numel()
        loss_sum = raw_loss.sum()
        total_samples = torch.tensor(
            n_local, device=raw_loss.device, dtype=raw_loss.dtype
        )
        dist.all_reduce(total_samples, op=dist.ReduceOp.SUM)
        return loss_sum * world_size / total_samples
    return raw_loss.mean()


# ------------------------------------------------------------------------------
# Energy Loss Functions
# ------------------------------------------------------------------------------


def mean_squared_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    raw_loss = torch.square(ref["energy"] - pred["energy"])
    return reduce_loss(raw_loss, ddp)


def weighted_mean_squared_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    # Calculate per-graph number of atoms.
    num_atoms = ref.ptr[1:] - ref.ptr[:-1]  # shape: [n_graphs]
    raw_loss = (
        ref.weight
        * ref.energy_weight
        * torch.square((ref["energy"] - pred["energy"]) / num_atoms)
    )
    return reduce_loss(raw_loss, ddp)


def weighted_mean_absolute_error_energy(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = ref.ptr[1:] - ref.ptr[:-1]
    raw_loss = (
        ref.weight
        * ref.energy_weight
        * torch.abs((ref["energy"] - pred["energy"]) / num_atoms)
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Stress and Virials Loss Functions
# ------------------------------------------------------------------------------


def weighted_mean_squared_stress(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    configs_weight = ref.weight.view(-1, 1, 1)
    configs_stress_weight = ref.stress_weight.view(-1, 1, 1)
    raw_loss = (
        configs_weight
        * configs_stress_weight
        * torch.square(ref["stress"] - pred["stress"])
    )
    return reduce_loss(raw_loss, ddp)


def weighted_mean_squared_virials(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    configs_weight = ref.weight.view(-1, 1, 1)
    configs_virials_weight = ref.virials_weight.view(-1, 1, 1)
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1, 1)
    raw_loss = (
        configs_weight
        * configs_virials_weight
        * torch.square((ref["virials"] - pred["virials"]) / num_atoms)
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Forces Loss Functions
# ------------------------------------------------------------------------------


def mean_squared_error_forces(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    # Repeat per-graph weights to per-atom level.
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    raw_loss = (
        configs_weight
        * configs_forces_weight
        * torch.square(ref["forces"] - pred["forces"])
    )
    return reduce_loss(raw_loss, ddp)


def mean_normed_error_forces(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    raw_loss = torch.linalg.vector_norm(ref["forces"] - pred["forces"], ord=2, dim=-1)
    return reduce_loss(raw_loss, ddp)


def mean_cosine_distance_forces(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    # Per-atom cosine-distance (1 - cos) between reference and predicted forces.
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    cos_sim = torch.nn.functional.cosine_similarity(
        pred["forces"], ref["forces"], dim=-1
    )  # [n_atoms]; built-in eps guards zero-magnitude forces
    raw_loss = configs_weight * configs_forces_weight * (1.0 - cos_sim)
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Parallel / Perpendicular Force Decomposition Loss
# ------------------------------------------------------------------------------


def mean_parallel_perpendicular_error_forces(
    ref: Batch,
    pred: TensorDict,
    perp_weight: float = 1.0,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    r"""Per-atom force loss decomposed into parallel and perpendicular components.

    For each atom *i*, the predicted force is decomposed relative to the
    reference force direction :math:`\hat{F}_{{\rm ref},i}`:

    .. math::

        e_{\parallel,i} &= (F_{{\rm pred},i} - F_{{\rm ref},i}) \cdot
                           \hat{F}_{{\rm ref},i}  \quad [{\rm eV/\r{A}}]  \\
        F_{{\rm pred},i}^{\perp} &=
            F_{{\rm pred},i} -
            (F_{{\rm pred},i} \cdot \hat{F}_{{\rm ref},i})
            \hat{F}_{{\rm ref},i}                    \\
        \mathcal{L}_i &= e_{\parallel,i}^2
            + \lambda \cdot
            \frac{\|F_{{\rm pred},i}^{\perp}\|^2}
                 {\|F_{{\rm ref},i}\|^2 + \varepsilon}

    The perpendicular term is normalised by :math:`\|F_{\rm ref}\|^2` so that
    directional errors of small and large forces are penalised equally.
    When :math:`\|F_{\rm pred}\| \approx \|F_{\rm ref}\|`,
    :math:`\|F_{\rm pred}^{\perp}\|^2 / \|F_{\rm ref}\|^2 \approx \sin^2\theta`,
    giving a clean geometric interpretation.

    Parameters
    ----------
    perp_weight : float
        :math:`\lambda` — relative weight of the perpendicular (directional)
        term.  Higher values put more emphasis on force direction.
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]

    F_ref = ref["forces"]  # [n_atoms, 3]
    F_pred = pred["forces"]  # [n_atoms, 3]

    ref_norm = torch.linalg.vector_norm(F_ref, ord=2, dim=-1)  # [n_atoms]
    ref_norm_sq = ref_norm ** 2 + 1e-8  # [n_atoms], ε for numerical stability
    ref_hat = F_ref / (ref_norm.unsqueeze(-1) + 1e-8)  # [n_atoms, 3]

    # Parallel error: signed scalar along reference direction
    delta_F = F_pred - F_ref  # [n_atoms, 3]
    e_parallel = torch.sum(delta_F * ref_hat, dim=-1)  # [n_atoms]

    # Perpendicular component of predicted force
    F_pred_dot_ref_hat = torch.sum(F_pred * ref_hat, dim=-1, keepdim=True)
    F_pred_perp = F_pred - F_pred_dot_ref_hat * ref_hat  # [n_atoms, 3]
    e_perp_sq = torch.sum(F_pred_perp ** 2, dim=-1)  # [n_atoms]

    # Normalised perpendicular error (≈ sin²θ when magnitudes match)
    e_perp_norm = e_perp_sq / ref_norm_sq  # [n_atoms], dimensionless

    raw_loss = configs_weight * configs_forces_weight * (
        e_parallel ** 2 + perp_weight * e_perp_norm
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Relative Forces Loss
# ------------------------------------------------------------------------------


def mean_relative_squared_error_forces(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    r"""Per-atom relative squared error of forces.

    For each atom *i*:

        L_i = ‖F_ref_i − F_pred_i‖² / (‖F_ref_i‖² + ε)

    This directly penalizes the relative error  σ_i / ‖F_ref_i‖, which corresponds
    to reducing the effective ``b`` (scatter) parameter in force parity plots.
    Small reference forces receive relative-precision constraints that would be
    lost in an absolute MSE.

    The loss is dimensionless and aggregated with the usual config- / forces-weight
    and DDP-aware reduction.
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]

    err_sq_norm = torch.sum(
        torch.square(ref["forces"] - pred["forces"]), dim=-1
    )  # [n_atoms]
    ref_norm_sq = torch.sum(
        torch.square(ref["forces"]), dim=-1
    )  # [n_atoms]
    rel_err = err_sq_norm / (ref_norm_sq + 1e-8)  # [n_atoms], dimensionless

    raw_loss = configs_weight * configs_forces_weight * rel_err
    return reduce_loss(raw_loss, ddp)

# ------------------------------------------------------------------------------
# Dipole Loss Function
# ------------------------------------------------------------------------------


def weighted_mean_squared_error_dipole(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).unsqueeze(-1)
    raw_loss = torch.square((ref["dipole"] - pred["dipole"]) / num_atoms)
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Polarizability Loss Function
# ------------------------------------------------------------------------------


def weighted_mean_squared_error_polarizability(
    ref: Batch,
    pred: TensorDict,
    ddp: Optional[
        bool
    ] = None,  # ,mean: Optional[torch.Tensor] = None , std: Optional[torch.Tensor] = None
) -> torch.Tensor:
    # polarizability: [n_graphs, ]
    # ref_polar = ref["polarizability"].view(-1, 3, 3) * std.view(1, 3, 3) + mean.view(1, 3, 3) if mean is not None and std is not None else ref["polarizability"]
    num_atoms = (ref.ptr[1:] - ref.ptr[:-1]).view(-1, 1, 1)  # [n_graphs,1]
    raw_loss = torch.square(
        (ref["polarizability"].view(-1, 3, 3) - pred["polarizability"]) / num_atoms
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Force-Norm-Weighted Cosine Distance (adaptive per-atom cosine weight)
# ------------------------------------------------------------------------------


def _force_norm_modulation(
    force_norm: torch.Tensor,
    alpha: float,
    decay_type: str,
    beta: float = 1.0,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Per-atom modulation weight as a function of the reference force norm.

    exponential:  w_i = exp(-alpha * ||F_ref_i||)
    inverse:      w_i = 1 / (1 + alpha * ||F_ref_i||)
    sigmoid:      w_i = 2 * sigmoid(alpha * (1/alpha - ||F_ref_i||))
    baseline:     w_i = 1 + beta * exp(-(||F_ref_i|| / sigma)^2)

    The first three forms amplify small reference forces and suppress large
    ones. The ``baseline`` form instead keeps large forces at weight 1
    (standard MSE behaviour) and boosts small forces by up to ``1 + beta``;
    ``alpha`` is unused in that case. Shared by the force-norm-weighted
    cosine loss and the adaptive force-norm-weighted force losses.
    """
    if decay_type == "exponential":
        modulation = torch.exp(-alpha * force_norm)  # [n_atoms]
    elif decay_type == "inverse":
        modulation = 1.0 / (1.0 + alpha * force_norm)  # [n_atoms]
    elif decay_type == "sigmoid":
        # sigmoid centred at c=1/α with steepness α
        c = 1.0 / (alpha + 1e-8)
        modulation = 2.0 * torch.sigmoid(alpha * (c - force_norm))  # [n_atoms]
    elif decay_type == "baseline":
        modulation = 1.0 + beta * torch.exp(
            -torch.square(force_norm / sigma)
        )  # [n_atoms]
    else:
        raise ValueError(
            f"Unknown force_norm_decay_type: '{decay_type}'. "
            "Expected one of: exponential, inverse, sigmoid, baseline."
        )
    return modulation


def mean_force_norm_weighted_cosine_distance(
    ref: Batch,
    pred: TensorDict,
    alpha: float = 1.0,
    decay_type: str = "exponential",
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    r"""Per-atom cosine distance modulated by the reference force norm.

    The modulation weight for atom *i* depends on the reference force magnitude
    :math:`\|F_{\text{ref},i}\|` (NOT the predicted/reference ratio):

        exponential:   w_i = exp(-α · ‖F_ref_i‖)
        inverse:       w_i = 1 / (1 + α · ‖F_ref_i‖)
        sigmoid:       w_i = 2 · σ(α · (c − ‖F_ref_i‖))

    All forms share the same physical motivation: when ‖F_ref_i‖ is **small**,
    the MSE force loss contributes little to angular constraints (its expansion
    contains ‖F_ref‖·‖F_pred‖·(1−cos), which vanishes for small forces). We
    therefore **amplify** the cosine-direction penalty for small reference
    forces and **suppress** it for large ones where the MSE already suffices.

    The per-atom loss is then:

        loss_i = w_i · (1 − cos(F_ref_i, F_pred_i))

    aggregated with the usual config- / forces-weight and DDP-aware reduction.
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]

    cos_sim = torch.nn.functional.cosine_similarity(
        pred["forces"], ref["forces"], dim=-1
    )  # [n_atoms]; built-in eps guards zero-magnitude forces

    # Per-atom reference force norm (the key quantity for modulation)
    ref_norm = torch.linalg.vector_norm(
        ref["forces"], ord=2, dim=-1
    )  # [n_atoms]

    # Compute modulation weight based on decay type
    modulation = _force_norm_modulation(ref_norm, alpha, decay_type)  # [n_atoms]

    raw_loss = (
        modulation * configs_weight * configs_forces_weight * (1.0 - cos_sim)
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Adaptive Force-Norm-Weighted Cosine Distance
#   w_i = f(||F_ref||) × (1 − cos)^(1+γ)
# ------------------------------------------------------------------------------


def mean_force_norm_adaptive_cosine_distance(
    ref: Batch,
    pred: TensorDict,
    alpha: float = 1.0,
    decay_type: str = "exponential",
    gamma: float = 1.0,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    r"""Per-atom cosine distance with adaptive weighting based on alignment quality.

    Extends ``mean_force_norm_weighted_cosine_distance`` by additionally
    down-weighting atoms whose force direction is **already well aligned**.
    The modulation weight for atom *i* is:

    .. math::

        w_i = f(\|F_{\text{ref},i}\|) \cdot (1 - \cos_i)^\gamma

    where :math:`f` is the force-norm modulation (exponential, inverse, or
    sigmoid) and :math:`\gamma \ge 0` controls how aggressively the loss
    suppresses gradients for well-aligned atoms.

    The per-atom loss is then:

    .. math::

        \mathcal{L}_i = f(\|F_{\text{ref},i}\|) \cdot (1 - \cos_i)^{1+\gamma}

    **Motivation** (analogous to focal loss):

    - When :math:`\cos_i \approx 0.99` (already well-aligned), the atom
      contributes little gradient regardless of :math:`\|F_{\text{ref}}\|`.
    - When :math:`\cos_i \approx 0.3` (poorly aligned), the atom retains
      nearly full weight.
    - :math:`\gamma = 0` recovers the original ``norm_cosine`` behaviour.

    Parameters
    ----------
    alpha : float
        Controls the decay rate of the force-norm modulation :math:`f`.
    decay_type : str
        One of ``"exponential"``, ``"inverse"``, or ``"sigmoid"``.
    gamma : float
        Exponent :math:`\gamma \ge 0` on the :math:`(1-\cos)` factor.
        Higher values more aggressively suppress well-aligned atoms.
        Default 1.0 gives a 70× gradient ratio between cos=0.3 and cos=0.99.
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]

    cos_sim = torch.nn.functional.cosine_similarity(
        pred["forces"], ref["forces"], dim=-1
    )  # [n_atoms]; built-in eps guards zero-magnitude forces

    # Per-atom reference force norm
    ref_norm = torch.linalg.vector_norm(
        ref["forces"], ord=2, dim=-1
    )  # [n_atoms]

    # Force-norm modulation f(||F_ref||) — same as the non-adaptive version
    if decay_type == "exponential":
        modulation = torch.exp(-alpha * ref_norm)  # [n_atoms]
    elif decay_type == "inverse":
        modulation = 1.0 / (1.0 + alpha * ref_norm)  # [n_atoms]
    elif decay_type == "sigmoid":
        c = 1.0 / (alpha + 1e-8)
        modulation = 2.0 * torch.sigmoid(alpha * (c - ref_norm))  # [n_atoms]
    else:
        raise ValueError(
            f"Unknown force_norm_decay_type: '{decay_type}'. "
            "Expected one of: exponential, inverse, sigmoid."
        )

    # Cosine distance with adaptive exponent: (1 - cos)^(1 + gamma)
    cos_dist = (1.0 - cos_sim).clamp(min=1e-8)  # [n_atoms], ε for stability
    cos_dist_pow = cos_dist ** (1.0 + gamma)  # [n_atoms]

    raw_loss = (
        modulation * configs_weight * configs_forces_weight * cos_dist_pow
    )
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Force-Norm-Weighted Squared Error (adaptive per-atom force loss)
# ------------------------------------------------------------------------------


def mean_force_norm_weighted_squared_error_forces(
    ref: Batch,
    pred: TensorDict,
    alpha: float = 1.0,
    decay_type: str = "exponential",
    beta: float = 1.0,
    sigma: float = 1.0,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    r"""Per-atom squared force error modulated by the reference force norm.

    The modulation weight for atom *i* depends on the reference force magnitude
    :math:`\|F_{\text{ref},i}\|` and takes the same forms as the
    force-norm-weighted cosine loss (see :func:`_force_norm_modulation`):

        exponential:   w_i = exp(-α · ‖F_ref_i‖)
        inverse:       w_i = 1 / (1 + α · ‖F_ref_i‖)
        sigmoid:       w_i = 2 · σ(α · (c − ‖F_ref_i‖))
        baseline:      w_i = 1 + β · exp(−(‖F_ref_i‖/σ)²)

    The per-atom loss is then:

        loss_i = w_i · (1/3) · ‖F_pred_i − F_ref_i‖²

    Standard force MSE is dominated by atoms with large reference forces; the
    contribution of a small-force atom vanishes with ‖δF‖², so its absolute
    error (and the directional information encoded in the vector error) is
    effectively ignored. The decay forms amplify small-force errors and
    suppress large-force ones, mirroring
    ``mean_force_norm_weighted_cosine_distance`` but acting on the force
    magnitude error itself. The ``baseline`` form instead keeps large forces
    at their standard MSE weight of 1 and boosts small forces by up to
    ``1 + β`` (β and σ set the boost height and width; α is unused).

    With α = 0 (decay forms) or β = 0 (baseline form) the modulation is
    identically 1 and the loss reduces to the plain per-component force MSE,
    aggregated with the usual config- / forces-weight and DDP-aware reduction.
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    )  # [n_atoms]

    ref_norm = torch.linalg.vector_norm(
        ref["forces"], ord=2, dim=-1
    )  # [n_atoms]
    modulation = _force_norm_modulation(
        ref_norm, alpha, decay_type, beta=beta, sigma=sigma
    )  # [n_atoms]

    # Mean over the 3 components so that the per-atom error has the same
    # scale as the plain per-component MSE when modulation == 1
    err_sq = torch.mean(
        torch.square(ref["forces"] - pred["forces"]), dim=-1
    )  # [n_atoms]

    raw_loss = modulation * configs_weight * configs_forces_weight * err_sq
    return reduce_loss(raw_loss, ddp)


def mean_force_norm_weighted_huber_forces(
    ref_forces: torch.Tensor,
    pred_forces: torch.Tensor,
    alpha: float = 1.0,
    decay_type: str = "exponential",
    beta: float = 1.0,
    sigma: float = 1.0,
    huber_delta: float = 0.01,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    r"""Per-atom Huber force loss modulated by the reference force norm.

    Same force-norm modulation as
    :func:`mean_force_norm_weighted_squared_error_forces`, applied to the
    per-atom mean of the element-wise Huber loss (with delta ``huber_delta``)
    instead of the squared error. With α = 0 (decay forms) or β = 0
    (baseline form) this reduces to the plain element-wise Huber loss.
    """
    ref_norm = torch.linalg.vector_norm(
        ref_forces, ord=2, dim=-1
    )  # [n_atoms]
    modulation = _force_norm_modulation(
        ref_norm, alpha, decay_type, beta=beta, sigma=sigma
    )  # [n_atoms]

    huber = torch.nn.functional.huber_loss(
        ref_forces, pred_forces, reduction="none", delta=huber_delta
    )  # [n_atoms, 3]
    huber_per_atom = torch.mean(huber, dim=-1)  # [n_atoms]

    raw_loss = modulation * huber_per_atom
    return reduce_loss(raw_loss, ddp)


# ------------------------------------------------------------------------------
# Conditional Losses for Forces
# ------------------------------------------------------------------------------


def conditional_mse_forces(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    # Define multiplication factors for different regimes.
    factors = torch.tensor(
        [1.0, 0.7, 0.4, 0.1], device=ref["forces"].device, dtype=ref["forces"].dtype
    )
    err = ref["forces"] - pred["forces"]
    se = torch.zeros_like(err)
    norm_forces = torch.norm(ref["forces"], dim=-1)
    c1 = norm_forces < 100
    c2 = (norm_forces >= 100) & (norm_forces < 200)
    c3 = (norm_forces >= 200) & (norm_forces < 300)
    se[c1] = torch.square(err[c1]) * factors[0]
    se[c2] = torch.square(err[c2]) * factors[1]
    se[c3] = torch.square(err[c3]) * factors[2]
    se[~(c1 | c2 | c3)] = torch.square(err[~(c1 | c2 | c3)]) * factors[3]
    raw_loss = configs_weight * configs_forces_weight * se
    return reduce_loss(raw_loss, ddp)


def conditional_huber_forces(
    ref_forces: torch.Tensor,
    pred_forces: torch.Tensor,
    huber_delta: float,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    factors = huber_delta * torch.tensor(
        [1.0, 0.7, 0.4, 0.1], device=ref_forces.device, dtype=ref_forces.dtype
    )
    norm_forces = torch.norm(ref_forces, dim=-1)
    c1 = norm_forces < 100
    c2 = (norm_forces >= 100) & (norm_forces < 200)
    c3 = (norm_forces >= 200) & (norm_forces < 300)
    c4 = ~(c1 | c2 | c3)
    se = torch.zeros_like(pred_forces)
    se[c1] = torch.nn.functional.huber_loss(
        ref_forces[c1], pred_forces[c1], reduction="none", delta=factors[0]
    )
    se[c2] = torch.nn.functional.huber_loss(
        ref_forces[c2], pred_forces[c2], reduction="none", delta=factors[1]
    )
    se[c3] = torch.nn.functional.huber_loss(
        ref_forces[c3], pred_forces[c3], reduction="none", delta=factors[2]
    )
    se[c4] = torch.nn.functional.huber_loss(
        ref_forces[c4], pred_forces[c4], reduction="none", delta=factors[3]
    )
    return reduce_loss(se, ddp)


def conditional_mse_forces_small(
    ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
) -> torch.Tensor:
    """Conditional MSE force loss with thresholds tuned for small-force regimes.

    Mirrors the 4-bin structure of ``conditional_mse_forces``, but with
    thresholds shifted to the small-force range (0.5, 2.0, 10.0 eV/Å):

    ==============  ======  ==============================
    ‖F_ref‖ (eV/Å)  Factor  Rationale
    ==============  ======  ==============================
    < 0.5           1.0     Near-equilibrium – highest prec.
    0.5 – 2.0       0.7     Small perturbations
    2.0 – 10.0      0.4     Moderate displacements
    > 10.0          0.1     Far from equilibrium – low prec.
    ==============  ======  ==============================
    """
    configs_weight = torch.repeat_interleave(
        ref.weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    configs_forces_weight = torch.repeat_interleave(
        ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
    ).unsqueeze(-1)
    factors = torch.tensor(
        [1.0, 0.7, 0.4, 0.1], device=ref["forces"].device, dtype=ref["forces"].dtype
    )
    err = ref["forces"] - pred["forces"]
    se = torch.zeros_like(err)
    norm_forces = torch.norm(ref["forces"], dim=-1)
    c1 = norm_forces < 0.5
    c2 = (norm_forces >= 0.5) & (norm_forces < 2.0)
    c3 = (norm_forces >= 2.0) & (norm_forces < 10.0)
    se[c1] = torch.square(err[c1]) * factors[0]
    se[c2] = torch.square(err[c2]) * factors[1]
    se[c3] = torch.square(err[c3]) * factors[2]
    se[~(c1 | c2 | c3)] = torch.square(err[~(c1 | c2 | c3)]) * factors[3]
    raw_loss = configs_weight * configs_forces_weight * se
    return reduce_loss(raw_loss, ddp)


def conditional_huber_forces_small(
    ref_forces: torch.Tensor,
    pred_forces: torch.Tensor,
    huber_delta: float,
    ddp: Optional[bool] = None,
) -> torch.Tensor:
    """Conditional Huber force loss with thresholds tuned for small-force regimes.

    Same 4-bin structure as ``conditional_mse_forces_small``, using Huber loss
    with per-bin delta values (factor * huber_delta).
    """
    factors = huber_delta * torch.tensor(
        [1.0, 0.7, 0.4, 0.1], device=ref_forces.device, dtype=ref_forces.dtype
    )
    norm_forces = torch.norm(ref_forces, dim=-1)
    c1 = norm_forces < 0.5
    c2 = (norm_forces >= 0.5) & (norm_forces < 2.0)
    c3 = (norm_forces >= 2.0) & (norm_forces < 10.0)
    c4 = ~(c1 | c2 | c3)
    se = torch.zeros_like(pred_forces)
    se[c1] = torch.nn.functional.huber_loss(
        ref_forces[c1], pred_forces[c1], reduction="none", delta=factors[0]
    )
    se[c2] = torch.nn.functional.huber_loss(
        ref_forces[c2], pred_forces[c2], reduction="none", delta=factors[1]
    )
    se[c3] = torch.nn.functional.huber_loss(
        ref_forces[c3], pred_forces[c3], reduction="none", delta=factors[2]
    )
    se[c4] = torch.nn.functional.huber_loss(
        ref_forces[c4], pred_forces[c4], reduction="none", delta=factors[3]
    )
    return reduce_loss(se, ddp)


# ------------------------------------------------------------------------------
# Loss Modules Combining Multiple Quantities
# ------------------------------------------------------------------------------


class WeightedEnergyForcesLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        return self.energy_weight * loss_energy + self.forces_weight * loss_forces

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f})"
        )


class WeightedForcesLoss(torch.nn.Module):
    def __init__(self, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        return self.forces_weight * loss_forces

    def __repr__(self):
        return f"{self.__class__.__name__}(forces_weight={self.forces_weight:.3f})"


class WeightedEnergyForcesCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_cosine = mean_cosine_distance_forces(ref, pred, ddp)
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        loss_energy = self.energy_weight * weighted_mean_squared_error_energy(
            ref, pred, ddp
        )
        loss_forces_mse = self.forces_weight * mean_squared_error_forces(ref, pred, ddp)
        loss_cosine = self.cosine_weight * mean_cosine_distance_forces(ref, pred, ddp)
        # Group MSE forces and cosine together as "forces" for PCGrad analysis
        loss_forces = loss_forces_mse + loss_cosine
        terms = {"energy": loss_energy, "forces": loss_forces}
        # Also expose the directional component separately for conflict analysis
        terms["forces_mse"] = loss_forces_mse
        terms["direction"] = loss_cosine
        if pred.get("stress") is not None and ref["stress"] is not None:
            terms["stress"] = (
                self.stress_weight * weighted_mean_squared_stress(ref, pred, ddp)
            )
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        loss_forces = torch.nn.functional.huber_loss(
            ref["forces"], pred["forces"], reduction=reduction, delta=self.huber_delta
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces = reduce_loss(loss_forces, ddp)
        loss_cosine = mean_cosine_distance_forces(ref, pred, ddp)
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"], reduction=reduction, delta=self.huber_delta
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        loss_forces_mse = torch.nn.functional.huber_loss(
            ref["forces"], pred["forces"], reduction=reduction, delta=self.huber_delta
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces_mse = reduce_loss(loss_forces_mse, ddp)
        loss_energy = self.energy_weight * loss_energy
        loss_forces_mse = self.forces_weight * loss_forces_mse
        loss_cosine = self.cosine_weight * mean_cosine_distance_forces(ref, pred, ddp)
        terms = {
            "energy": loss_energy,
            "forces_mse": loss_forces_mse,
            "direction": loss_cosine,
            "forces": loss_forces_mse + loss_cosine,
        }
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            terms["stress"] = self.stress_weight * loss_stress
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesNormCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_cosine = mean_force_norm_weighted_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        loss_energy = self.energy_weight * weighted_mean_squared_error_energy(
            ref, pred, ddp
        )
        loss_forces_mse = self.forces_weight * mean_squared_error_forces(ref, pred, ddp)
        loss_cosine = self.cosine_weight * mean_force_norm_weighted_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            ddp=ddp,
        )
        loss_forces = loss_forces_mse + loss_cosine
        terms = {
            "energy": loss_energy,
            "forces": loss_forces,
            "forces_mse": loss_forces_mse,
            "direction": loss_cosine,
        }
        if pred.get("stress") is not None and ref["stress"] is not None:
            terms["stress"] = (
                self.stress_weight * weighted_mean_squared_stress(ref, pred, ddp)
            )
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type})"
        )


class WeightedHuberEnergyForcesNormCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        loss_forces = torch.nn.functional.huber_loss(
            ref["forces"], pred["forces"], reduction=reduction, delta=self.huber_delta
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces = reduce_loss(loss_forces, ddp)
        loss_cosine = mean_force_norm_weighted_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"], reduction=reduction, delta=self.huber_delta
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        loss_forces_mse = torch.nn.functional.huber_loss(
            ref["forces"], pred["forces"], reduction=reduction, delta=self.huber_delta
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces_mse = reduce_loss(loss_forces_mse, ddp)
        loss_energy = self.energy_weight * loss_energy
        loss_forces_mse = self.forces_weight * loss_forces_mse
        loss_cosine = self.cosine_weight * mean_force_norm_weighted_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            ddp=ddp,
        )
        terms = {
            "energy": loss_energy,
            "forces_mse": loss_forces_mse,
            "direction": loss_cosine,
            "forces": loss_forces_mse + loss_cosine,
        }
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            terms["stress"] = self.stress_weight * loss_stress
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type})"
        )


class WeightedEnergyForcesNormCosineAdaptiveLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        cosine_gamma=1.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type
        self.cosine_gamma = cosine_gamma

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_cosine = mean_force_norm_adaptive_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            gamma=self.cosine_gamma,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type}, "
            f"cosine_gamma={self.cosine_gamma:.3f})"
        )


class WeightedHuberEnergyForcesNormCosineAdaptiveLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        cosine_gamma=1.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type
        self.cosine_gamma = cosine_gamma

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        loss_forces = torch.nn.functional.huber_loss(
            ref["forces"], pred["forces"], reduction=reduction, delta=self.huber_delta
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces = reduce_loss(loss_forces, ddp)
        loss_cosine = mean_force_norm_adaptive_cosine_distance(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            gamma=self.cosine_gamma,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"], reduction=reduction, delta=self.huber_delta
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type}, "
            f"cosine_gamma={self.cosine_gamma:.3f})"
        )


class WeightedEnergyForcesAdaptiveLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        force_norm_beta=1.0,
        force_norm_sigma=1.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type
        self.force_norm_beta = force_norm_beta
        self.force_norm_sigma = force_norm_sigma

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_force_norm_weighted_squared_error_forces(
            ref, pred,
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            beta=self.force_norm_beta,
            sigma=self.force_norm_sigma,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        loss_energy = self.energy_weight * weighted_mean_squared_error_energy(
            ref, pred, ddp
        )
        loss_forces = (
            self.forces_weight
            * mean_force_norm_weighted_squared_error_forces(
                ref, pred,
                alpha=self.force_norm_alpha,
                decay_type=self.force_norm_decay_type,
                beta=self.force_norm_beta,
                sigma=self.force_norm_sigma,
                ddp=ddp,
            )
        )
        terms = {"energy": loss_energy, "forces": loss_forces}
        if pred.get("stress") is not None and ref["stress"] is not None:
            terms["stress"] = (
                self.stress_weight * weighted_mean_squared_stress(ref, pred, ddp)
            )
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type}, "
            f"force_norm_beta={self.force_norm_beta:.3f}, "
            f"force_norm_sigma={self.force_norm_sigma:.3f})"
        )


class WeightedHuberEnergyForcesAdaptiveLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
        force_norm_alpha=1.0,
        force_norm_decay_type="exponential",
        force_norm_beta=1.0,
        force_norm_sigma=1.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.force_norm_alpha = force_norm_alpha
        self.force_norm_decay_type = force_norm_decay_type
        self.force_norm_beta = force_norm_beta
        self.force_norm_sigma = force_norm_sigma

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_forces = mean_force_norm_weighted_huber_forces(
            ref["forces"], pred["forces"],
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            beta=self.force_norm_beta,
            sigma=self.force_norm_sigma,
            huber_delta=self.huber_delta,
            ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_energy = self.energy_weight * loss_energy
        loss_forces = self.forces_weight * mean_force_norm_weighted_huber_forces(
            ref["forces"], pred["forces"],
            alpha=self.force_norm_alpha,
            decay_type=self.force_norm_decay_type,
            beta=self.force_norm_beta,
            sigma=self.force_norm_sigma,
            huber_delta=self.huber_delta,
            ddp=ddp,
        )
        terms = {"energy": loss_energy, "forces": loss_forces}
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            terms["stress"] = self.stress_weight * loss_stress
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f}, "
            f"force_norm_alpha={self.force_norm_alpha:.3f}, "
            f"force_norm_decay_type={self.force_norm_decay_type}, "
            f"force_norm_beta={self.force_norm_beta:.3f}, "
            f"force_norm_sigma={self.force_norm_sigma:.3f})"
        )


class WeightedEnergyForcesConditionalSmallLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = conditional_mse_forces_small(ref, pred, ddp)
        loss = self.energy_weight * loss_energy + self.forces_weight * loss_forces
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesConditionalSmallLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_forces = conditional_huber_forces_small(
            ref["forces"], pred["forces"],
            huber_delta=self.huber_delta, ddp=ddp,
        )
        loss = self.energy_weight * loss_energy + self.forces_weight * loss_forces
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesRelativeLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_relative_squared_error_forces(ref, pred, ddp)
        loss = self.energy_weight * loss_energy + self.forces_weight * loss_forces
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesRelativeCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_relative_squared_error_forces(ref, pred, ddp)
        loss_cosine = mean_cosine_distance_forces(ref, pred, ddp)
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        loss_energy = self.energy_weight * weighted_mean_squared_error_energy(
            ref, pred, ddp
        )
        loss_forces_mse = self.forces_weight * mean_relative_squared_error_forces(
            ref, pred, ddp
        )
        loss_cosine = self.cosine_weight * mean_cosine_distance_forces(ref, pred, ddp)
        loss_forces = loss_forces_mse + loss_cosine
        terms = {
            "energy": loss_energy,
            "forces": loss_forces,
            "forces_mse": loss_forces_mse,
            "direction": loss_cosine,
        }
        if pred.get("stress") is not None and ref["stress"] is not None:
            terms["stress"] = (
                self.stress_weight * weighted_mean_squared_stress(ref, pred, ddp)
            )
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesRelativeLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        stress_weight=0.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_forces = mean_relative_squared_error_forces(ref, pred, ddp)
        loss = self.energy_weight * loss_energy + self.forces_weight * loss_forces
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesRelativeCosineLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight=1.0,
        forces_weight=1.0,
        cosine_weight=1.0,
        stress_weight=0.0,
        huber_delta=0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "cosine_weight",
            torch.tensor(cosine_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_forces = mean_relative_squared_error_forces(ref, pred, ddp)
        loss_cosine = mean_cosine_distance_forces(ref, pred, ddp)
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.cosine_weight * loss_cosine
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_energy = self.energy_weight * loss_energy
        loss_forces_mse = self.forces_weight * mean_relative_squared_error_forces(
            ref, pred, ddp
        )
        loss_cosine = self.cosine_weight * mean_cosine_distance_forces(ref, pred, ddp)
        terms = {
            "energy": loss_energy,
            "forces_mse": loss_forces_mse,
            "direction": loss_cosine,
            "forces": loss_forces_mse + loss_cosine,
        }
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            terms["stress"] = self.stress_weight * loss_stress
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"cosine_weight={self.cosine_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesParallelPerpLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight: float = 1.0,
        forces_weight: float = 1.0,
        perp_weight: float = 1.0,
        stress_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.perp_weight = perp_weight

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_parallel_perpendicular_error_forces(
            ref, pred, perp_weight=self.perp_weight, ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss = loss + self.stress_weight * weighted_mean_squared_stress(
                ref, pred, ddp
            )
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        loss_energy = self.energy_weight * weighted_mean_squared_error_energy(
            ref, pred, ddp
        )
        loss_forces = self.forces_weight * mean_parallel_perpendicular_error_forces(
            ref, pred, perp_weight=self.perp_weight, ddp=ddp,
        )
        terms = {"energy": loss_energy, "forces": loss_forces}
        if pred.get("stress") is not None and ref["stress"] is not None:
            terms["stress"] = (
                self.stress_weight * weighted_mean_squared_stress(ref, pred, ddp)
            )
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"perp_weight={self.perp_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesParallelPerpLoss(torch.nn.Module):
    def __init__(
        self,
        energy_weight: float = 1.0,
        forces_weight: float = 1.0,
        perp_weight: float = 1.0,
        stress_weight: float = 0.0,
        huber_delta: float = 0.01,
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )
        self.perp_weight = perp_weight

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_forces = mean_parallel_perpendicular_error_forces(
            ref, pred, perp_weight=self.perp_weight, ddp=ddp,
        )
        loss = (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
        )
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            loss = loss + self.stress_weight * loss_stress
        return loss

    def get_terms(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> dict:
        """Return individual loss terms for PCGrad and monitoring."""
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        reduction = "none" if ddp else "mean"
        loss_energy = torch.nn.functional.huber_loss(
            ref["energy"] / num_atoms,
            pred["energy"] / num_atoms,
            reduction=reduction,
            delta=self.huber_delta,
        )
        if ddp:
            loss_energy = reduce_loss(loss_energy, ddp)
        loss_energy = self.energy_weight * loss_energy
        loss_forces = self.forces_weight * mean_parallel_perpendicular_error_forces(
            ref, pred, perp_weight=self.perp_weight, ddp=ddp,
        )
        terms = {"energy": loss_energy, "forces": loss_forces}
        if pred.get("stress") is not None and ref["stress"] is not None:
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"],
                reduction=reduction, delta=self.huber_delta,
            )
            if ddp:
                loss_stress = reduce_loss(loss_stress, ddp)
            terms["stress"] = self.stress_weight * loss_stress
        return terms

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, "
            f"perp_weight={self.perp_weight:.3f}, "
            f"stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesStressLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_stress = weighted_mean_squared_stress(ref, pred, ddp)
        return (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.stress_weight * loss_stress
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, stress_weight={self.stress_weight:.3f})"
        )


class WeightedHuberEnergyForcesStressLoss(torch.nn.Module):
    def __init__(
        self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0, huber_delta=0.01
    ) -> None:
        super().__init__()
        # We store the huber_delta rather than a loss with fixed reduction.
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        if ddp:
            loss_energy = torch.nn.functional.huber_loss(
                ref["energy"] / num_atoms,
                pred["energy"] / num_atoms,
                reduction="none",
                delta=self.huber_delta,
            )
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces = torch.nn.functional.huber_loss(
                ref["forces"], pred["forces"], reduction="none", delta=self.huber_delta
            )
            loss_forces = reduce_loss(loss_forces, ddp)
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"], reduction="none", delta=self.huber_delta
            )
            loss_stress = reduce_loss(loss_stress, ddp)
        else:
            loss_energy = torch.nn.functional.huber_loss(
                ref["energy"] / num_atoms,
                pred["energy"] / num_atoms,
                reduction="mean",
                delta=self.huber_delta,
            )
            loss_forces = torch.nn.functional.huber_loss(
                ref["forces"], pred["forces"], reduction="mean", delta=self.huber_delta
            )
            loss_stress = torch.nn.functional.huber_loss(
                ref["stress"], pred["stress"], reduction="mean", delta=self.huber_delta
            )
        return (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.stress_weight * loss_stress
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, stress_weight={self.stress_weight:.3f})"
        )


class UniversalLoss(torch.nn.Module):
    def __init__(
        self, energy_weight=1.0, forces_weight=1.0, stress_weight=1.0, huber_delta=0.01
    ) -> None:
        super().__init__()
        self.huber_delta = huber_delta
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "stress_weight",
            torch.tensor(stress_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        num_atoms = ref.ptr[1:] - ref.ptr[:-1]
        configs_stress_weight = ref.stress_weight.view(-1, 1, 1)
        configs_energy_weight = ref.energy_weight
        configs_forces_weight = torch.repeat_interleave(
            ref.forces_weight, ref.ptr[1:] - ref.ptr[:-1]
        ).unsqueeze(-1)
        if ddp:
            loss_energy = torch.nn.functional.huber_loss(
                configs_energy_weight * ref["energy"] / num_atoms,
                configs_energy_weight * pred["energy"] / num_atoms,
                reduction="none",
                delta=self.huber_delta,
            )
            loss_energy = reduce_loss(loss_energy, ddp)
            loss_forces = conditional_huber_forces(
                configs_forces_weight * ref["forces"],
                configs_forces_weight * pred["forces"],
                huber_delta=self.huber_delta,
                ddp=ddp,
            )
            loss_stress = torch.nn.functional.huber_loss(
                configs_stress_weight * ref["stress"],
                configs_stress_weight * pred["stress"],
                reduction="none",
                delta=self.huber_delta,
            )
            loss_stress = reduce_loss(loss_stress, ddp)
        else:
            loss_energy = torch.nn.functional.huber_loss(
                configs_energy_weight * ref["energy"] / num_atoms,
                configs_energy_weight * pred["energy"] / num_atoms,
                reduction="mean",
                delta=self.huber_delta,
            )
            loss_forces = conditional_huber_forces(
                configs_forces_weight * ref["forces"],
                configs_forces_weight * pred["forces"],
                huber_delta=self.huber_delta,
                ddp=ddp,
            )
            loss_stress = torch.nn.functional.huber_loss(
                configs_stress_weight * ref["stress"],
                configs_stress_weight * pred["stress"],
                reduction="mean",
                delta=self.huber_delta,
            )
        return (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.stress_weight * loss_stress
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, stress_weight={self.stress_weight:.3f})"
        )


class WeightedEnergyForcesVirialsLoss(torch.nn.Module):
    def __init__(
        self, energy_weight=1.0, forces_weight=1.0, virials_weight=1.0
    ) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "virials_weight",
            torch.tensor(virials_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_virials = weighted_mean_squared_virials(ref, pred, ddp)
        return (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.virials_weight * loss_virials
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, virials_weight={self.virials_weight:.3f})"
        )


class DipoleSingleLoss(torch.nn.Module):
    def __init__(self, dipole_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "dipole_weight",
            torch.tensor(dipole_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss = (
            weighted_mean_squared_error_dipole(ref, pred, ddp) * 100.0
        )  # scale adjustment
        return self.dipole_weight * loss

    def __repr__(self):
        return f"{self.__class__.__name__}(dipole_weight={self.dipole_weight:.3f})"


class DipolePolarLoss(torch.nn.Module):
    def __init__(
        self, dipole_weight=1.0, polarizability_weight=1.0
    ) -> (
        None
    ):  # dipole_mean=None,dipole_std=None,polarizability_mean=None,polarizability_std=None
        super().__init__()
        self.register_buffer(
            "dipole_weight",
            torch.tensor(dipole_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "polarizability_weight",
            torch.tensor(polarizability_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_dipole = weighted_mean_squared_error_dipole(
            ref, pred, ddp
        )  # ,self.dipole_mean,self.dipole_std) #* 100.0  # scale adjustment

        loss_polarizability = weighted_mean_squared_error_polarizability(
            ref, pred, ddp
        )  # ,self.polarizability_mean,self.polarizability_std) #* 100.0  # scale adjustment
        return (
            self.dipole_weight * loss_dipole
            + self.polarizability_weight * loss_polarizability
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"dipole_weight={self.dipole_weight:.3f}, polarizability_weight={self.polarizability_weight:.3f})"
        )


class WeightedEnergyForcesDipoleLoss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0, dipole_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "dipole_weight",
            torch.tensor(dipole_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_squared_error_energy(ref, pred, ddp)
        loss_forces = mean_squared_error_forces(ref, pred, ddp)
        loss_dipole = weighted_mean_squared_error_dipole(ref, pred, ddp) * 100.0
        return (
            self.energy_weight * loss_energy
            + self.forces_weight * loss_forces
            + self.dipole_weight * loss_dipole
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f}, dipole_weight={self.dipole_weight:.3f})"
        )


class WeightedEnergyForcesL1L2Loss(torch.nn.Module):
    def __init__(self, energy_weight=1.0, forces_weight=1.0) -> None:
        super().__init__()
        self.register_buffer(
            "energy_weight",
            torch.tensor(energy_weight, dtype=torch.get_default_dtype()),
        )
        self.register_buffer(
            "forces_weight",
            torch.tensor(forces_weight, dtype=torch.get_default_dtype()),
        )

    def forward(
        self, ref: Batch, pred: TensorDict, ddp: Optional[bool] = None
    ) -> torch.Tensor:
        loss_energy = weighted_mean_absolute_error_energy(ref, pred, ddp)
        loss_forces = mean_normed_error_forces(ref, pred, ddp)
        return self.energy_weight * loss_energy + self.forces_weight * loss_forces

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(energy_weight={self.energy_weight:.3f}, "
            f"forces_weight={self.forces_weight:.3f})"
        )

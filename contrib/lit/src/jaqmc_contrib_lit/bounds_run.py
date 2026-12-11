# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Paired nested FermiNet training and held-out variational LIT measurements."""

import csv
import logging
from operator import itemgetter
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
from upath import UPath

from jaqmc.utils.checkpoint import tree_from_npz, tree_to_npz
from jaqmc.utils.cli import load_yaml
from jaqmc_contrib_lit.bounds import (
    BoundMeasurement,
    Objective,
    bound_loss_gradient,
    fit_bounds,
    measure_bounds,
    minimum_action,
)
from jaqmc_contrib_lit.config import LITConfig
from jaqmc_contrib_lit.frequency_pools import sample_factor
from jaqmc_contrib_lit.frequency_run import FrequencySampler
from jaqmc_contrib_lit.ground import Ground
from jaqmc_contrib_lit.sampling import Density, batched
from jaqmc_contrib_lit.workflow import _write_archive

logger = logging.getLogger(__name__)
_OBJECTIVES: tuple[Objective, Objective] = ("difference", "log_ratio")


def _columns(parent_dim: int, heads: int) -> tuple[np.ndarray, ...]:
    old = np.arange(parent_dim)
    if not heads:
        return (old,)
    new = parent_dim + np.arange(heads)
    return old, np.r_[old, new], np.r_[old, new + heads]


def _load_parent(exp: FrequencySampler, cfg: LITConfig, ground: Ground) -> None:
    path = UPath(cfg.bounds.parent_run)
    with (path / "lit_config.yaml").open() as config_stream:
        previous = load_yaml(config_stream)["lit"]
    old_path = UPath(previous["ground"]["checkpoint_path"]).resolve()
    current_path = UPath(cfg.ground.checkpoint_path).resolve()
    with (path / "lit_spectrum.npz").open("rb") as stream, np.load(stream) as result:
        step = int(result["ground_step"])
        checkpoint = f"train_ckpt_{step:06d}.npz"
        if (
            (old_path / checkpoint if old_path.is_dir() else old_path)
            != (current_path / checkpoint if current_path.is_dir() else current_path)
            or step != ground.step
            or not np.isclose(
                result["ground_energy"], ground.energy, rtol=0, atol=1e-12
            )
            or str(result["axes"]) != cfg.axes.lower()
            or not np.array_equal(result["eta"], cfg.eta)
        ):
            raise ValueError(
                "Parent and extension require the same ground, dipole and width"
            )
        method = str(result["method"])
        if method == "frequency_galerkin":
            name = "frequency_best.npz"
        elif method == "variational_bounds":
            name = "bounds_networks.npz"
        else:
            raise ValueError(
                "Expected a frequency_galerkin or variational_bounds parent"
            )
        with (path / name).open("rb") as ckpt, np.load(ckpt) as saved:
            if method == "frequency_galerkin":
                if (
                    int(saved["step"]) != int(result["selected_step"])
                    or not np.array_equal(saved["axes"], exp.axes)
                    or not np.array_equal(saved["gamma"], result["mixing"])
                    or not np.array_equal(saved["poles"], result["training_poles"])
                ):
                    raise ValueError(
                        "Parent checkpoint disagrees with its selected spectrum"
                    )
                cols = np.arange(len(saved["gains"]) + 1)
            else:
                spaces = _columns(int(saved["parent_dim"]), int(saved["heads"]))
                choice = (
                    str(result["preferred_arm"])
                    if cfg.bounds.parent_arm == "preferred"
                    else cfg.bounds.parent_arm
                )
                if len(spaces) == 1 or choice == "none":
                    cols = spaces[0]
                else:
                    cols = spaces[("parent", *_OBJECTIVES).index(choice)]
            params = tree_from_npz(saved, {"networks": ground.params})["networks"]
            exp.p = jax.tree.map(lambda leaf: jnp.asarray(leaf[cols[1:] - 1]), params)
            exp.gains = saved["gains"][cols[1:] - 1]
            exp.density = Density(saved["center"], saved["norms"][cols])


def _initialize(
    exp: FrequencySampler, cfg: LITConfig, ground: Ground, start: dict
) -> tuple[dict, np.ndarray]:
    if cfg.bounds.parent_run:
        _load_parent(exp, cfg, ground)
        v, _, g, x, weight = exp.fields(exp.opt.monitor_samples)
        raw = (
            batched(exp.bank.batched_values, x, exp.opt.batch_size, start)[0]
            * weight[:, None]
        )
        squares = np.sum(raw**2, axis=0)
        norms = squares / (g @ g)
        gains = np.sqrt((v[:, 0] @ v[:, 0]) / squares)
        parent = exp.p
    else:
        exp.calibrate(start)
        exp.density.norms *= exp.initial_src_norm[0] / exp.density.norms[0]
        gains, norms = exp.gains, exp.density.norms[1:]
        parent = jax.tree.map(itemgetter(slice(0)), start)
        exp.gains = np.empty(0)
        exp.density = Density(exp.density.center, exp.density.norms[:1])
    if not np.all(np.isfinite(norms) & (norms > 0) & np.isfinite(gains) & (gains > 0)):
        raise FloatingPointError("Unresolved new columns at bounds calibration")
    exp.gains = np.r_[exp.gains, gains, gains]
    exp.density = Density(exp.density.center, np.r_[exp.density.norms, norms, norms])
    return parent, gains


def _train(
    exp: FrequencySampler, cfg: LITConfig, ground: Ground
) -> tuple[int, np.ndarray]:
    opt, bounds = exp.opt, cfg.bounds
    start = exp.bank.initialize(bounds.heads, exp.rng)
    parent, gains = _initialize(exp, cfg, ground, start)
    n = 1 + len(exp.gains) - 2 * bounds.heads
    selections = _columns(n, bounds.heads)[1:]
    arms = [start, start]
    adam = optax.adam(bounds.learning_rate)
    states = [adam.init(start), adam.init(start)]
    chain = exp.chain(opt.chains)

    @jax.jit
    def update(
        p: dict, grad: dict, state: optax.OptState
    ) -> tuple[dict, optax.OptState]:
        change, state = adam.update(grad, state, p)
        return optax.apply_updates(p, change), state

    def join() -> dict:
        return jax.tree.map(lambda *leaves: jnp.concatenate(leaves), parent, *arms)

    history = np.empty((bounds.steps, 2))
    exp.p = join()
    for step in range(bounds.steps):
        v, w, _, x, weights = exp.fields(opt.chains * opt.draws, chain)
        for arm, (objective, cols) in enumerate(
            zip(_OBJECTIVES, selections, strict=True)
        ):
            loss, dv, dw = bound_loss_gradient(
                v[:, cols],
                w[:, cols],
                exp.train_z.real,
                cfg.eta,
                exp.quad,
                objective,
                n,
            )
            grad = exp.bank.pull_fields(
                arms[arm], x, weights[:, None] * gains, dv, dw, opt.batch_size
            )
            if not np.isfinite(loss) or not np.isfinite(float(optax.global_norm(grad))):
                raise FloatingPointError(
                    f"Nonfinite {objective} update at step {step + 1}"
                )
            arms[arm], states[arm] = update(arms[arm], grad, states[arm])
            history[step, arm] = loss
        exp.p = join()
        if (step + 1) % 100 == 0:
            vv, _, gg, _, _ = exp.fields(opt.monitor_samples)
            norms = np.sum((vv[:, n:] / exp.gains[n - 1 :]) ** 2, axis=0)
            norms /= gg @ gg
            if not np.all(np.isfinite(norms) & (norms > 0)):
                raise FloatingPointError(
                    "Unresolved sampling norms for updated columns"
                )
            exp.density = Density(
                exp.density.center, np.r_[exp.density.norms[:n], norms]
            )
        if (step + 1) % 100 == 0 or step + 1 == bounds.steps:
            logger.info(
                "Paired step %d/%d, difference %.6g, log ratio %.6g",
                step + 1,
                bounds.steps,
                *history[step],
            )
    return n, history


def evaluate_spaces(
    fits: np.ndarray, groups: np.ndarray, z: np.ndarray, n: int, heads: int, path: UPath
) -> dict:
    """Evaluate two independent fits on common ground-normalized held-out factors.

    Returns:
        Measurements indexed by space, fit, group and frequency, and paired summaries.
    """
    names = ("parent", *_OBJECTIVES) if heads else ("parent",)
    shape = (len(names), len(fits), len(groups), len(z))
    metrics = {
        key: np.empty(shape, dtype=bool if key == "interval_valid" else float)
        for key in BoundMeasurement._fields
    }
    action = np.empty((len(names), len(groups), len(z)))
    coeff = np.zeros((len(names), len(fits), len(z), n + 2 * heads, 2))
    filename = "bounds_development.csv" if heads else "bounds_validation.csv"
    with (path / filename).open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            (
                "space",
                "fit",
                "group",
                "omega_Ha",
                "group_min_action",
                *BoundMeasurement._fields,
            )
        )
        for arm, cols in enumerate(_columns(n, heads)):
            for i, factor in enumerate(fits):
                w, v = np.hsplit(factor, 2)
                for k, node in enumerate(z):
                    coeff[arm, i, k, cols] = fit_bounds(
                        v[:, cols], w[:, cols], node.real, node.imag
                    )
            for j, factor in enumerate(groups):
                w, v = (field[:, cols] for field in np.hsplit(factor, 2))
                for k, node in enumerate(z):
                    action[arm, j, k] = minimum_action(v, w, node)
                    for i in range(len(fits)):
                        rec = measure_bounds(
                            v, w, node.real, node.imag, coeff[arm, i, k, cols]
                        )
                        for key, value in rec._asdict().items():
                            metrics[key][arm, i, j, k] = value
                        out.writerow(
                            (names[arm], i, j, node.real, action[arm, j, k], *rec)
                        )

    return dict(
        **metrics,
        arms=names,
        group_min_action=action,
        coefficients=coeff,
        **_compare_spaces(metrics, action),
    )


def _compare_spaces(metrics: dict[str, np.ndarray], action: np.ndarray) -> dict:
    # NaNs propagate: every group and frequency contributes to the decision.
    scores = np.stack(
        [metrics[key].mean(axis=-1) for key in ("log_ratio", "rho_squared")], axis=-1
    )
    means = scores.mean(axis=2)
    m = np.median(action, axis=1).min(axis=-1)
    improved = (means[1:] < means[0]).all(axis=(1, 2)) & (m[1:] < m[0])
    preferred = "none"
    comparison = {}
    if len(improved):
        paired = scores[1] - scores[2]
        paired_mean = paired.mean(axis=1)
        paired_sd = paired.std(axis=1, ddof=1)
        comparison = dict(
            paired_difference_mean=paired_mean, paired_difference_sd=paired_sd
        )
        separated = (paired_mean > paired_sd).all()
        if improved[1] and (not improved[0] or separated):
            preferred = "log_ratio"
        elif improved[0]:
            preferred = "difference"
    return dict(
        **comparison,
        mean_log_ratio=means[:, :, 0],
        mean_rho_squared=means[:, :, 1],
        min_median_action=m,
        improved=improved,
        preferred_arm=preferred,
        group_internal_pass=metrics["interval_valid"]
        & (metrics["relative_half_width"] <= 0.02)
        & (metrics["rho_squared"] <= 0.01**2),
    )


def run_bounds(
    ground: Ground,
    cfg: LITConfig,
    omega: np.ndarray,
    axes: tuple[int, ...],
    seed: int,
    path: UPath,
) -> dict:
    exp = FrequencySampler(ground, cfg, omega, axes, seed)
    start = perf_counter()
    if cfg.bounds.steps:
        n, history = _train(exp, cfg, ground)
        heads = cfg.bounds.heads
    else:
        _load_parent(exp, cfg, ground)
        n, heads = len(exp.gains) + 1, 0
        history = np.empty((0, len(_OBJECTIVES)))
    _write_archive(
        path / "bounds_networks.npz",
        dict(
            **tree_to_npz({"networks": exp.p}),
            gains=exp.gains,
            norms=exp.density.norms,
            center=exp.density.center,
            parent_dim=n,
            heads=heads,
        ),
    )
    training_seconds = perf_counter() - start

    def factors(count: int, samples: int) -> np.ndarray:
        blocks = []
        for _ in range(count):
            factor, g2 = sample_factor(exp, samples)
            if not np.isfinite(g2) or g2 <= 0:
                raise FloatingPointError(
                    "Unresolved ground norm in variational measurement"
                )
            blocks.append(factor / np.sqrt(g2))
        return np.stack(blocks)

    fits = factors(2, exp.opt.fit_samples)
    groups = factors(exp.opt.blind_groups, exp.opt.blind_samples)
    _write_archive(
        path / "bounds_fields.npz",
        dict(
            fit=fits,
            holdout=groups,
            parent_dim=n,
            heads=heads,
            z=exp.z,
            fit_samples=exp.opt.fit_samples,
            blind_samples=exp.opt.blind_samples,
        ),
    )
    result = evaluate_spaces(fits, groups, exp.z, n, heads, path)
    return dict(
        **result,
        method="variational_bounds",
        validation_pool="development" if heads else "independent",
        training_history=history,
        training_objectives=_OBJECTIVES,
        training_omega=exp.train_z.real,
        quadrature=exp.quad,
        training_seconds=training_seconds,
        parent_dim=n,
        heads=heads,
        source_centers=exp.density.center,
    )

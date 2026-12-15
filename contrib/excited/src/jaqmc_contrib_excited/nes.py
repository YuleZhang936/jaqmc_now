# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Natural excited states with separate spin-paired scalar and vector blocks."""

from collections.abc import Callable
from dataclasses import field
from typing import Any

import jax
import jax.numpy as jnp

from jaqmc.array_types import ArrayDict, Params
from jaqmc.estimator import EstimatorCollection, PerWalkerEstimator
from jaqmc.estimator.total_energy import TotalEnergy
from jaqmc.optimizer.sr import SROptimizer
from jaqmc.sampler.base import BatchLogProb
from jaqmc.utils import parallel_jax
from jaqmc.utils.config import configurable_dataclass
from jaqmc.utils.wiring import runtime_dep, wire
from jaqmc.workflow.stage import VMCWorkStage
from jaqmc.workflow.vmc import VMCTrainConfig, VMCWorkflow
from jaqmc_contrib_excited.geminal import PairedStates, Replicas


def move(
    key: jax.Array,
    x: jax.Array,
    logprob: Callable[[jax.Array], jax.Array],
    center: jax.Array,
    width: jax.Array | float,
    steps: int,
) -> tuple[jax.Array, jax.Array]:
    """Move a batch of replicas with a distance-dependent Gaussian proposal.

    Returns:
        Updated coordinates and the fraction accepted across the local batch.
    """

    def step(
        state: tuple[jax.Array, jax.Array], rng: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
        current, log = state
        noise, prob = jax.random.split(rng)
        eps = jax.random.normal(noise, current.shape)
        radius = 0.04 + jnp.sum((current - center) ** 2, axis=-1, keepdims=True)
        new = current + eps * width * jnp.sqrt(radius)
        ratio = radius / (0.04 + jnp.sum((new - center) ** 2, axis=-1, keepdims=True))
        # The radial proposal is asymmetric. Include both the log normalizer
        # and quadratic term of the reverse transition in the Hastings ratio.
        correction = (
            1.5 * jnp.log(ratio)
            + 0.5 * (1 - ratio) * jnp.sum(eps**2, axis=-1, keepdims=True)
        ).sum(axis=(-3, -2, -1))
        proposed = logprob(new)
        accepted = (
            jnp.log(jax.random.uniform(prob, log.shape)) < proposed - log + correction
        )
        return (
            jnp.where(accepted[:, None, None, None], new, current),
            jnp.where(accepted, proposed, log),
        ), accepted

    (x, _), accepted = jax.lax.scan(step, (x, logprob(x)), jax.random.split(key, steps))
    return x, accepted.astype(x.dtype).mean()


@configurable_dataclass
class ReplicaSampler:
    """Radial Metropolis sampler for the full determinant density.

    Args:
        steps: Proposals per VMC step.
        initial_width: Dimensionless proposal scale.
        center: Nuclear charge center from the model.
    """

    steps: int = 12
    initial_width: float = 0.3
    center: jax.Array = runtime_dep()

    def init(self, data: ArrayDict, rngs: jax.Array) -> jax.Array:
        del data, rngs
        return jnp.asarray(self.initial_width)

    def step(
        self,
        batch_log_prob: BatchLogProb,
        data: ArrayDict,
        state: jax.Array,
        rngs: jax.Array,
    ) -> tuple[ArrayDict, ArrayDict, jax.Array]:
        x, accept = move(
            rngs,
            data["electrons"],
            lambda y: batch_log_prob({"electrons": y}),
            self.center,
            state,
            self.steps,
        )
        acceptance = parallel_jax.pmean(accept)
        return (
            {"electrons": x},
            {"pmove": acceptance},
            jnp.clip(state * jnp.exp(0.2 * (acceptance - 0.45)), 0.02, 1.0),
        )


@configurable_dataclass
class JointHamiltonian(PerWalkerEstimator):
    """Apply the physical Hamiltonian to each row and take the NES trace."""

    model: PairedStates = runtime_dep()

    def evaluate_single_walker(
        self,
        params: Params,
        data: Replicas,
        prev_walker_stats: Any,
        state: None,
        rngs: jax.Array,
    ) -> tuple[ArrayDict, None]:
        del prev_walker_stats, rngs
        return {"energy:joint": self.model.joint_energy(params, data)}, state


@configurable_dataclass
class BlockEnergy(EstimatorCollection):
    action: JointHamiltonian = field(default_factory=JointHamiltonian)
    total: TotalEnergy = field(default_factory=TotalEnergy)


@configurable_dataclass
class PairedTraining(VMCWorkflow):
    """Optimize an energy trace in one symmetry sector.

    Args:
        model: Singlet neural wavefunction shared over the joint state.
        sampler: Adaptive Metropolis proposal for the determinant density.
        train: VMC work stage settings.
    """

    model: PairedStates = field(default_factory=PairedStates)
    sampler: ReplicaSampler = field(default_factory=ReplicaSampler)
    train: VMCTrainConfig = field(
        default_factory=lambda: VMCTrainConfig(
            optim=SROptimizer(
                learning_rate=0.02,
                damping=1.0e-4,
                robust_gamma=None,
                max_norm=0.06,
                max_cond_num=1.0e9,
                spring_mu=0.9,
                march_beta=None,
                score_chunk_size=None,
                gram_num_chunks=1,
            )
        )
    )

    def build_runtime(self) -> None:
        stage = VMCWorkStage.builder(self.train.run, self.model, name="train")
        wire(self.sampler, center=self.model.center)
        stage.configure_sample_plan(self.model.evaluate, {"electrons": self.sampler})
        stage.configure_optimizer(self.train.optim, f_log_psi=self.model.evaluate)
        energy = BlockEnergy()
        wire(energy.action, model=self.model)
        stage.configure_estimators(energy)
        stage.configure_loss_grads(self.train.grads)
        stage.configure_writers(self.train.writers)
        self.train_stage = stage.build()
        self.data_init = self.model.data_init

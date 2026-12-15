# LIT spectra

Electric-dipole Lorentz integral transform (LIT) calculations are provided by
the optional `jaqmc-contrib-lit` contribution. Installing it adds a top-level
`lit` command to JaQMC; the normal molecule training, evaluation, sampler, and
checkpoint code paths do not import LIT. This package is experimental and is
maintained independently from the JaQMC core API.

Install from a source checkout with:

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
~~~

After installation, `jaqmc lit run --help` describes the spectrum command.

## Run a spectrum

First train the ground-state wavefunction with the standard molecule workflow:

~~~bash
jaqmc molecule train --yml ground.yml \
  workflow.save_path=./runs/ground
~~~

Then run LIT using that checkpoint:

~~~bash
jaqmc lit run --yml lit.yml \
  workflow.save_path=./runs/lit \
  lit.ground.checkpoint_path=./runs/ground
~~~

The LIT settings are grouped by responsibility. A compact configuration looks
like:

~~~yaml
lit:
  eta: 0.01
  axes: z
  output_filename: lit_spectrum.npz

  omega:
    minimum: 0.750
    maximum: 1.500
    points: 751

  ground:
    checkpoint_path: ./runs/ground
    allow_untrained: false
    energy: null
    energy_steps: 32
    burn_in: 150

  source:
    center_steps: 64
    center_override: [0.0, 0.0, 0.0]
    norm_override: null
    burn_in: 150
    floor: 0.0001
    train_pool_batches: 512
    eval_pool_batches: 64
    pool_stride: 4
    reuse_pool: true
    save_pool: true
    distillation_iterations: 3000

  parallel:
    mode: local_devices
    train_batch_size_per_device: 1024
    eval_batch_size_per_device: 1024

  solver:
    iterations: 6000
    learning_rate: 0.002
    reverse_kl_weight: 1.0
    spring_epsilon: 0.001
    spring_decay: 0.99
    spring_damping_floor: 1.0e-12
    sr_max_norm: 0.02
    warm_start_omega: -3.674932217565499
    warm_start_iterations: 1500
    selection_interval: 100
    log_interval: 100

  continuation:
    iterations: 6000
    step_fraction: 0.2
    step_growth_factor: 1.25
    fidelity_retention: 0.95
    ess_fraction_minimum: 0.05
    minimum_step: null
    maximum_points: 1000

  ansatz:
    determinants: 16
    hidden_dims_single: [64, 64, 64, 64]
    hidden_dims_double: [16, 16, 16, 16]
    envelope: abs_isotropic
    orbitals_spin_split: true
~~~

An explicit, strictly increasing `lit.omega.values` sequence takes precedence
over the uniform grid. The He input in {ghsrc}`contrib/lit/examples/he`
covers both bound states and the ionization continuum. Its 751 points
include both endpoints, with $\Delta\omega=0.001$ Ha and $\eta=0.01$ Ha.

## Live spectrum

Each completed axis and frequency adds one row to `lit_spectrum.csv` and
refreshes `lit_spectrum.png` in the LIT output directory. Both filenames
follow the stem of `lit.output_filename`. The CSV records the axis, energy and
width in Ha, signed LIT, broadened response $S=\eta L/\pi$, standard error
of the signed LIT, fidelity, reweighting ESS fraction and selected iteration.
The error column is empty with only one evaluation block.

The figure shows $S$ for the completed points on each axis. The log reports
the current values and the largest sampled response so far on the current
axis. This maximum depends on the grid and broadening. It can occur at the
edge of a partial scan.

The final `lit_spectrum.npz` includes the raw arrays, held-out fidelity,
reverse KL, importance-sampling diagnostics, error monitors, continuation
records and matched jackknife statistics when multiple blocks are available.
The CSV and PNG contain observations only. Resuming from a continuation
checkpoint restores the bridge to the first reported frequency and starts
the reported grid from its first point.

## Timing

Source distillation, warm start and each frequency optimization log cumulative
wall time (`elapsed_s`) and the part spent on held-out evaluations
(`heldout_s`). Each optimization resets both counters. Validation waits for
pending parameter updates before its timer starts. With logging enabled,
source distillation and warm start also report the first update, which can
include JAX compilation and an initial evaluation. Differences between later
log entries give the steady cost of updates and validation. The continuation
summary reports `continuation_s` for the entire bridge, including its probes.

The CSV and final NPZ record `executed_iterations` alongside the iteration
selected for the spectrum. Each row's `point_seconds` covers optimization
and estimation through error analysis, ending before the live files are
written. The cumulative `elapsed_seconds` starts at the beginning of the LIT
run and excludes the separate ground-state training command. The log
estimates `axis_remaining_s` by multiplying the mean point time on this axis
by the number of points left. This estimate excludes future output time and
can change as the solver stops at different iterations.

## Execution model

The He example optimizes at the warm-start frequency for 1,500 updates.
Adaptive continuation then approaches the first grid point, 0.750 Ha.
The default minimum step is the smaller of
`lit.continuation.step_fraction * lit.eta` and the smallest grid spacing,
which gives 0.001 Ha for He. Only the reported grid appears in the live files.

The reported frequency scan is serial because each response state initializes
the next frequency. parallel.mode: local_devices only shards the walkers for
one frequency across devices controlled by one JAX process; it does not split
the continuation chain. Configured global batches must be divisible by the
local device count. Alternatively, per-device batch sizes are multiplied by
that count.

The current source-sector policy is deliberately narrow:

- one-center atoms use an automatically diagnosed hard response parity
  opposite to the restored ground state;
- multi-center systems are accepted only when sector discovery returns C1.

The response ansatz is independent of the ground-state ansatz. LIT-specific
source pools, continuation checkpoints, and corrupt-checkpoint fallback live
inside jaqmc-contrib-lit; they do not alter JaQMC's standard checkpoint format.

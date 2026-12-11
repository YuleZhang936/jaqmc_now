# Helium variational LIT experiment

Two objectives trained four new FermiNets each on the same 25-column parent
space. Both narrowed the empirical bounds and reduced the mean squared
residual on the development window. The two coefficient fits disagreed on
which arm had the smaller residual, so the selection rule retained the
difference arm. With that 29-column space frozen, **both independent fits
passed the joint accuracy target at 0 of 1,201 frequencies**.
[Experiment summary](../../examples/closed_shell/frequency_controls.md#paired-variational-extensions-on-he)

## Evidence for review

| Question | Files |
|---|---|
| What does the theory predict? | [Original report with embedded reference scripts](../../../../NQS_LIT_Variational_Bounds.pdf) · [Searchable text](theory.txt) · [Typeset equations and definitions in the package guide](../../docs/index.md#two-sided-variational-bounds) |
| Which equations were implemented? | [Coefficient fit, functionals and analytic gradient](../../src/jaqmc_contrib_lit/bounds.py) · [Training, validation and arm selection](../../src/jaqmc_contrib_lit/bounds_run.py) · [Analytic and FermiNet gradient tests](../../tests/test_bounds.py) |
| What happened during training? | [All 1,000 paired losses](runs/frequency_lit/he_bounds_pilot/training_history.csv) · [Resolved configuration](runs/frequency_lit/he_bounds_pilot/lit_config.yaml) · [Development plot](runs/frequency_lit/he_bounds_pilot/he_bounds_pilot.png) |
| Why was the difference arm selected? | [Per-fit scores](runs/frequency_lit/he_bounds_pilot/he_bounds_scores.csv) · [All 7,230 development measurements](runs/frequency_lit/he_bounds_pilot/bounds_development.csv) · [Fits and held-out matrices](runs/frequency_lit/he_bounds_pilot/bounds_fields.npz) · [Coefficients and paired differences](runs/frequency_lit/he_bounds_pilot/lit_spectrum.npz) |
| How far is the selected space from the reference? | [1,201-point spectrum with reference and mean measurements](runs/frequency_lit/he_bounds_validation/spectrum_summary.csv) · [Per-fit scores](runs/frequency_lit/he_bounds_validation/he_bounds_scores.csv) · [All 12,010 independent measurements](runs/frequency_lit/he_bounds_validation/bounds_validation.csv) |
| Can the full-grid experiment be independently checked? | [Fit and holdout matrices](runs/frequency_lit/he_bounds_validation/bounds_fields.npz) · [Coefficients and per-group estimates](runs/frequency_lit/he_bounds_validation/lit_spectrum.npz) · [Validation configuration](runs/frequency_lit/he_bounds_validation/lit_config.yaml) · [Reference spectrum, column `reference_Lz`](../../examples/closed_shell/frequency_he_10000.csv) |
| How limiting was the original parent? | [Full-grid frozen-space audit](runs/frequency_lit/he_bounds_pilot/frozen_he_audit.csv) · [Original 25-column fit and blind matrices](../../examples/closed_shell/frozen_he/fields.npz) |
| Which networks produced the data? | [Ground checkpoint and energy history](runs/he_standard_seed/ground/) · [Step-10,000 parent](runs/frequency_lit/he_10000/) · [Parent and both trained extensions](runs/frequency_lit/he_bounds_pilot/bounds_networks.npz) · [Frozen validation network](runs/frequency_lit/he_bounds_validation/bounds_networks.npz) |

The report's attachment is named `He_LIT_Bounds.zip`. Its independent
reference implementation can be recovered from the PDF with `pdfdetach`.
The searchable text preserves page order. The PDF preserves superscripts,
fractions and the layout of the equations.

## Reading the results

- **Development.** Seed 41963, $z$ polarization, half-width $0.003$ Ha,
  1,000 updates, 41 training nodes and 241 output frequencies from 0.750
  to 0.810 Ha. Each of the three spaces has two coefficient fits and five
  held-out groups. The training CSV contains each objective on its own
  scale, evaluated before the numbered update.
- **Independent validation.** Seed 41964, zero network updates, two new
  fits of 131,072 configurations and five new groups of 65,536. The
  validation CSV labels the single frozen space `parent`. It is the
  **29-column difference arm** selected during development. The full sweep
  covers 0.750 to 1.050 Ha.
- **Observables.** `harmonic_lit` estimates the LIT from the empirical
  bounds. `response_norm_squared` measures the computed response and
  `rho` is the directly evaluated relative equation residual. The full-grid
  summary takes the arithmetic mean across both fits and five groups at
  each frequency. Each per-fit external pass count requires every group to
  meet both the 1% residual and 2% response-norm error targets. At
  0.77975 Ha the independent mean harmonic estimate is 24.76, mean response
  norm squared is 3.15, mean residual is 0.649 and the reference is 19,713.43.
- **Sampling evidence.** Each `bounds_fields.npz` contains the
  ground-normalized QR factors of the joint weighted action and value fields
  in `[W,V]` order. They preserve all sample inner products for new coefficient
  fits. Walker coordinates and trajectories were not saved during these runs.
  Questions about individual configurations or chain autocorrelation require
  new sampling from the supplied checkpoints.

## Recompute the measurements on CPU

From the repository root, install the contributor package and run the
replay. It refits both data sets from their matrices, checks the archived
coefficients and metrics, computes the complex residual directly on each
held-out group, and checks the external pass counts against the reference.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
OPENBLAS_NUM_THREADS=1 python contrib/lit/benchmarks/he_bounds/replay.py
~~~

The expected output is 7,230 verified development measurements and 12,010
verified independent measurements. Every per-fit external pass count is zero.

## Reproduce sampling and training

The archived directory layout preserves the relative paths in the resolved
configurations. From the repository root with the environment activated,
the following runs the original pilot and refits its selected arm on new
chains. Outputs go into a fresh directory.

~~~bash
cd contrib/lit/benchmarks/he_bounds
out=$(mktemp -d)
jaqmc lit run --yml runs/frequency_lit/he_bounds_pilot/lit_config.yaml \
  "workflow.save_path=$out/pilot"
jaqmc lit run --yml runs/frequency_lit/he_bounds_validation/lit_config.yaml \
  "lit.bounds.parent_run=$out/pilot" "workflow.save_path=$out/validation"
python ../../examples/closed_shell/score_he_bounds.py "$out/validation"
~~~

The original calculation used one NVIDIA A100. The frozen ground energy is
−2.903701397180557 Ha, obtained from the last 1,000 energy records through
ground step 49,999. The archived ground configuration clears the original
cluster coordinator address for portability.

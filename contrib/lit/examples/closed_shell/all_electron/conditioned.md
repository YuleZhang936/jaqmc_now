# How the residual ion affects the LiH spectrum

At a bond length of 3.0 bohr, conditioning the ion on the active
coordinates moves the first axial maximum closer to the
[frozen-core CI control](../nes_molecules/lih_reference.csv). The
second maximum remains too high in energy. The independent residuals
rule out a precision claim for every run here.

![LiH peak shifts and held-out residual contributions](conditioned.png)

The spectra on the left use seed 3842. The bars on the right use the
two seed 8453 models without polarization, frozen before an additional
validation. Each bar shows a contribution to the squared relative
equation residual. The rightmost bin includes all minimum electron
separations above 0.4 bohr.

## What changed at fixed sample budget

The [earlier calculation](pairs.md) antisymmetrizes an active pair
against a frozen dication and a single electron against a frozen cation.
The [new correlations](../../../docs/index.md#coupling-the-residual-ion-to-the-active-electrons)
let the residual amplitudes depend on the active coordinates. The pair
network learns three mixing weights per neuron. The compact cation
features gain independent linear coefficients for electron separation
and, optionally, alignment with the electric field of the active electron.
The neutral, cation and dication checkpoints are unchanged. No excited
state, CI orbital, reference peak or line shift enters the solver.

All runs use 96 active pair units, 72 radial modes in each of two
angular channels, 100 Adam updates on 8,192 pilot points and 16 training
shifts. Two independent fits each use 131,072 points. Five fresh
groups of 65,536 give the measurements. Runs with the same seed share
configurations. Changing the seed changes both initialization and
quadrature. Each response uses 1,401 frequencies from 0.05 to 0.40 Ha
with Lorentz half-width 0.003 Ha. The spectra in the table are the
direct squared norms at unshifted grid points.

| Model | Seed | Columns | Peak 1 Ha / height | Peak 2 Ha / height | At 0.131 Ha | First residual | Relative L1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Baseline](results/lih_both.npz) | 3842 | 337 | 0.13575 / 89,968 | 0.22150 / 21,637 | 26,146 | 27.72 | 97.2% |
| [Condition pair](results/lih_cond.npz) | 3842 | 337 | 0.13550 / 90,315 | 0.22150 / 21,625 | 28,648 | 26.28 | 95.5% |
| [Condition pair, wider cation](results/lih_local.npz) | 3842 | 529 | 0.13525 / 90,279 | 0.22125 / 21,294 | 29,119 | 26.24 | 94.0% |
| [Condition both](results/lih_cross.npz) | 3842 | 433 | 0.13325 / 89,432 | 0.22075 / 21,667 | 57,120 | 20.64 | 80.1% |
| [Condition both](results/lih_repeat.npz) | 8453 | 433 | 0.13425 / 90,458 | 0.22100 / 20,504 | 40,205 | 35.63 | 87.9% |
| [Both and polarization](results/lih_polar.npz) | 3842 | 529 | 0.13300 / 89,193 | 0.22025 / 21,915 | 64,157 | 20.24 | 77.8% |
| [Both and polarization](results/lih_polar_repeat.npz) | 8453 | 529 | 0.13425 / 90,939 | 0.22075 / 20,502 | 41,036 | 29.57 | 88.1% |
| [Both and contact](results/lih_contact.npz) | 3842 | 433 | 0.13350 / 89,262 | 0.21850 / 17,774 | 53,646 | 23.79 | 81.4% |
| [Both and contact](results/lih_contact_repeat.npz) | 8453 | 433 | 0.13375 / 88,244 | 0.21950 / 20,121 | 47,999 | 24.63 | 87.3% |
| Frozen-core CI | | | 0.13100 / 103,192 | 0.21500 / 16,037 | 103,192 | | |

Peak numbers order local maxima of prominence at least 10. They do
not establish state identity. Column counts precede rank truncation.
Residuals are ratios to the source norm with target 0.01. Relative L1
is the sum of absolute differences divided by the sum of control values
on all 351 coincident frequencies. The finite CI calculation has basis
and frozen-core errors of its own.

The 529-column control allocates all 288 compact cation columns to
unconditioned features. The polarized model allocates 96 each to the
base, separation and alignment terms. The trained pair parameters agree
within $5\times10^{-13}$ and the held-out coordinate hashes match.
The two runs take 148 and 150 seconds on one A100, excluding checkpoint
training. The correlated features more than double the response at
0.131 Ha. They retain 438 directions after overlap truncation compared
with 394 for the wider control. This comparison fixes the starting
column count and sample budget. Effective rank and the random local
features differ. The repeated seed tests polarization against distance
conditioning alone. Its benefit for the full spectrum does not repeat.

## Why a better peak position still leaves a large residual

At the first peak of each polarized model a single fitted mode carries
99.9% of the projected norm. For that mode with coefficient vector
$v$, the five-group mean validation matrices $S=B^T B$, $T=B^T A B$
and $K=(AB)^T AB$ give the independent estimates

$$
 e=\frac{v^T T v}{v^T S v},\qquad
 \sigma^2=\frac{v^T K v}{v^T S v}-e^2,\qquad
 d^2=\frac{|v^T S e_1|^2}{v^T S v}.
$$

Here $A=H-E_0$ and the first column of $B$ is the source. The full
action enters the spread. These measurements never update the spectrum.

| Mode | Seed | Fitted energy Ha | Validation mean Ha | Spread Ha | Dipole squared |
|---|---:|---:|---:|---:|---:|
| Baseline | 3842 | 0.13569 | 0.13748 | 0.16748 | 0.8021 |
| Condition pair, wider cation | 3842 | 0.13536 | 0.13732 | 0.15822 | 0.8058 |
| Condition both | 3842 | 0.13326 | 0.13462 | 0.12506 | 0.7966 |
| Both and polarization | 3842 | 0.13288 | 0.13437 | 0.12278 | 0.7958 |
| Condition both | 8453 | 0.13436 | 0.13611 | 0.21510 | 0.8005 |
| Both and polarization | 8453 | 0.13431 | 0.13559 | 0.17802 | 0.8045 |

The shift accounts for most of the increase at 0.131 Ha. The dipole
strength barely moves. Both polarized modes have spreads above 40
half-widths. Even an arbitrary complex vector in the retained span,
optimized retrospectively on the mean validation metric with strength
within 2% of the first control peak at 0.131 Ha, has a relative residual
of at least 18.98 or 21.37 for the two seeds. These are sampled
constraints, with no guarantee for unsampled configurations.

## Does imposing an electron contact slope help?

The compact contact layer replaces scalar distances inside 0.5 bohr
and imposes one pair factor across the full ionic product. For the
second seed the initial five groups attributed 70.6% of the squared
residual to separations below 0.05 bohr, with just 0.027% of the norm.
The apparent improvement from 35.63 to 24.63 was sensitive to rare draws.

The [independent recheck](contact_check.npz) freezes both networks and
their complex coefficients at each original projected peak (0.13425
and 0.13375 Ha). It uses identical new coordinates for both models in
five groups of 65,536. Each draw has probability 1/4 of replacing one
uniformly selected electron. Its new isotropic displacement has an
exponential radius of rate 8 around a uniformly chosen nucleus or
another electron with equal probability. The density sums over all
choices after integrating out the replaced coordinate of the original
proposal. Both models share the same ground and source integrals.

| Measurement | Condition both | Both and contact |
|---|---:|---:|
| Norm at fitted peak | 90,850 | 88,658 |
| Relative residual | 25.59 | 27.96 |
| Contribution to squared residual below 0.025 bohr, electron pair | 152.21 | 2.07 |
| From 0.025 to 0.4 bohr, electron pair | 373.03 | 634.95 |
| Below 0.05 bohr, electron and nucleus | 239.38 | 405.59 |

The nuclear and pair regions overlap. They cannot be added. One group
accounts for over 95% of the corrected pair contribution below 0.05
bohr, so the precise partition remains uncertain. The reduction at
very short distances survives the recheck. The reduction of the total
residual does not. Both the finite-distance curvature and the nuclear
region matter for the next variational optimization.

## Reproduction

With the LIT package and Matplotlib installed, the archived checks run
from the repository root. The first command after setting the environment
reconstructs norms and residuals from the mean matrices, verifies the
available spatial partitions, and solves the constrained problems.

```bash
d=contrib/lit/examples/closed_shell/all_electron
export OPENBLAS_NUM_THREADS=6
python "$d/audit.py" --conditioned --feasibility
python "$d/audit.py" --feasibility lih_both
python "$d/plot_conditioned.py"
python "$d/contact_check.py" --output runs/contact_check.npz
```

The eight new response runs reuse the [checkpoints](checkpoints).
The [script](reproduce_conditioned.sh) includes the independent
recheck and writes it under the supplied run directory. Collection
overwrites the eight compact results. The earliest two runs predate
the spatial partitions. Their full grid and matrix checks are available.

```bash
bash "$d/reproduce_conditioned.sh" runs/conditioned
python "$d/audit.py" --conditioned --collect runs/conditioned --feasibility
```

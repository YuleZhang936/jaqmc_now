# Bound electronic excitations

The experimental package computes discrete transition energies and oscillator
strengths. The atomic solver selects a small block near a total energy and
can optimize its nonlinear parameters. A Cartesian NES workflow trains
all-electron singlets and evaluates their transition moments on fresh chains.
An independent evaluator reads previously trained two-stream NES checkpoints.

The [research proposal in Chinese](ionic-channels.md) describes a planned
test of shared ionic wavefunctions against these baselines.

```{toctree}
:hidden:

ionic-channels
```

## Run a helium window

Run these commands from the repository root with Python 3.12 or newer.

```bash
uv sync --locked --group test --package jaqmc-contrib-excited
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=3
python contrib/excited/examples/window.py runs/excited/he --shift=-2.011
python contrib/excited/examples/control.py runs/excited/check --shift=-2.011
python contrib/excited/examples/score_atomic.py --first-n 6 runs/excited/he/seed-*.npz
python contrib/excited/examples/score_atomic.py --first-n 2 runs/excited/check/ordered.npz
python contrib/excited/examples/score_atomic.py --first-n 6 runs/excited/check/radial.npz
```

The shift is a total energy in Ha. The window run starts a random three-column
block without any lower excited states. Each output includes the hidden
parameters, readout weights, grid orders, energies, both gauges and residuals.
The separate control computes seven ordered roots and checks their squared
overlaps with the three selected states. Confirm that the columns match
consecutive states before assigning a first principal quantum number to the
scorer. The scorer alone reads reference data. Empty cells mean that the
reference table has no entry.

## What the calculation represents

For nuclear charge $Z$, let $r=|x_1|$, $s=|x_2|$ and $u=|x_1-x_2|$.
The initial hidden layer has 96 randomly initialized units

$$
F_j(r,s,u)=e^{-a_jr-b_js}\tanh(w_j\cdot(r,s,u)+c_j).
$$

The scalar ground-state features are $F_j(r,s,u)+F_j(s,r,u)$. The vector
features are $x_1 F_j(r,s,u)+x_2 F_j(s,r,u)$. The latter have odd parity and
$L=1$. The calculation retains the $z$ component. Symmetric spatial functions
combine with the singlet spin function. The vector bank also includes the
real and imaginary parts of 20 damped radial oscillations with an inner
$e^{-Zs}$ envelope. The initial solve optimizes the linear readouts. There is
no GTO basis or HF pretraining. The physical design of the radial features
and the integration rule assume a two-electron atom.

The integrator averages over rotations and integrates three perimetric
coordinates on the exchange wedge. A finer grid recomputes the action of the
nonrelativistic, infinite-nuclear-mass Hamiltonian on the fixed functions.
The two quadratures are deterministic, so the drift measures grid sensitivity
and is not a statistical confidence interval. Grid convergence must be checked.
For example, order 16 gave a spurious helium ground energy around -2.958 Ha
on the fit grid. The default fit and validation orders are 30 and 36.

The solver normalizes the diagonal of the overlap and removes directions
below a relative metric threshold of $10^{-9}$. In the whitened space it
factors $H-\sigma I$ once. Each iteration solves for the current block,
orthonormalizes the columns and diagonalizes only their projected matrix.
The shift must avoid exact eigenvalues. Roots on either side can be selected.
Projected convergence only establishes accuracy within the retained space.
For each state the validation uses the full action to evaluate
$\|(H-E)\psi\|/\|\psi\|$. The initial readout solve uses only the overlap and
Hamiltonian matrices.

A block of three states still requires the overlap and Hamiltonian of all
136 excited features. Dense factorization costs scale cubically with feature
count. These results establish neither a speedup over NES at equal precision
nor polynomial cost at fixed accuracy as electron count grows. The atomic solver uses
deterministic integration throughout. The Cartesian NES runs below use
Monte Carlo training.

For a singlet S ground state and one P multiplet, the reported oscillator
strengths include all three magnetic substates. With normalized states the
length form is $2\Delta E|\langle S|z_1+z_2|P_z\rangle|^2$. The velocity form
is $2|\langle S|\partial_{z_1}+\partial_{z_2}|P_z\rangle|^2/\Delta E$.
The independent exponential control in `atomic.py` uses pair-specific
Gauss–Laguerre moments to evaluate matrix elements in a different trial space.

## Helium development results

The table gives three-seed means from seeds 12, 13 and 14. Reference energies
and absorption oscillator strengths come from
[Wiese and Fuhr, Table 14](https://www.nist.gov/system/files/documents/srd/jpcrd382009565p.pdf#page=49).
Energy differences include physical effects absent from the model. The
calculations use 219474.63137 inverse centimetres per hartree. The target
region and model were developed on helium, so these are development data.

| Final state | Gap (Ha) | Mean offset (mHa) | Length | Velocity | Reference | Worst absolute relative length error |
|---|---:|---:|---:|---:|---:|---:|
| 1s6p | 0.88988488 | +0.147 | 0.00859560 | 0.00862500 | 0.0086306 | 0.635% |
| 1s7p | 0.89354948 | +0.147 | 0.00538580 | 0.00540392 | 0.0054073 | 0.639% |
| 1s8p | 0.89592963 | +0.148 | 0.00359673 | 0.00360862 | 0.0036108 | 0.636% |

Each seed took 61–65 seconds on the same four-core CPU allocation. Excited
residuals were 0.55–1.11 mHa, while ground residuals were 22.7–32.4 mHa.
The largest absolute change in energy between grids was 0.00286 mHa.
The small energy errors therefore do not certify the ground wavefunction.
Per-seed measurements are in {ghsrc}`contrib/excited/benchmarks/he_window.csv`.

The separate seed-12 control used orders 36 and 42. Squared overlaps with
ordered P roots 5, 6 and 7 were within $4\times 10^{-14}$ of unity. Their
gaps agreed to within $5\times10^{-15}$ Ha in the same trial space. All
seven ordered transitions are in {ghsrc}`contrib/excited/benchmarks/he_ordered.csv`.
The ablations keep the same ground state. With only the 40 radial columns,
the high-state gap errors were 0.171–0.200 mHa, while length strengths were
1.710–1.922% low. The 96 gated units alone gave the three nearest gaps
0.77988, 0.85306 and 0.92047 Ha, missing the requested cluster.

## Optimize the three selected states jointly

```bash
python contrib/excited/examples/refine_window.py runs/excited/refined runs/excited/he/seed-*.npz
python contrib/excited/examples/check_nodes.py runs/excited/refined/seed-*.npz
python contrib/excited/examples/score_atomic.py --first-n 6 runs/excited/refined/seed-*.npz
```

Refinement loads the initial features and readouts. It recomputes the
initial Rayleigh quotients $E_i$ on the order-30 grid. The scalar network and
the three-column polar network then adapt independently. For an initial
column $u_i^0$ the objective is

$$
\sum_i \left(
\|(H-E_i)u_i\|_C^2 +
\lambda^2 |\langle u_i^0,u_i-u_i^0\rangle_C|^2
\right),\qquad \lambda = 1\ \mathrm{Ha}.
$$

The overlap term penalizes a change in normalization along each initial
column. The fitting region $C$ keeps $Zr<44$ and $Zs<18$ on the order-16
grid. The damped oscillations and their coefficients remain fixed during
these steps. Each of 20 damped Gauss–Newton updates samples a direction
in the six parameters of each tanh unit, evaluates its complex-step
derivative and solves for 96 step amplitudes shared across the block.
Backtracking requires a decrease of the joint objective. Final rotation
uses the full order-30 grid and only the three optimized columns. Order 36
measures the normalized physical residual on the entire integration domain.

For seeds 12, 13 and 14 the nonlinear stage added 115–132 seconds per seed
on four CPU cores. The same three states were used throughout. The reported
means and worst deviations use all nine final measurements in
{ghsrc}`contrib/excited/benchmarks/he_refined.csv`.

| Final state | Gap (Ha) | Length | Velocity | Worst absolute relative length error |
|---|---:|---:|---:|---:|
| 1s6p | 0.88988496 | 0.00861328 | 0.00863325 | 0.336% |
| 1s7p | 0.89354956 | 0.00538616 | 0.00539957 | 0.506% |
| 1s8p | 0.89592972 | 0.00360283 | 0.00361061 | 0.287% |

All gaps are within 0.150 mHa of the tabulated values. The worst relative
velocity error is 0.308%. Excited residuals are 0.411–0.863 mHa. All nine
decreased from their initial values. The ground residual still ranges from
22.2 to 31.7 mHa. The empirical agreement of these transitions gives
no general error bound on intensities. A further check froze
the refined readouts and both hidden layers and recomputed all nine
transitions on an order-42 grid. Relative to order 36, the largest gap
change was 0.000202 mHa and the largest absolute change in either
oscillator strength was $2.03\times10^{-9}$ or less.

The node diagnostic integrates the second electron against the ionic
$1s$ function with the first electron on the polar axis. This uses no lower
excited states. Counting sign changes for amplitudes above several fractions
of each radial maximum distinguishes large lobes from tiny oscillations in
the tail. The projected nodes are supporting evidence for state identity.
The counts in {ghsrc}`contrib/excited/benchmarks/he_nodes.csv` are 4, 5 and 6
for all three seeds at relative thresholds $10^{-4}$ and $10^{-2}$.
Counting every sign change includes extra tail zeros. This diagnostic
cannot prove identity in general interacting systems.

## Transfer to the two-electron lithium ion

```bash
python contrib/excited/examples/control.py runs/excited/li --charge 3 --shift=-4.544
python contrib/excited/examples/score_atomic.py --first-n 2 runs/excited/li/ordered.npz
```

The shift follows the one-electron threshold with a binding offset scaled
by the square of the residual charge, $-Z^2/2-0.011(Z-1)^2$ Ha. The run
uses seed 12, the same network initialization rule and orders 36 and 42.
The selected states again match ordered P roots 5–7. Relative to
[Wiese and Fuhr, Table 24](https://www.nist.gov/system/files/documents/srd/jpcrd382009565p.pdf#page=136),
the 6p and 7p gaps differ by +0.648 and +0.887 mHa. The length strengths
differ by +0.431% and +0.554%. The table ends at 7p for this series.
The 8p result has no reference comparison here. In the separate ordered
calculation the 4p length strength is 1.153% low, outside the 1% target.
The ground residual is 80.2 mHa. See
{ghsrc}`contrib/excited/benchmarks/li_ion_ordered.csv` for all rows.
This is a single-seed test within the same electron count and symmetry.

## Measure a frozen NES checkpoint

```bash
python contrib/excited/examples/measure_nes.py path/to/nes_network.npz runs/excited/nes.npz --power 19 --groups 12 --batch 4096
```

The reader expects the shared two-stream format with atom coordinates,
charges, spin populations, architecture dimensions, spin penalty and named
orbital weights. It applies the physical Coulomb Hamiltonian, omitting the
spin penalty used for training. The product sampling density mixes normalized
Slater densities centered on each nucleus. The default seed is 7612. Half the
independently scrambled Sobol grids give the Ritz vectors. The other half
give the final Rayleigh quotients, residuals, overlap defects and transition
moments. The estimator uses all Cartesian components. When comparing with
a multiplet strength, sum the components across the corresponding final
states. No broadening or frequency-domain fit enters this measurement.

Four frozen ten-state checkpoints were measured on one A100 in about five
minutes. They were trained with a spin penalty of 1 Ha. For He, the gap
column averages the three components at eigenvalue positions 3–5 including
the ground state. For the molecules it reports the first excited Ritz state,
without assigning a symmetry label. The two helium runs have different
walker budgets as well as different lengths.

| Checkpoint | Samples per grid, 12 grids | Gap (Ha) | Length | Velocity |
|---|---:|---:|---:|---:|
| He 30k | 131072 | 0.786381 | 0.246077 | 0.234677 |
| He 50k | 524288 | 0.780584 | 0.286944 | 0.287374 |
| H2 at 1.4 bohr | 131072 | 0.472262 | 0.300965 | 0.285980 |
| LiH at 3.0 bohr | 262144 | 0.147147 | 0.091649 | 0.136035 |

For He 50k the mean gap is 0.836 mHa above the tabulation and the length
strength is 3.87% high. The LiH first gap has about 6.3 mHa standard error
across validation grids with the fitted vectors fixed, and the two gauges
differ substantially. Neither molecule has passed an accuracy benchmark.
These are measurements of pre-existing networks. The three-state interior
solver has only been exercised on two-electron atoms and ions.


## Train Cartesian singlets

The following commands reproduce the matched Be controls with a pair slope
of 0.36. Each block has its own training directory. Omitting
`--pair-slope` selects the corrected slope of 0.5.

```bash
d=runs/excited/be
scripts=contrib/excited/examples
python "$scripts/train_pairs.py" "$d/s" --nucleus 4 0 0 0 --sector s --states 1 --batch 256 --steps 2000 --seed 6621 --pair-slope 0.36
python "$scripts/train_pairs.py" "$d/p" --nucleus 4 0 0 0 --sector p --states 2 --batch 256 --steps 2000 --seed 6621 --pair-slope 0.36
python "$scripts/train_pairs.py" "$d/all" --nucleus 4 0 0 0 --sector all --states 4 --batch 256 --steps 2000 --seed 6621 --pair-slope 0.36
python "$scripts/evaluate_pairs.py" "$d/p" "$d/split.npz" --ground "$d/s" --batch 1024 --seed 7954
python "$scripts/evaluate_pairs.py" "$d/all" "$d/all.npz" --batch 1024 --seed 7955
```

He uses `--nucleus 2 0 0 0`. Molecular hydrogen uses
`--nucleus 1 0 0 -0.7 --nucleus 1 0 0 0.7`, in bohr. Both use 3000 steps,
five unrestricted states and one scalar plus two polar states in the split
calculation. Both use the default pair slope. The default electron count is the total nuclear charge.
The model accepts an even electron count and a closed-shell spin partition.

The neural network produces symmetric pair functions. For the fixed spin
assignment, each column is the coefficient of $t$ in
$\det(G_{\rm core}+tG_{\rm active})$. For two electrons this reduces to the
active pair. Scalar features depend on distances, dot products and
permutation-invariant contractions of the nuclear environments. The polar
readout includes one electron coordinate along the selected axis. Equivalent
nuclei share screening parameters. At two-electron coalescence the learned
distance features have zero slope and the explicit correlation factor gives
a logarithmic slope of $1/2$ away from nodes. The same spin-independent correlation factor
preserves singlet symmetry in larger systems. Its default slope targets
opposite-spin coalescences. It does not impose the distinct like-spin cusp.

For one ensemble, let $M_{ij}=\psi_j(X_i)$ and $K_{ij}=H\psi_j(X_i)$.
The JaQMC VMC stage samples $|\det M|^2$ and minimizes
$\operatorname{tr}(M^{-1}K)$ using stochastic reconfiguration. The radial
Metropolis moves include the reverse proposal density. The `all` control
has Cartesian features and the same spin constraint. An atomic `p` block
has $L=1$ and a single polarization. With two identical nuclei on the
$z$ axis the same block has $\Sigma_u^+$ symmetry. The split measurement
requires reflection symmetry along this axis. General unsymmetrical
molecules can use the unrestricted control. Neither training rule
selects an interior state within a common symmetry sector.

### Independent estimates

Each evaluation starts from the final checkpoints. Pilot chains whiten the
state amplitudes within each sector. Twelve independent groups of 1024
chains each discard 360 proposals and retain 32 draws separated by 12
proposals. Sampling uses the sum of squared amplitudes, including the
three Cartesian orientations for split atomic blocks. Parity-forbidden
matrix elements vanish analytically. The first six groups determine Ritz
vectors. The second six measure the fixed vectors, their full Coulomb
residuals, and oscillator strengths in length and velocity forms.
Separate delete-one-group jackknives estimate fit and measurement errors.
The combined standard error is their quadrature sum. It excludes training
variability, incomplete chain equilibration and model error.

For He a separate calculation eliminates chain sampling by integrating the
same frozen Cartesian networks on two perimetric grids. For molecular
hydrogen an independent two-electron singlet CI control uses six basis
choices to assess reference sensitivity. Its orbitals and energies have
no role in network training, state selection or evaluation.

```bash
python contrib/excited/examples/check_pairs.py runs/excited/he-pairs/s runs/excited/he-pairs/p runs/excited/he-grid.npz
python contrib/excited/examples/h2_control.py
```

The last two rows of {ghsrc}`contrib/excited/benchmarks/h2_control.csv` use
aug-cc-pVQZ with one and two additional diffuse shells of each of s, p and
d symmetry. Between these two calculations the second gap moves by
0.132 mHa and its strength changes by about 2.4%. The last row is a
finite-basis diagnostic. It cannot certify 1% accuracy on that line.

### Cartesian development results

The table in {ghsrc}`contrib/excited/benchmarks/paired.csv` contains all roots
for the Cartesian runs, including the unrestricted controls. He uses
deterministic checks of the frozen networks with orders 24 and 30 in the
summary below. The raw table also includes the independent Monte Carlo
estimates. Be uses [Fuhr and Wiese, Table 3](https://www.nist.gov/system/files/documents/srd/jpcrd392010013101-4.pdf#page=6).
Both Be strengths have grade A, with estimated uncertainty below 3%.
The comparisons for molecular hydrogen use the last CI row above.

| System and transition | Seed | Gap (Ha) | Offset (mHa) | Length | Velocity | Relative length offset |
|---|---:|---:|---:|---:|---:|---:|
| He 1s2p | 6621 | 0.779885 | +0.137 | 0.27980 | 0.27865 | +1.29% |
| He 1s2p | 9741 | 0.779883 | +0.135 | 0.27687 | 0.27533 | +0.23% |
| He 1s3p | 6621 | 0.848579 | +0.147 | 0.07456 | 0.07444 | +1.49% |
| He 1s3p | 9741 | 0.848582 | +0.149 | 0.07527 | 0.07594 | +2.47% |
| Be 2s2p | 6621 | 0.193831 | −0.111 | 1.35989 | 1.46792 | −1.46% |
| Be 2s3p candidate | 6621 | 0.278138 | +3.904 | 0.01223 | 0.01391 | +36.17% |
| H2 first polar | 6621 | 0.468805 | +0.457 | 0.32325 | 0.30194 | +7.36% |
| H2 first polar | 9741 | 0.469214 | +0.866 | 0.32768 | 0.30286 | +8.83% |
| H2 second polar | 6621 | 0.546238 | +0.874 | 0.04741 | 0.05657 | −17.68% |
| H2 second polar | 9741 | 0.546620 | +1.255 | 0.04421 | 0.05644 | −23.23% |

The Be split calculation with slope 0.36 takes 416 seconds including
evaluation on eight CPU cores. Its unrestricted four-state control takes 265 seconds and has
a first gap of 0.24420 Ha, missing the low singlet P manifold. At this slope the two
split Be gaps have standard errors of 0.469 and 3.770 mHa. The second
excited residual is 1.10 Ha with 0.83 Ha standard error. The weak length
strength has fit and validation errors 0.00153 and 0.00067. This is a
failure of the four-electron calculation. A preliminary model with different
pair features measured a second gap of 0.27354(53) Ha and a strength of
0.01016(100). The change in architecture has not produced a consistent
four-electron improvement.

### Short-distance diagnostic

```bash
python "$scripts/inspect_group.py" "$d/p" "$d/split.npz" --ground "$d/s" --root 2 --group 7
```

For the 0.36 run, replaying the first validation group recovers the
integrated squared residual before identifying its dominant configuration.
Draw 31 of walker 179 (both zero-based) accounts for 99.17% of the group
sum for the second excited state. Opposite-spin electrons 0 and 2 are
0.00096733 bohr apart. Omitting this group changes the gap from 0.27814
to 0.27447 Ha and the length strength from 0.01223 to 0.01250. All
reported estimates retain the entire group.

With a smooth singlet pair amplitude and logarithmic slope $a$, the
leading local energy term near an unlike-spin coalescence is
$(1-2a)/r_{ij}$. Holding the other electrons and the pair midpoint fixed
and taking $r_{ij}$ down to $10^{-6}$ bohr gave a scaled local energy
of 0.27998. Changing only $a$ to 0.5 yielded $-0.000020$ on the same
configuration. This addresses one singularity and leaves wavefunction
and integration errors to be measured separately.

Repeating the two split Be trainings at the default slope 0.5 with the
same seeds, training budget and all validation groups gives the following
measurements. Change the training directory before running this comparison.

| Be transition | Gap (Ha) | Offset ± sampling SE (mHa) | Length ± sampling SE | Velocity | Excited residual (Ha) |
|---|---:|---:|---:|---:|---:|
| 2s2p | 0.194567 | +0.625 ± 0.464 | 1.3919 ± 0.0087 | 1.4958 | 0.172 |
| 2s3p candidate | 0.275018 | +0.784 ± 0.772 | 0.00933 ± 0.00093 | 0.01273 | 0.129 |

The corrected ground residual is 0.120 Ha. Training used eight CPU cores
for 78 seconds for the ground state and 166 seconds for the polar block.
Measurement took 101 seconds on ten cores. Only one corrected training seed
was run. Neither gap has a confidence interval contained within the target
band and the weak strength has a 10% relative sampling error.

### Comparing the controls

The split He and H2 runs took 170–222 seconds per system and seed on six
CPU cores, including chain evaluation. The first unrestricted H2 gap is
0.46922 Ha with strength 0.30168. The split H2 states give different
length and velocity results across both seeds. Choosing the better gauge
after comparing to the reference would obscure this problem. The He
unrestricted control places three bright states at 0.78000, 0.78011 and
0.78360 Ha. Their strengths sum to 0.27532, close to the reference, while
the spurious splitting exceeds 3.5 mHa.

The controls use equal step and walker counts per block. They have different
replica counts, readout dimensions and total work. There is no equal-cost
speedup claim. The archived two-stream checkpoints and the newly trained
spin-adapted controls also differ in architecture and optimization budget.
No high-state transfer to four-electron systems or molecules has yet been
established.


### Locating the molecular gauge discrepancy

```bash
d=runs/excited/h2
python contrib/excited/examples/gauge_terms.py "$d/s" "$d/p" "$d/split.npz"
```

For the longitudinal dipole $D$ and residuals $r_i=(H-E_i)\psi_i$, the
commutator $[D,H]=\sum_i \partial_{z_i}$ gives

$$
\langle 0|[D,H]|j\rangle-\Delta E_j\langle 0|D|j\rangle
=\langle 0|D|r_j\rangle-\langle r_0|D|j\rangle .
$$

The entries below are signed percentages of $\Delta E_j\langle 0|D|j\rangle$.
They compare transition amplitudes before squaring. The two sides of the
identity agree in the integration limit. Their sample means need not agree
exactly on finite chains.

| H2 transition | Seed | Observed difference ± conditional SE | Excited term | Ground term |
|---|---:|---:|---:|---:|
| First | 6621 | −3.35 ± 0.96 | −0.064 | −3.25 |
| First | 9741 | −3.86 ± 1.19 | −0.017 | −3.28 |
| Second | 6621 | +9.24 ± 1.17 | −0.046 | +9.52 |
| Second | 9741 | +12.99 ± 1.43 | +0.280 | +13.82 |

The conditional errors hold Ritz vectors, energies and denominator fixed.
The ground-state term dominates the gauge discrepancy for both seeds. A
direct test would keep the polar functions frozen, improve the scalar
network and measure the change on independent chains. The identity alone
cannot determine absolute errors relative to the exact transition.

For this control, `Mixture(block, ground, scalar_factor=factor)` applies a
differentiable scalar function of electron coordinates to the separate
ground state. The factor must preserve the exchange and spatial symmetries
of that state. Both sampling and measurement use the product, including
the gradient and Laplacian terms from differentiating the factor. The
tabulated baselines use the original ground state without a multiplier.

# Frequency-shared molecular NQS–LIT

A dipole response calculation takes the trained ground-state FermiNet
checkpoint, nuclear geometry and a frequency interval in Hartree.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/ground workflow.save_path=runs/lit
```

The default `lit.method=frequency_galerkin` implements the two stages of
*从实时神经 Galerkin 到频域 LIT*. The input supplies a signed real FermiNet,
its all-electron molecular Hamiltonian and the frozen energy offset $E_0$.
`lit.axes=z` trains and evaluates the $z$ dipole. Several axes train
independent physical sources using the same networks and pole positions.
For example, `lit.axes=xyz` averages their three normalized squared residuals.

## Two-sided variational bounds

The He development experiment starts from the 24 frozen networks of the
10,000-step frequency run and the centered $z$-dipole source. It fits two
extensions using identical initial networks, electron configurations and
Adam budgets.

~~~bash
jaqmc lit run --yml contrib/lit/examples/closed_shell/he_bounds.yml \
  workflow.save_path=runs/frequency_lit/he_bounds_pilot
~~~

For a single real polarization, `lit.method=variational_bounds` takes
the source as its first basis column. Write $V$ for the importance-weighted
basis values, $W$ for the corresponding $(H-E_0)B$ values, $s=V_{:0}$
and $T=W-\omega V$. Both fields are normalized by the sampled ground norm
for spectral measurements. A thin QR of $[W,V]$ preserves their inner
products. At each frequency a column-scaled, pivoted QR solves

$$
\min_{a,b}\left\|
\begin{pmatrix}T\\ \eta V\end{pmatrix}
\begin{pmatrix}a&b\end{pmatrix} -
\begin{pmatrix}s&0\\0&s\end{pmatrix}
\right\|_F^2.
$$

The two columns give the real and imaginary parts of the trial response.
The functionals evaluated with those coefficients are

$$
U=\|Va\|^2+\|s-Ta\|^2/\eta^2,\qquad
D=2s^T Vb/\eta-\|Tb\|^2/\eta^2-\|Vb\|^2.
$$

With exact inner products, $D\le L\le U$ for the fixed ground state,
source and energy offset. For $0<D\le U$, the harmonic estimate
$2UD/(U+D)$ has worst-case relative error $(U-D)/(U+D)$. The separate
response norm $L_X=\|Va\|^2+\|Vb\|^2$ measures the computed wavefunction.
Finite Monte Carlo pools give empirical functionals. An invalid interval
retains both raw values and yields NaN for its harmonic estimate, relative
width and log ratio.

### Learning new space directions

Each arm adds `lit.bounds.heads` independent FermiNets to the parent.
The difference arm minimizes the weighted mean of
$\eta^2(U-D)/\|s\|^2$. The log-ratio arm minimizes the weighted mean of
$\log(U/D)$. Every update refits both coefficients at every Simpson node.
The analytic gradient through $V,W$ holds the stationary coefficients,
importance weights and source fixed. Backpropagation updates the new
networks. Their gains remain fixed while sampling norms are refreshed
every 100 updates. The two arms share a sampling density containing
the source, the parent networks and both sets of new networks.

The example runs 1,000 updates with four new networks per arm,
$\eta=0.003$ Ha, 41 training nodes and 241 output points over
$0.750$ to $0.810$ Ha. `lit.omega` selects the output grid. The training
grid spans its endpoints with Simpson spacing at most $\eta/2$.
`lit.frequency` supplies the chain, batch, calibration, refit and
held-out sample counts. The He preset draws 4,096 configurations per update,
131,072 for each coefficient fit and 65,536 in each of five held-out groups.
Each run writes to a fresh output directory. An empty `lit.bounds.parent_run` starts a new
system from its dipole source. A previous bounds run supplies its
preferred space for a subsequent round. If neither extension qualified,
the frozen parent is retained. Setting `lit.bounds.parent_arm` to
`difference` or `log_ratio` selects an arm explicitly. The ground checkpoint, energy, width and polarization
must agree with the parent.

### Measurements and decisions

`bounds_networks.npz` saves the raw networks, column gains, sampling
norms and source center. `bounds_fields.npz` stores ground-normalized
$[W,V]$ factors for two independent coefficient fits and the shared
held-out groups. `lit_spectrum.npz` contains the training loss history,
quadrature, coefficients and per-group measurements. Spectral arrays are
indexed by **space, fit, group, frequency**. `bounds_development.csv`
has one row per combination. In addition to the functionals and $L_X$,
the tables record the directly evaluated relative strong residual and
the minimum action $\min_c\|(W-(\omega+i\eta)V)c\|/\|Vc\|$ on each group.

For each pool, `gap_mismatch` is the directly measured $\rho^2$ minus
$\eta^2(U-D)/\|s\|^2$. `skew_correction` evaluates the same difference
independently from the empirical antisymmetric part of $W^T V$.
The per-fit mean log ratio and mean squared residual include all output
points and groups. An extension qualifies when both means decrease
on both fits and the window minimum of the group-median action decreases.
If both qualify, the log-ratio arm must also outperform the difference arm
by more than one paired group standard deviation on both metrics and fits.
`paired_difference_mean` and `paired_difference_sd` report the difference
arm minus the log-ratio arm for each fit, in the order mean log ratio,
mean squared residual. `preferred_arm` records the decision, including `none`.

After selecting a space, a zero-update run draws two new fits and fresh
validation groups for its frozen coefficients. For example, the following
evaluates the difference arm over the original full He grid.

~~~bash
jaqmc lit run --yml contrib/lit/examples/closed_shell/he_bounds.yml \
  lit.bounds.parent_run=runs/frequency_lit/he_bounds_pilot \
  lit.bounds.parent_arm=difference lit.bounds.steps=0 \
  lit.omega.maximum=1.050 lit.omega.points=1201 workflow.seed=41964 \
  workflow.save_path=runs/frequency_lit/he_bounds_validation
~~~

`bounds_validation.csv` records these independent measurements.
`group_internal_pass` tests $\rho\le 0.01$ and a valid interval of
relative half-width at most 0.02 in each row. External accuracy requires
a separate comparison of $L_X$ with a same-width reference at each point.
The He scoring script writes `he_bounds_scores.csv`. A frequency passes its
external test when every group has both $\rho\le 0.01$ and
$|L_X/L_{\rm ref}-1|\le 0.02$ for that fit.

~~~bash
python contrib/lit/examples/closed_shell/score_he_bounds.py runs/frequency_lit/he_bounds_validation
~~~

## Joint learning across the frequency band

Write $A=H-E_0$, $\zeta=\omega+i\eta$, and let $B$ contain the frozen
centered dipole sources followed by $M$ trainable real functions. Each
function has its own full FermiNet parameters. Initialization copies the
ground network, resets one orbital column in every determinant, and scales
that column's decay rate by a factor ranging from 1 to $1/128$ across
functions. The number of determinants follows the ground checkpoint. The
four molecular examples have 16. Independent guide samples estimate the
dipole center, source norms, and initial function rescalings.

Let $E$ select the source columns. During training the complex coefficients
are constrained over the whole band by

$$
C_\theta(\zeta)=-E/\zeta+
\sum_{k=1}^{K}\gamma_k\frac{\lambda_k}{\zeta(\lambda_k-\zeta)}.
$$

$\lambda_k$ and $\gamma_k$ are real and trainable, including the source
rows of $\gamma_k$. The initial centers cover the target band. Each
independent FermiNet sees the loss at every Simpson frequency. Per
configuration the code computes $B$ and $AB$ once and combines them with
all frequencies. It minimizes the mean over sources of the band-integrated
squared strong residual divided by that source's squared norm. The
Hamiltonian differentiates every electron coordinate and retains the
action on the approximate ground state in the source term.

The default uses 24 functions, 128 frequency terms, 64 persistent chains
and 4,096 configurations per update. The actual importance density is
proportional to the sum of the squared source and network amplitudes
divided by their estimated squared norms. New draws are taken for each
update. The norms are refreshed at development checks. The full-support
guide supplies independent Metropolis proposals and initial calibration.
Initial Adam rates for the networks, mixing matrices and pole positions are
$10^{-4}$, $2\times10^{-3}$ and $10^{-3}$ Ha. They decay with a cosine
schedule to one thousandth of their initial values over 10,000 updates.
All stages use the requested width. At $\eta=0.003$ Ha the standard He band
uses 201 Simpson nodes and 1,201 output frequencies.

A new development pool evaluates the worst relative residual over all
output points and requested axes every 500 updates. Step zero is eligible.
`frequency_best.npz` saves all network copies, gains, source centers,
mixing matrices, frequencies, and the basis scales for the selected step.
`lit.frequency.steps=500` runs one monitoring interval at the initial portion
of the standard schedule. `lit.frequency.schedule_steps` controls the decay
horizon separately.

## Frozen-space projection and independent validation

Two fresh samples of 131,072 configurations each independently estimate
the overlap $S$, the symmetrized Hamiltonian $h$, and $d=B^\dagger\Phi$.
The code retains the physical source span and removes numerical redundancy
in the neural complement. Each fit diagonalizes one projected pencil. At
each output frequency it solves $(h-\zeta S)C=d$ through that decomposition.
The two fits use the same selected spatial functions. These final
coefficients are independent of the training mixing matrices and poles.
`fit_pole_norm` and `refit_pole_norm` store Eq. (12) evaluated with each
fitted overlap. Blind norms independently integrate the same responses.

Five fresh groups of 65,536 configurations measure the norm spectrum
$L=\|BC\|^2$ and relative residual
$\rho=\|(A-\zeta)BC-\Phi\|/\|\Phi\|$. Thin QR factors on weighted fields
permit direct norm and residual measurements at all output frequencies.
All matrices and spectra use the measured ground norm and omit the
$\eta/\pi$ factor. `stage_norm`, `stage_residual` and their `_se` arrays
have axes (stage, frequency, selected dipole). The stages are the
trained rational coefficients, first projected fit, and second projected
fit. The archive includes per-group measurements, both projected pole sets
and corresponding dipole amplitudes, and the second fit's norm
contributions at electron distances beyond 5, 15 and 40 bohr from the
nearest nucleus. `signed_lit` is the compatibility name for the second
fit's norm spectrum in this method.

For each source, $\delta=\rho\|\Phi\|/\eta$ bounds the response-amplitude
error. The internal check uses $2\sqrt L\,\delta+\delta^2$ as a sufficient
error bound at 2% relative accuracy and also tests $\rho\le0.01$.
`protocol_passed` records this internal test for both projected refits at
the full validation budget, requiring the pooled estimate and each blind
group to pass. External same-width comparisons are made after
the calculation. Refits, independent groups, and radial shell contributions
provide separate checks on matrix sensitivity, sampling scatter, and diffuse
tails. Group errors are conditional on the selected networks and coefficients.

## Controlled frequency experiments

The diagnostics take a completed frequency run, including its selected checkpoint,
spectrum and resolved configuration. They keep the original ground state, dipole
center, half-width and output grid. A fresh sampling seed controls the experiment.

~~~bash
jaqmc lit diagnose collect runs/frequency_lit/he_10000 runs/frequency_lit/he_diagnosis
jaqmc lit diagnose solve runs/frequency_lit/he_diagnosis
jaqmc lit diagnose enrich runs/frequency_lit/he_10000 runs/frequency_lit/he_enrich
~~~

`collect` uses four independent fits at each of the original and quadrupled fit
budgets. Each fit starts fresh chains. The original number and size of blind
groups are drawn separately. The thin QR factors of the weighted $[AB,B]$
and ground norms in `fields.npz` suffice to refit every frequency on a CPU.
Four further draws per chain layout estimate pairwise gradient cosines for the
networks, residues and poles. The controls use four times as many chains,
first at fixed total configurations when the original draws are divisible by
four, then at fixed draws per chain. `--gradients 0` skips this probe.

`solve` fits the original trained coefficients, real residues at fixed poles,
independent complex minimum-residual coefficients per frequency, and the
Galerkin projection. Only the two residual-minimizing refits solve a new
least-squares problem. The real frequency features are whitened at the original
Simpson nodes. The fit retains the previously trained residues in directions
below the numerical singular-value threshold of $10^{-11}$ relative to the
largest. `comparison.npz` stores norms and squared relative residuals with
axes (sample budget, fit replicate, blind group, method, frequency, dipole).
The independent widths of the fitted eigenmodes use
$\|(A-\epsilon_j)u_j\|/\|u_j\|$. Variation across fits measures matrix
sensitivity. Variation across blind groups measures integration uncertainty at
fixed coefficients. External reference spectra enter the scoring after fitting.

`enrich` starts two arms with the same added FermiNets (four by default) and
freezes the parent networks, their residues and their pole positions. Both arms
use the same 500 updates, configurations, normalization and initial network
learning rate. The ordinary arm learns the added networks and residue rows
against the band loss. The guided arm fits the added functions to real directions
of $(I-P)ABc(z)$, where $P$ projects onto the parent space. Pivoted QR on a
development pool chooses independent directions across the training grid and
dipoles. Fresh draws from one density containing both final extensions support
two independent Galerkin fits and blind tests of the parent and both extensions.
`extension_networks.npz` records the learned parameters, target frequencies,
training losses and directions. In `extension.npz` the norm and squared relative
residual axes are (arm, fit, blind group, frequency, dipole).

For a learning-rate control, adding `lit.frequency.network_lr_floor=1e-5`
to the original run sets an absolute floor only on the network cosine schedule.
The default zero preserves the original decay. A new save path keeps runs paired
by seed, ground checkpoint and training budget.

For the archived He reference at $\eta=0.003$ Ha, pointwise 2% accuracy on
all 1,201 frequencies requires at least 38 positive Lorentzian poles.
The standard single-axis bank provides at most 25. A separate frozen
determinant experiment exposed 25, 97 and 385 directions at the same
checkpoint. The largest space produced 17–18 continuum poles across two
fits, while its projected full-grid median relative errors were 68–71%.
The example includes the exact capacity check, paired fitting and blind
scoring commands, and pointwise data.
{ghsrc}`contrib/lit/examples/closed_shell/frequency_controls.md`

## Archived orbital response

The setting `lit.method=orbital_tangent` implements the December 10, 2026
manuscript *从 FermiNet 最后一层到频率共享的多电子响应空间*. The input is a real,
all-electron FermiNet with isotropic orbital envelopes. A checkpoint directory
selects the latest saved step. Its energy offset defaults to the mean of the
last 1,000 available training-energy observations through that step.
An explicit `lit.ground.energy` overrides it.

### Frozen response functions and per-frequency amplitudes

For $A=H-E_0$ and $z=\omega+i\eta$, the driven equation is
$(A-z)X_a=\Phi_a$, with centered electronic dipole
$\Phi_a=(D_a-\langle D_a\rangle)\Psi_0$. The centering constant is frozen
after independent guide sampling. The Cartesian Hamiltonian differentiates
the full product, retaining the action on the approximate ground state.

The workflow first uses the three dipole sources and the signed original
determinants. It then adds all derivatives of the signed ground wavefunction
with respect to its native final orbital projection weights. A derivative
contracts the corresponding hidden features, envelope and full-matrix
cofactor, including all electrons. The ground state is the sum of the
determinants. These determinants are already in the orbital tangent span
and their independent directions are protected during rank selection.
Both spaces share the same three physical sources and evaluation samples.

A single generalized eigendecomposition of the measured overlap and
symmetrized Hamiltonian yields Ritz energies and dipoles. At each frequency
the Ritz coefficients are $C_{na}(z)=d_{na}/(\epsilon_n-z)$.
Every frequency and polarization has its own coefficients. Bound lines and
the continuum use the same basis, equation and width. Nuclear data, neural
parameters and offsets come from the parent checkpoint.

### Training and stability

Zero-step runs use 65,536 independent guide draws for normalization.
The generating mixture assigns 20% each to the ground, the dipole sources
and the full-support guide, and 40% to normalized orbital functions.
The matrix fits use two independently initialized sets of 1,024 chains,
retaining 65,536 and 131,072 configurations. Each warms up for 200 sweeps
and retains samples every 10 sweeps. Matrix accumulation uses 512
configurations per chunk in double precision. All integrals use the actual
generating density and the measured ground norm.

Columns are scaled by their measured norms. The nominal tangent-complement
rank cutoff is $10^{-8}$, with controls at $10^{-6}$ and $10^{-10}$.
The brightest three interior maxima of the trace norm spectrum are refined
within adjacent grid points and matched between fits. The cluster strength
is the summed dipole outer product of roots within one half-width of each
maximum. Stability requires matching bright maxima, position changes below
half a grid spacing, and relative cluster strength changes below 2%.

A third set of 65,536 configurations measures the Ritz defects, ground
overlaps, direct and integration-by-parts energies, and the full equation
residual $r=(A-z)X-\Phi$. For nine evenly spaced frequencies, the three
brightest peaks and three worst residuals, complex least squares fits
minimum-residual coefficients with Householder QR on half the development
chains. The other half measures their residual and stationary spectrum.
Every point on the reported spectrum uses Galerkin coefficients.

A stable fit with an excessive residual can trigger optimization. Up to
eight low Ritz combinations of the ground-orthogonal orbital tangents seed
the first trainable bank, with unresolved clusters kept together within the
32-state budget. Ground projection only enters the variational pretraining
trace. The trainable bank shares a copied backbone and gives each state its
own full-determinant orbital and envelope copies. Separate coefficient
and gradient batches contain 4,096 configurations. Each round uses at most
2,000 Adam updates at $10^{-4}$ and monitors the trace and defects every
250 steps. Further batches can jointly relax up to 32 states. The physical
ground and original tangents stay frozen.

For remaining defects, the worst frequency and polarization define a
fixed minimum-residual response. Two real functions learn a correction
using trainable decays and sine/cosine radial features. Each attempt has
a 1,000-update budget. Both functions enter the common basis on acceptance.
Candidates must preserve fit stability and improve the held-out response.
The implementation measures paired delete-block improvement of the residual
on fresh paired configurations at the selected frequency, switching to the spectral score once the 1%
residual target passes. The previous space is retained on rejection.
Two successive unsuccessful source-driven attempts or eight attempts end
this stage.

### Outputs and accuracy checks

`orbital_fit.npz` and `orbital_refit.npz` store the pole locations, dipoles,
rank controls and nominal Ritz vectors. The four `*_development.npz`
archives store both spaces and both fits on identical development
configurations. `lit_spectrum.npz` contains the selected spectrum,
`matrix_stability_passed`, `development_criteria_passed`, `validation_pool`
and `protocol_passed`. A failed stability check ends the run with a
development spectrum. The prior random-head implementation used for
historical comparisons is selected with `lit.method=neural_galerkin`.

The reported tensors include $L_{\rm norm}=X^\dagger X$ and
$L_{\rm stat}=\mathrm{Im}(\Phi^T X-X^T r)/\eta$, symmetrized with a
bilinear transpose. Negative stationary estimates are retained.
For $G=\Phi^T\Phi$ and $T=r^\dagger r$, acceptance requires
$\sqrt{\lambda_{\max}(G^{-1/2}TG^{-1/2})}\le0.01$ and
$\lambda_{\max}(T)/\eta^2\le(0.02/1.02)\lambda_{\min}(L_{\rm stat})$
with a positive stationary spectrum at every frequency. These tests are
conditional on the actual frozen ground state and energy.

After development passes, the workflow refits on 262,144 fresh configurations.
Five fresh groups of 131,072 evaluate those frozen coefficients. Each group
uses 2,000 chain-block bootstrap replicates to bound the worst normalized
error over the full grid. All five simultaneous upper scores must be at
most one. Shorter diagnostic budgets are recorded separately from a
formal pass. The three Cartesian tensors have shape `(frequencies, 3, 3)`.
The `lit.axes` setting selects the diagonal data exposed to inversion.

## Fit saved LIT data

The response workflow writes the raw archive. Line count, starting
positions, bounds, and background order are explicit postprocessing
hypotheses. For example:

~~~yaml
inversion:
  input_paths: [runs/lit/lit_spectrum.npz]
  output_path: runs/lit/line_fit_k1_b0.npz
  pole_count: 1
  background_order: 0
  require_determined: true
~~~

~~~bash
jaqmc lit invert --yml invert.yml
~~~

The fitted model is

$$
\mathcal L_a(\omega,\eta)
=\sum_n\frac{I_{an}}{(\omega_n-\omega)^2+\eta^2}
+\sum_{j=0}^{m}b_{aj}x(\omega)^j.
$$

Line centers are shared across response axes. Transition strengths and
background coefficients are axis-specific. The fit accepts one fixed
broadening width. For all three Cartesian axes, the output also reports

$$
f_{0n}=\frac{2}{3}\omega_n(I_{xn}+I_{yn}+I_{zn}).
$$

The output path must differ from every raw input path, so postprocessing cannot
overwrite the expensive LIT result.

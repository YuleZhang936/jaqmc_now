# Frequency-shared molecular NQS–LIT

A dipole response calculation takes the trained ground-state FermiNet
checkpoint, nuclear geometry and a frequency interval in Hartree.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/ground workflow.save_path=runs/lit
```

The default `lit.method=orbital_tangent` implements the December 10, 2026
manuscript *从 FermiNet 最后一层到频率共享的多电子响应空间*. The input is a real,
all-electron FermiNet with isotropic orbital envelopes. A checkpoint directory
selects the latest saved step. Its energy offset defaults to the mean of the
last 1,000 available training-energy observations through that step.
An explicit `lit.ground.energy` overrides it.

## Frozen response functions and per-frequency amplitudes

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

## Training and stability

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

## Outputs and accuracy checks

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

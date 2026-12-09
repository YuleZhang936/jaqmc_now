# Molecular NQS-LIT

From a JaQMC checkout, a fixed-nuclei dipole calculation uses a molecular
ground checkpoint and a grid in Hartree.

~~~bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc molecule train --yml ground.yml workflow.save_path=runs/ground
jaqmc lit run lit.ground.checkpoint_path=runs/ground \
  lit.eta=0.003 'lit.omega.values=[0.46,0.47,0.70]' \
  workflow.save_path=runs/lit
~~~

A training directory supplies the newest `train_ckpt_*.npz`, its
`train_config.yaml` and `train_stats.csv`. An explicit checkpoint file selects
a particular step. The energy zero defaults to the mean of up to 1000 logged
energies ending at that step. `lit.ground.energy` overrides it. Ground training
and response solving can use different machines. The response runs in one
process, with JAX evaluating the NQS and its derivatives and CPU libraries
building the ion, propagating channels and solving least squares.

## Shared response space

For each selected axis $a$, the real source is
$S_a=(D_a-\langle D_a\rangle)\Psi_0$. The potential and electronic
dipoles use the actual nuclear geometry. Inversion symmetry fixes the dipole
center about the center of nuclear charge for an inversion eigenstate.
Otherwise the training sample estimates it. The response satisfies
$(H-E_0-\omega-i\eta)X_a=S_a$.

1. Remove one electron and compute doublet ionic states in PySCF. A
   one-electron ion is solved variationally on a multicenter quadrature with
   the nuclear cusp imposed on its orbitals. Its reported ionic equation
   defect is in Hartree. The compact cutoff is included in its overlap,
   kinetic energy and transition moments. For a many-electron ion the CI
   space retains occupied orbitals and enough low-energy virtuals for the
   requested roots, including the rest of a degenerate frontier shell.
   It uses spin-summed MP2
   natural orbitals for the remaining correlation directions. The CI uses
   unconfined Gaussian orbitals which are tapered when embedded in the
   parent. The full residual measures the associated approximation.
   Electronic transition densities and the nuclear geometry give the
   monopole, dipole and quadrupole exterior potential.
2. Inside the matching sphere, combine the restored NQS times compact
   symmetric features, compact Slater–Jastrow features with radial readouts,
   and ionic states times quintic radial splines and real spherical harmonics.
   Cofactor sums antisymmetrize the outgoing electron with its spin block.
   Radial hidden parameters are drawn once from the seed. Linear coefficients
   are fitted at each frequency.
3. Propagate the coupled radial system at complex energy with the Numerov
   discretization. Eliminate one radial block at a time from the far wall
   and reconstruct the channel amplitudes from the inner boundary. Match
   the value, first derivative and second
   derivative using the endpoint splines. The exterior ends at least 18
   decay lengths beyond the interface and tapers smoothly to zero. The same
   equation covers discrete lines and the single-ionization continuum.
4. Integrate the full many-electron equation using randomized Sobol samples
   with compact, diffuse, nuclear-cusp and electron-pair components. A thin
   QR representation preserves inner scalar products across frequencies.
   Exterior rows enter both the fit and independent validation. Each
   validation group has a separate scramble.

`lit.axes` selects a subset of `xyz`. `lit.omega` accepts explicit
`values` or `minimum`, `maximum` and `points`. Grid spacing and Lorentz
half-width $\eta$ are independent inputs. `lit.channels` sets `basis`,
`active_orbitals`, `roots`, `lmax`, `radius`, `inner_step` and
`outer_step`. Selecting all members of a degenerate ionic multiplet
retains its independent angular components in the exterior.
`lit.response` sets the number of compact `features`, the
base-two logarithms of the training and validation sample sizes, the number
of validation groups, neural batch size and relative singular-value cutoff.

## Reading the numerical results

The raw `lit_spectrum.npz` contains one row per axis. `signed_lit` is the
stationary estimate
$\mathrm{Im}[2S_a^T X_a-X_a^T(H-E_0-z)X_a]/(\eta\|\Psi_0\|^2)$
with $z=\omega+i\eta$. The transpose in this functional is bilinear.
`norm_lit` estimates $\|X_a\|^2/\|\Psi_0\|^2$ independently of that
formula. For an exact solution the two expressions coincide.
`equation_relative_residual` measures $\|(H-E_0-z)X_a-S_a\|/\|S_a\|$ on
independent configurations. `residual_by_group` and
`exterior_residual_squared_fraction` report the scramble variation and
where the residual occurs.

`signed_lit_standard_error` and matched jackknife pseudo-values quantify
validation quadrature uncertainty conditional on the fitted model.
`error_bound_monitor` estimates $\|r\|^2/(\eta^2\|\Psi_0\|^2)$ for
the stationary functional from the full residual $r$. This estimate itself
has integration error. `ion_energies-ground_energy` gives the approximate
channel thresholds. Basis size, matching radius and sampling convergence
matter even for a well-determined linear solve. The exterior ansatz contains
one distant electron and a compact residual ion. Double ionization requires
additional asymptotic channels. The four-system benchmark inputs and numerical
results are in {ghsrc}`contrib/lit/examples/closed_shell`. The cost of full CI
in the chosen active space grows combinatorially with electron number.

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

Line centers are shared across response axes; transition strengths and
background coefficients are axis-specific. The fit accepts one fixed
broadening width. For all three Cartesian axes, the output also reports

$$
f_{0n}=\frac{2}{3}\omega_n(I_{xn}+I_{yn}+I_{zn}).
$$

The output path must differ from every raw input path, so postprocessing cannot
overwrite the expensive LIT result.

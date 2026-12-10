# Frequency-shared molecular NQS–LIT

A dipole response calculation takes the trained ground-state FermiNet
checkpoint, nuclear geometry and a frequency interval in Hartree.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/lit.yml \
  lit.ground.checkpoint_path=runs/ground workflow.save_path=runs/lit
```

The implementation follows the December 10, 2026 manuscript
*频率共享的实空间神经量子态响应理论与完整训练方案*. The molecular Hamiltonian
uses fixed nuclei, physical nuclear charges and all-electron Cartesian
coordinates. Ground checkpoints must contain a real FermiNet with isotropic
orbital envelopes. A directory selects the last checkpoint, a file selects
its saved step. The energy offset defaults to the mean of the last 1,000
available energy observations through that step. An explicit
`lit.ground.energy` overrides it.

## Neural space and driven equation

For an electronic Cartesian dipole $D_a$, the frozen source is
$\Phi_a=(D_a-\langle D_a\rangle)\Psi_0$. The constant nuclear dipole
cancels on centering. The source action includes both
$(D_a-\langle D_a\rangle)(H-E_0)\Psi_0$ and
$\sum_i\partial_{i,a}\Psi_0$, including the defect of an approximate ground
state. Source centering is estimated once from independent guide samples.

The real basis $B$ consists of the three sources and $K$ frequency-independent
neural functions. The response starts with copies of the ground two-stream
FermiNet weights, separate trainable single-electron weights for the two
spins, and independently initialized orbital heads. Each head sums products
of spin-up and spin-down determinants with trainable weights, orbital
projections and positive exponential decay rates. Presampling provides a
fixed multiplicative normalization for each head. The default has 32 heads
and 16 determinants per head. One orbital in each determinant starts at one
of four lengths between 1 bohr and $\max(1,\sqrt{2\omega_{\max}}/\eta)$.
The trial space and its Laplacian cover all electron coordinates, including
ionization tails.

For $A=H-E_0$ and $z=\omega+i\eta$, the response is $X=BC$. A coefficient
pool estimates the overlap $S$, the symmetrized projection $h$ of $A$, and
$b=\langle B|\Phi\rangle$. The three physical sources are orthogonalized
first. The neural complement is rank-revealed in double precision. A chain-block standard error checks
that every retained squared norm is resolved above zero on the coefficient pool.
One Ritz decomposition evaluates $(h-zS)C=b$ across the grid. Network
gradients use the implicit derivative of this linear equation, including
the change in $C$, even at degenerate Ritz energies.

A separate loss pool estimates the strong residual $r=(A-z)BC-\Phi$.
The thin QR factor of the weighted $[AB,B]$ yields $r^\dagger r$ without
subtracting nearly equal Gram matrices. Using the first three columns of
$B$ for $\Phi$ avoids duplicating them. The objective averages the mean
and the maximum grid error. The polarization reduction uses the worst
linear combination of all three sources, including complex polarization.
The `lit.axes` setting selects the legacy diagonal output views and leaves
the three-source training objective intact.

## Sampling, training and stopping

The generating density combines squared sources, squared neural heads and
a normalized full-support guide with nominal weights 0.4, 0.4 and 0.2.
The guide includes nuclear cusps, close electron pairs and algebraically
decaying proposals for distant electrons. All integrations use the actual
generating density and the same measured ground norm. Single-electron
Gaussian proposals are mixed with whole-guide independence proposals.
Fresh seeds separate coefficient, loss, monitoring and final blind pools.

By default each Adam step uses 4,096 coefficient and 4,096 loss
configurations from two independent sets of 1,024 chains. A sweep makes
one proposal per electron. New chains warm up for 200 sweeps, then retain
a draw every 10 sweeps. The initial learning rate is $10^{-4}$.
The full grid is used after every network update.

The width schedule is $8\eta,4\eta,2\eta,\eta$. The first three stages
advance when the worst relative residual over frequencies and polarizations
is at most 0.1 on the independent monitor. At the final width the loss
also scales absolute residuals by the previous monitor's minimum model
spectrum. An independent 65,536-configuration monitor runs every 500 steps.
Each monitor writes `lit_monitor_<step>.npz` with that segment's parameters,
Adam moments, density norms, coefficients and monitor uncertainty.
The trainer rolls back statistically significant degradation and halves
the learning rate. A statistically resolved plateau after at least 2,000
updates triggers a doubled-sample cross-check before growing the bank.
Persistent plateaus can double the stream widths and determinants. New
capacity preserves the old functions on insertion. A rank failure inside
a segment triggers a restart from its beginning with larger pools.
`lit.response.max_pool_doublings` bounds memory use.

`lit.response.max_steps` bounds update count. Exhausting it yields a
diagnostic result at the requested final width, with the stage reached
recorded in the archive. A shorter run can set this budget explicitly.

## Independent accuracy checks

After parameters are frozen, a fresh coefficient pool of 262,144
configurations supplies final coefficients. Five fresh groups of 131,072
configurations each evaluate those same coefficients. At each frequency the
archive includes the independent norm $X^\dagger X$ and stationary spectrum
$L_{\rm stat}=\mathrm{Im}(\Phi^T X+X^T\Phi-X^T(A-z)X)/\eta$, with
bilinear transpose in the functional. A negative stationary eigenvalue
fails the spectral check. The stored signed estimates preserve its sign.

Let $G=\Phi^T\Phi$, $T=r^\dagger r$,
$u=\lambda_{\max}(G^{-1/2}TG^{-1/2})$ and
$\Delta L=\lambda_{\max}(T)/\eta^2$. Each grid point must satisfy
$u\le 10^{-4}$ and
$\Delta L\le (0.02/1.02)\lambda_{\min}(L_{\rm stat})$ with positive
minimum eigenvalue. The group acceptance statistic is the 95th percentile
of the bootstrapped maximum of both normalized errors over the entire
grid. Resampling units are blocks of independent chains that retain all
draws within their chains. The archive additionally records block error
estimates, extreme residual contributions, a lag-one diagnostic and the
ground-state mean-square energy defect. The bounds are conditional on
the actual ground state, source and energy supplied.

`stationary_tensor`, `norm_tensor` and `residual_tensor` have shape
`(frequencies, 3, 3)` in Cartesian order. `worst_relative_residual` is
$\sqrt{u}$. `blind_score_upper` gives the simultaneous upper score for
each group, and `point_score_upper` retains the frequency detail.
`training_history` records update, width multiplier, head count, retained
rank, training loss, normalized monitor error, its standard error, learning
rate and coefficient pool size. The archive also stores the trained heads,
trunk, Ritz energies, coefficients and timings. The contraction timer covers
the tensor and bootstrap evaluations within monitoring and blind evaluation. The older diagonal archive
keys remain readable by `lit invert`.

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

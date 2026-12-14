# Frequency-shared molecular LIT

## One ground state and a shared neural response

`neural_packets` starts from geometry and electron populations. The
following example fits one scalar ground state, optimizes a vector
response network over 16 frequencies, and measures 1,201 points.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
data=contrib/lit/examples/closed_shell/neural_packets
jaqmc lit run --yml "$data/h2.yml" lit.packet.environment=true \
  workflow.save_path=runs/h2_packets
python "$data/audit.py"
```

The audit reads archived calculations. The inputs, comparisons on five
molecules and He, and instructions for collecting fresh spectra are in
{ghsrc}`contrib/lit/examples/closed_shell/neural_packets`.

`lit.packet.system` specifies an all-electron Coulomb system in bohr.
The solver uses no electronic checkpoint, HF regression, Gaussian orbital
integrals or trained excited states. The scalar features are a compact
subset of the randomly initialized sine network described under
[neural response training](#training-a-neural-dipole-response-across-a-band).
A variational linear readout selects the lowest state on a dedicated
scrambled Sobol sample. The scalar hidden weights stay fixed. The
Hamiltonian estimate orders the retained directions by increasing
squared action about a preliminary ground energy to reduce sensitivity
to noisy high-energy columns. Finite quadrature can violate the energy
upper bound. `ground_validation` records independent energy shifts,
mean squared defects about the fitted energy, spin and source overlap.

The active pair is symmetric under exchange in a two-electron singlet.
One occupied spin channel uses a single active electron. For larger spin
blocks, the lowest one-body orbitals from a separate Coulomb calculation
supply signed spectator minors. These orbitals use nucleus-centered
Slater s and p functions with decay rates $Z_A/k$ for
$k=1,\ldots,\max(N_\uparrow,N_\downarrow)-1$. The many-electron
Hamiltonian still acts on every electron. Freezing these rows limits
core relaxation and correlation. Open-shell spin purity, orbital
truncation and the sampling variance require independent checks.

With `lit.packet.environment=true`, let $w_A=Z_A/\sum_B Z_B$,
$C=\sum_A w_A R_A$, and
$d_{iA}=r_{iA}-\sum_B w_B r_{iB}$. The sine phase gains the
unweighted mean of $d_{iA}$ for each active electron and the covariance
$\sum_A w_A d_{iA}d_{jA}$. The vector readout also mixes in
$\sum_A w_A d_{iA}(R_A-C)$ and the displacement of the unweighted nuclear
center from $C$. These terms distinguish the two ends of a polar molecule
and transform with the nuclear positions. The default is false. For a
single nucleus the extra moments vanish.

The frozen ground supplies centered sources. Its total electronic position
is estimated on the ground sample. For an inversion-symmetric system with
no spectator rows, symmetry fixes this center exactly. The response uses
one source and `packet_width` additional columns per axis. Only the response
hidden weights train with the shared correction-vector objective.
`lit.packet` sets `packet_width`, `packet_steps`, `packet_rate`,
`packet_shifts`, `pilot_samples` and `rank_tolerance`.
`lit.response.fit_samples` sets the size of each of the ground, optional
one-body, and two independent response fits. The pooled estimator uses
the mean matrices. Each of `blind_groups` fresh scrambles contains
`blind_samples` configurations. Near cancellation the validator takes
the norm before squaring, reusing a thin QR factor of the combined
amplitude and action matrices when many frequencies require this check.

The primary output is the independently measured `signed_lit` in
`lit_spectrum.npz`. `equation_relative_residual` tests the full equation
for the fitted source, and `protocol_passed` checks the joint precision
criteria. The residual omits the error in the supplied ground and
source. A good peak match alone cannot certify the full spectrum.

## Electron removal and the residual ion

The axial H₂ example solves for a single two-electron ground state and a
one-electron ion from geometry. LiH uses separate neutral and cationic
FermiNet checkpoints. Both examples use the same real-space response
solver and a grid shared by all channels.

```bash
d=contrib/lit/examples/closed_shell/all_electron
jaqmc lit run --yml "$d/../neural_packets/h2.yml" lit.packet.environment=true \
  lit.packet.ion_modes=192 workflow.save_path=runs/h2_ion
jaqmc lit run --yml "$d/lih.yml" lit.packet.ion_modes=72 \
  lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" workflow.save_path=runs/lih_ion
python "$d/audit.py"
```

The audit checks the archived curves in
{ghsrc}`contrib/lit/examples/closed_shell/all_electron`.
Here `ferminet_packets` restores the system and the neutral wavefunction
from `lit.ground.checkpoint_path`. This branch uses a real molecular
FermiNet with isotropic envelopes. The network backbone stays frozen.
For each electron $i$, $g_{i0}$ is the ground amplitude. For $d>0$,
$g_{id}$ is determinant $d$ with the exponential envelope removed
from row $i$ alone. All the other rows depend on the full configuration.
The trained dipole features are

$$
 B_{kq}(X)=\sum_i f_{kq}(x_i)\sum_d a_{kd}g_{id}(X).
$$

Both $a$ and the coordinate network $f$ train. On pilot samples the
product rule reuses $g$, $Hg$ and $\nabla_i g$ via
$H(gf)=fHg-g\Delta_i f/2-\nabla_i g\cdot\nabla_i f$.
The independent fits and validation differentiate the full products.

### Long-range motion

For either single-ground method, `lit.packet.ion_modes` adds $M$ radial
modes per channel after neural training. The default is zero.
The solver antisymmetrizes a product of the ion amplitude on the
remaining electrons and a free radial feature on electron $i$. For
a closed shell, the removal signs alternate in each spin block. Removing
an up electron exchanges the surviving spin blocks in the cation input.
The cation needs the same nuclear ordering, positions and charges, with
one fewer down electron. For more than two electrons,
`lit.packet.ion_checkpoint` supplies this FermiNet. Two-electron parents
fit the one-electron ion directly. A one-electron parent leaves the bare
nuclei. Other open-shell parents are unsupported for this option.

Let $C$ be the center of nuclear charge, $d=\sqrt{1+|x_i-C|^2}$ in
atomic units and $I=E_{N-1}-E_0$. The band determines
$k_{\max}=\sqrt{2\max(0,\omega_{\max}-I)}+0.1$ and $R=\pi M/k_{\max}$.
The $j$th radial factor for $1\leq j\leq M$ is

$$
 \frac{\sin(j\pi d/R)}{d}\max(0,1-(d/R)^8)^3 .
$$

It multiplies $(x_i-C)_q/d$ and, when the mean nuclear position differs
from $C$, an additional channel uses that displacement along $q$.
The full Coulomb Hamiltonian acts on all electrons in the combined
space. The proposal extends its radial mixture to cover the cutoff and
marginalizes over the diffuse electron, nucleus and decay rate. These
features describe only one residual ion. Excited cations and multiple
ionization can require further independent channels.

### Correlated active pairs

For a closed shell with at least four electrons, the dication checkpoint
couples an active up and down electron to a correlated spectator state.
The example uses the same fixed nuclei in all three charge sectors.

```bash
d=contrib/lit/examples/closed_shell/all_electron
jaqmc lit run --yml "$d/lih.yml" \
  lit.packet.pair_checkpoint="$d/checkpoints/lih_dication" \
  lit.packet.pair_sampling=true lit.packet.ion_modes=72 \
  lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" \
  lit.packet.ion_width=96 workflow.save_path=runs/lih_pair_channels
python "$d/audit.py" --pairs --feasibility
```

With `lit.method=ferminet_packets`, `lit.packet.pair_checkpoint` replaces
the single-row dipole features by

$$
 B_{kq}(X)=\sum_{i\in\uparrow,j\in\downarrow}(-1)^{i+j}
 G_{N-2}(X_{\widehat{ij}})\,
 [f_{kq}(x_i,x_j)+f_{kq}(x_j,x_i)] .
$$

The indices count from zero within each spin block. The neutral network
still gives the source and $E_0$. The dication supplies the signed
spectator amplitudes. By default the factors in each product act on disjoint
coordinates. The product action is $f(H-E_0)G_{N-2}-G_{N-2}(\Delta_i+\Delta_j)f/2$.
The first term includes the entire neutral potential. Training caches
these spectator actions. Independent fits differentiate the complete
products. The pair network starts at a unit radial scale in bohr and
trains its decay rates. A single shared spectator cannot describe all
changes in the core conditional on the active pair.

`lit.packet.ion_width` adds a short-range sine layer to the long-range
modes of the singly charged ion. The extra hidden weights are fixed.
The pooled response fit determines their linear coefficients together
with all other columns. `lit.packet.cusp` independently selects a
short-range factor for the active network. It replaces each nuclear
distance $r$ in the trainable layer by $r-r/(1+Zr)$ and adds
$-Zr/(1+Zr)$ to the log amplitude. The opposite-spin distance uses
$r-r/(1+r)$ and contributes $r/[2(1+r)]$ to the log amplitude.
These constraints apply to the active features alone. The default is
off because improved slopes need not reduce the integrated residual.

`lit.packet.pair_sampling` selects a closed-shell importance density for
the molecular samples. One diffuse electron has a random spin and its
valence partner the opposite spin. Both choose nuclei uniformly. A
normalized exponential density $\alpha^3 e^{-\alpha r}/(8\pi)$ has
rate $2/2^j$ for the diffuse electron, with a uniform radial branch $j$,
and 1.5 for the partner in atomic units. Each remaining electron uses
rate $2Z_A$ around a nucleus drawn with probability proportional to
$Z_A^2$. The weight sums over all assignments and scales. This changes
the pilot, fits and validation together. The archived comparisons are in
{ghsrc}`contrib/lit/examples/closed_shell/all_electron/pairs.md`.

### Coupling the residual ion to the active electrons

The following four-electron example trains the pair correlations and fits
two additional sets of local cation responses. Each option defaults to off.

```bash
d=contrib/lit/examples/closed_shell/all_electron
jaqmc lit run --yml "$d/lih.yml" \
  lit.packet.pair_checkpoint="$d/checkpoints/lih_dication" \
  lit.packet.pair_sampling=true lit.packet.ion_modes=72 \
  lit.packet.ion_checkpoint="$d/checkpoints/lih_ion" \
  lit.packet.ion_width=96 lit.packet.condition_pair=true \
  lit.packet.condition_ion=true lit.packet.polarize_ion=true \
  workflow.save_path=runs/lih_polar
```

For an active set $I$ and spectator coordinates $S$, define

$$
 C_b(I,S) = \exp\left[-\frac{1}{2b}
 \sum_{i\in I,s\in S}e^{-b r_{is}}\right]-1.
$$

With `lit.packet.condition_pair`, each active pair feature $k$ multiplies
its dication by $1+\sum_b \theta_{kb} C_b$ with $b=1,2,4$ in inverse bohr.
All $\theta_{kb}$ start at zero and train with the pair weights. The ion
network stays frozen. The pilot caches each signed spectator factor $g$,
its gradient and $(H-E_0)g$. The product action includes
$-\nabla g\cdot\nabla f$ as well as $f(H-E_0)g-g\Delta f/2$.
Independent fits and validation differentiate the complete product.

With `lit.packet.condition_ion`, each compact cation feature contributes
a second column multiplied by $C_1$ for one active electron.
With `lit.packet.polarize_ion`, the additional multiplier is
$\mathbf r_i\cdot\sum_{s\ne i}\mathbf r_s/(1+|\mathbf r_i|^2)^{3/2}$.
Positions are relative to the center of nuclear charge in atomic units.
Each set contributes `lit.packet.ion_width` columns per axis to the joint
fit. The long-range radial grid is unchanged.

A positive `lit.packet.contact_radius` $a$ selects a separate short-range
experiment for FermiNet pairs. The ionic products replace scalar
electron distances $r$ by $r+\delta(r)$ with
$\delta(r)=a\max(0,1-r/a)^3/3$. A single factor
$\exp[-\sum_{i<j}\gamma_{ij}\delta(r_{ij})]$ supplies the radial slopes
of the product, with $\gamma=1/4$ for equal spins and $1/2$ otherwise.
This supersedes the active electron pair part of `cusp`. The neutral
source stays unchanged, so its contribution can still carry contact errors.

Packet runs store `region_sums_by_group` at each source's pooled projected
maximum, fixed before validation. Dimensions are group, source, distance
observable, bin and quantity. The archive supplies bin edges and labels.
Each distance observable partitions the same norm, full squared residual,
ground defect and source mass. The three partitions can overlap each other.
The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/conditioned.md`
study re-evaluates two frozen solutions using a separate contact proposal.

### Optimizing ionic readouts in the driven equation

The standalone four-electron example starts with an archived axial
response and its neutral, cation and dication FermiNet checkpoints.

```bash
d=contrib/lit/examples/closed_shell/all_electron
out=runs/relaxed_be
python "$d/relax_ions.py" be --out "$out" --contacts
python "$d/solve_ions.py" be --input "$out" --output "$out/be_relaxed_contact.npz"
python "$d/check_ions.py" be --source "$out" --output "$out/be_check.npz"
```

The first two in-band Ritz vectors of the parent fit define active
amplitudes $F_{m,I}$ for each electron partition $I$ with exchange sign $s_I$.
For each ion the response gains columns

$$
 B_{md} = \sum_I s_I F_{m,I} D_d(S_I), \qquad
 B_{mk} = \sum_I s_I F_{m,I} g(S_I) J_k(I,S_I).
$$

Here $D_d$ is one determinant of the ionic network, $g=\sum_d D_d$,
and $S_I$ contains the spectator coordinates. Both ion readouts vary
linearly, with their internal orbitals frozen. The radial factors include
sums of exponentials in spectator-nuclear and spectator-pair distances.
The `--contacts` experiment adds a further block with active-nuclear,
active-spectator and joint three-distance terms. It evaluates all
prefixes on a common contact-enriched proposal with a fresh random stream.
The calculation differentiates complete products without dividing by
$g$. It requires a closed shell with at least four electrons, both ion
checkpoints and zero `contact_radius`.

Each nested space gets its own projected energies $E_j$ and dipoles $d_j$.
For $A=H-E_0$, $z=\omega+i\eta$ and Ritz basis $U$, the constrained
solve keeps $c_j=d_j/(E_j-z)$ for $E_j$ up to the upper band edge.
It solves for all remaining amplitudes together by minimizing

$$
 \left\|(A-z)U c-\Phi\right\|^2.
$$

The complex normal equations use $K-zT^T-z^*T+|z|^2 S$ with
$K=(AU)^T AU$, $T=U^T AU$ and $S=U^T U$. Keeping both cross terms
accounts for sampling asymmetry. This constraint protects low-energy
amplitudes from collapsing in a poor space. It also preserves any
bias in the fitted low poles. Only independent residuals assess the
resulting equation error. The
{ghsrc}`contrib/lit/examples/closed_shell/all_electron/relaxation.md`
comparison separates changes in the span from changes in the solve.

### Expanding a shared response from its residual

The Be and LiH example grows the coupled ionic space at four shifts
per round. The first command audits the saved results. The second
regenerates the matrices and spectra using the archived neural models.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_growth.py"
bash "$d/reproduce_growth.sh" runs/residual_growth
```

Let $U$ be the retained orthonormal states including the source,
$Q=1-UU^\dagger$, and $D$ an orthonormal set of neural variations
orthogonal to $U$. The out-of-space residual at projected amplitudes
$c(z)$ is $QAUc(z)$. The first two local maxima of the computed
response receive priority. Pivoted Cholesky of the Gram matrix of
$QAUc(z)/(\eta\|c(z)\|)$ selects independent residuals from the
remaining grid. Each selected frequency supplies a complex correction

$$
 b_z=\arg\min_b \left\|Q(A-z)D b+QAUc(z)\right\|^2 .
$$

The new space retains $U$ and adds independent real and imaginary
parts of $D b_z$. The projected Hamiltonian and constrained amplitudes
are recomputed in the enlarged space. The full driven equation is then
measured on separate samples. The projected correction cannot guarantee
a decrease of the independently measured residual after refitting.
The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/growth.md`
study includes oscillator strengths, source sensitivity and a
retrospective test of the residual achievable at a fixed peak intensity.

### Updating the source and ionic hidden layers

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/joint.md`
study separates the effects of a projected neutral correction and
FermiNet hidden-layer variations. It compares independent measurements
of both peaks and the full band on Be and LiH.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_joint.py"
bash "$d/reproduce_joint.sh" runs/joint_response
```

The scalar projection supplies a new normalized ground function,
energy zero and dipole source. Derivatives of each signed ionic
amplitude with respect to hidden biases supply the next trial space.
Two more growth rounds select corrections at four frequencies each.
The band solver fixes the low pole amplitudes and shares high-energy
least-squares solutions across frequencies at common broadening.
Unresolved shifts receive a direct solve. Its stopping test controls
numerical error in the sampled linear system. The separate full
equation residual includes the Hamiltonian action outside the chosen
space. Both seeds retain large out-of-space errors at the first peak.

### Training correlations on cached fields

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/product.md`
experiment trains neural correlations on the neutral function and
two imaginary response components. The first command verifies the
stored predictions and the second repeats the measurements and fits.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_product.py"
bash "$d/reproduce_product.sh" runs/product_replay
```

The product rule combines signed wavefunctions, coordinate gradients
and actions with derivatives of the trainable layer. Two residual
updates select 16 new real directions. Each low pole receives a
least-squares correction from the high subspace before the final
low-energy diagonalization. Broader integration samples cover several
diffuse electrons simultaneously. Independent checks include the
energy zero, length and velocity dipoles, full equation residuals
and the relative spectral discrepancy on a common LiH grid. Both
seeds improve the residuals while missing the accuracy targets.

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/reproduce_source.sh`
experiment returns the dipole of each previous low mode to the neutral
trial space. It compares three frozen neutral functions on new fitting
and validation streams. The response is solved again for each source.

### Local dipoles and independent transition measurements

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/local.md`
experiment compares three neutral and three response spaces. The
archived reductions support a CPU audit. The full replay also needs
the neural checkpoints and about 100 GiB of temporary storage.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_local.py" --csv /tmp/lit_local.csv
python "$d/plot_local.py" --table /tmp/lit_local.csv --output /tmp/lit_local.png
python "$d/audit_symmetry.py"
python "$d/audit_confirmation.py"
python "$d/audit_orbit.py"
bash "$d/reproduce_local.sh" runs/local_replay
```

Two residual updates select 16 real directions from local electron
pair products. Signed divergence controls estimate the first two
transition moments across disjoint fitting groups. The low dipoles
then enter a new full-band solve. Fresh scrambles put the first
two Be gaps within 1 and 3 mHa of the measured transitions for both
seeds. The largest controlled strength discrepancy is 1.15%. The
first-peak residual remains above 12 for Be and above 5 for LiH after
projection over axial rotations, reflections and spin reversal.
The archived signed cross moments allow separate checks with the
original and projected dipole sources.

### Angular channels and ionization

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/channels.md`
study tests a single Hermitian response on Be and LiH at 0.003 Ha.
The archived solutions support peak extraction, inter-seed comparisons
and an adaptive compression test on previously unused frequency points.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --out /tmp/lit_bands
python "$d/compress_channels.py" --output /tmp/lit_bands/compression.npz
python "$d/plot_channels.py" --output /tmp/lit_bands/channels.png
bash "$d/reproduce_channels.sh" runs/channel_replay
```

The response keeps the first two in-band poles and projects the
remaining space in order of increasing action norm. A local ionic
dipole variation couples to scalar and quadrupole harmonics of the
removed electron. The axial molecule also gains long-range d and f
waves. The study compares two residual-driven updates with the full
candidate space. It reports sensitivity to the independent LiH
control and distinguishes the equation residual in real space from
the compression error inside the fitted model.

### Remaining error in a shared correction space

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/defect.md`
study adds active pairs on a neural dication and tests two more
ionic partial waves in axial LiH. Four fitting groups identify
unstable directions before the spectral solve. The regularized
correction preserves the fitted source overlap and grows by eight
real directions per round. The audit checks an upper bound on the
remaining decrease of the sampled objective and separately measures
the full physical equation on fresh configurations.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --pairs --out /tmp/lit_pairs
python "$d/plot_channels.py" --pairs --output /tmp/lit_pairs/defect.png
python "$d/ionic_gap.py"
bash "$d/reproduce_channels.sh" runs/pair_replay --pairs
```

### Core polarization and radial convergence

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/shells.md`
study fits vector ionic factors and extends each outgoing channel
with two overlapping radial shells. Independent evaluation includes
frequencies beyond the grid used for residual selection. The Be
comparison measures contrast at experimental wavelengths. A separate
hydrogen calculation tests radial convergence against the analytic
bound and continuum transform. The scale argument multiplies both
the radius and mode count and divides the half-width by that factor.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_channels.py" --shells --out /tmp/lit_shells
python "$d/absorption.py" --output /tmp/lit_shells/be_features.csv
python "$d/resolution.py" --output /tmp/lit_shells/resolution.csv
python "$d/plot_shells.py" --output /tmp/lit_shells/shells.png
python "$d/radial_limit.py" --scale 2 --output /tmp/lit_shells/radial_limit_2.npz
bash "$d/reproduce_channels.sh" runs/shell_replay --shells
```

### Updating bound modes from the driven wavefunction

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/poles.md`
study separates isolated residues by a simultaneous fit to the complex
wavefunction. A signed neural layer learns corrections to the mode
equations. Paired changes in energy and dipole update the poles before
a further residual solve across the bound spectrum. The audit compares
these updates with a fixed-intensity control and separates the resonant
part of the residual on independent Be and axial LiH configurations.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_poles.py" --out /tmp/lit_poles
python "$d/plot_bound.py" --study pole --source /tmp/lit_poles --output /tmp/lit_poles/pole.png
```

### Checking bound peaks and oscillator strengths

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/bound.md`
study fixes both the fitted response norm and dipole amplitude while
reducing the equation residual below ionization. The comparison
separates oscillator strengths of the earlier Hermitian model from
local maxima in the measured response. It lists resolved and missing
peaks against a partial Be line sum and two finite CI curves for LiH.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_bound.py" --out /tmp/lit_bound
python "$d/plot_bound.py" --source /tmp/lit_bound --output /tmp/lit_bound/bound.png
```

### Fitting the response with an optical constraint

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/balance.md`
study expands a neural response with short-range correlation products
and outgoing waves. Its shared directions follow the residual across
frequencies. A separate complex solve at each frequency equates the
changes in the response norm squared and the optical intensity.
The study compares independent fits and unconstrained controls on
fresh Be and LiH samples, including frequencies above ionization.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_balance.py" --out /tmp/lit_balance
python "$d/plot_drive.py" --study balance --output /tmp/lit_balance/balance.png
bash "$d/reproduce_balance.sh" runs/balance_replay
```

### Resolving ionic correlations in the continuum

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/tail.md`
study adds short-range distance products to the learned ion. Four
rounds of residual minimization compare ionic and radial corrections
on new angular pairs for Be and axial LiH. The archive includes the
complete grid and a separate check of how the norm and optical
estimates change when all screened coefficients can vary freely.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_tail.py" --out /tmp/lit_tail
python "$d/plot_drive.py" --study tail --output /tmp/lit_tail/tail.png
bash "$d/reproduce_tail.sh" runs/tail_replay
```

### Training pair functions on the full equation residual

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/drive.md`
study trains shared pair functions by eliminating complex coefficients
inside the nonlinear optimization. It adds directions in three rounds
and measures each expansion on independent samples. The Be and axial
LiH comparisons separate changes to the pole spectrum from direct
corrections to the response. A second coefficient fit tests sensitivity
to the samples used for choosing the space. Both comparisons include
the continuum and a spatial breakdown of the residual.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_drive.py" --out /tmp/lit_drive
python "$d/audit_drive.py" --readout --out /tmp/lit_drive
python "$d/plot_drive.py" --output /tmp/lit_drive/drive.png
bash "$d/reproduce_drive.sh" runs/drive_replay
```

### Matching the outer electron to the ion

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/match.md`
study combines a direct radial integral with the sampled many-electron
Hamiltonian. It measures both the continuum and the complete equation
on independent configurations. Comparisons cover the two-seed peak
positions and heights, the resolvent identity between shifts, and the
total oscillator strength in the fitted Hermitian model. The source
comparison tests whether recovering the missing oscillator strength
also improves the measured equation residual.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_match.py" --out /tmp/lit_match
python "$d/audit_complement.py" --out /tmp/lit_match
python "$d/plot_match.py" --output /tmp/lit_match/match.png
bash "$d/reproduce_match.sh" runs/match_replay
```

### Training the ion for the continuum response

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/scatter.md`
study trains the residual ion by differentiating a constrained linear
solve. Three successive expansions fit the driven neutral response.
Two seeds for Be and axial LiH test the complete equation, its
exterior contribution, and agreement among three estimates of the
intensity above ionization. The first two commands replay the
archived results. The last regenerates the fields and measurements.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_scatter.py" --out /tmp/lit_scatter
python "$d/plot_resonant.py" --scatter --output /tmp/lit_scatter/scatter.png
bash "$d/reproduce_scatter.sh" runs/scatter_replay
```

### Refining resonances and testing the full response

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/resonant.md`
study fits signed pair corrections to the previous neural response.
It preserves the overlaps with the ground and dipole source, then
selects shared directions from the residual of the driven equation.
Independent test groups measure the full Be and axial LiH curves
and both parts of the residual. A separate diagnostic minimizes the
sampled residual at fixed intensity in the larger trial space.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_resonant.py" --out /tmp/lit_resonant
python "$d/plot_resonant.py" --output /tmp/lit_resonant/resonant.png
bash "$d/reproduce_resonant.sh" runs/resonant_replay
```

### Choosing a shared space from the full equation residual

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/partition.md`
study compares changes in the outgoing electron and in the scalar
and polar response of the remaining ion. Four fitting groups determine
the complex coefficients, four separate groups choose radial and ionic
channels, and eight fresh groups test all frequencies. The report gives
the measured changes, the spectrum above ionization, and independent
checks between shifts separated by one Lorentz width.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_partition.py" --out /tmp/lit_partition
python "$d/plot_partition.py" --output /tmp/lit_partition/partition.png
bash "$d/reproduce_partition.sh" runs/partition_replay
```

### Neural mode refinement and outgoing corrections

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/modes.md`
study tests changes to the resonant wavefunctions and the residual
ion independently and together. The angular measurements use O(3)
for an atom and axial O(2) for a linear molecule. The report includes
physical residuals, held-out peak heights, oscillator strengths and
the distribution of the defect by outermost electron distance.

```bash
d=contrib/lit/examples/closed_shell/all_electron
python "$d/audit_modes.py" --out /tmp/lit_modes
python "$d/plot_modes.py" --output /tmp/lit_modes/modes.png
bash "$d/reproduce_modes.sh" runs/mode_replay
```

### Correlated exponential envelopes and atomic validation

```bash
d=contrib/lit/examples/closed_shell/all_electron
jaqmc lit run --yml "$d/be.yml" lit.packet.perimetric=true \
  workflow.save_path=runs/be_exp
python "$d/atomic_window.py" --helium4 --output runs/he_recoil.npz
```

With an active opposite-spin pair, `lit.packet.perimetric` replaces the
separable envelope by $\exp[-\alpha u-\beta v-\gamma w]$. The three
rates are exponentials of trainable weights. For radii $r,s$ measured
as nuclear-charge-weighted mean distances and pair separation $t$,

$$
 u=(r-s+t)/2,\qquad v=(s-r+t)/2,\qquad w=(r+s-t)/2 .
$$

With raw distances these coordinates are nonnegative by the triangle
inequalities. The scalar and dipole features use separate initial rates
drawn from scrambled Sobol sequences. Some diffuse units satisfy
$\gamma=\alpha+\beta$ at initialization, recovering a product envelope.
The length scale uses half the charge-weighted mean nuclear charge for
scalar packet runs and unity for FermiNet valence pairs. The default
sine layer and the ionic modes retain their original parameterizations
when this option is off.

The {ghsrc}`contrib/lit/examples/closed_shell/all_electron/atomic_window.py` example
freezes these exponential rates, fits the scalar and complex response
coefficients, and integrates global rotations analytically. The
`--helium4` option includes nuclear recoil for both ground and response.
This separate benchmark applies to a two-electron singlet in a central
Coulomb field. The general molecular command above continues to use
Cartesian differentiation and the pooled projected readout.

For sampled real fields $V$ and actions $W=(H-E_0)V$,
{func}`~jaqmc_contrib_lit.residual_fit.fit_residual` builds one conditioned
span from both $V$ and $W-\bar\omega V$. A second pass uses the original
rows to resolve near dependencies. For each $z=\omega+i\eta$ it minimizes
$\|(W-zV)c-\Phi\|^2$ including the action outside the span. The
{ghsrc}`contrib/lit/examples/closed_shell/all_electron/atoms.md` report
checks the resulting responses on fresh quadrature and compares fitted
poles to atomic observations.

### Complementary response estimates

For a fixed ground, write $D=H-E_0-\omega$ and $Q=D^2+\eta^2$.
For real trial functions $u$ and $y$, the exact inner products satisfy

$$
 \ell(u)=2\langle\Phi,u\rangle-\|Du\|^2-\eta^2\|u\|^2
 \leq \langle\Phi,Q^{-1}\Phi\rangle \leq
 U(y)=\|y\|^2+\|Dy-\Phi\|^2/\eta^2 .
$$

Completing the squares gives the optimizers $u=Q^{-1}\Phi$ and
$y=Q^{-1}D\Phi$. Self-adjointness gives the exact identity

$$
 \eta^2[U(y)-\ell(u)]
 =\|(D-i\eta)(y+i\eta u)-\Phi\|^2.
$$

`lit.packet.objective=lower` retains the default training criterion.
`ratio` minimizes the mean log ratio $U/\ell$ with a diagonal regularizer
on the pilot. The pooled fit solves both stationary equations in the
retained basis with a common Cholesky factor per frequency. Each
independent group measures the frozen pair. With $T=B^\top(H-E_0)B$
on that group, the recorded `variational_skew` equals
$2y^\top(T^\top-T)u$ in coefficient coordinates. Adding it to
`variational_upper` minus `variational_lower` recovers the sampled
squared residual divided by $\eta^2$.
`variational_by_group` stores these lower, upper and skew estimates
in that order. Finite quadrature and ground error preclude certified
bounds on the physical spectrum. The paired residual
`variational_relative_residual` belongs to a different solution than
the direct `signed_lit` and `equation_relative_residual`.

For $m$ retained functions, the paired solves cost $O(Fm^3)$ across
$F$ frequencies. Forming the three matrices costs $O(nm^2)$ for $n$
samples in an $m$-column space, in addition to evaluating the fields.
These fixed-size costs give no guarantee on how many samples, channels
or training steps are needed at fixed accuracy as a molecule grows.

### Minimum residual at a specified intensity

The optional `--feasibility` audit asks how small the residual could be
with arbitrary complex coefficients in the retained space, subject to
$L_{\min}\le c^\dagger S c\le L_{\max}$. On the mean validation
quadrature define $W=(H-E_0-z)B$, $S=B^\dagger B$, $G=W^\dagger W$ and
$b=W^\dagger\Phi$. Solve $G V=S V\Lambda$ with $V^\dagger S V=I$.
In these coordinates the unconstrained minimizer is
$y=\Lambda^{-1}V^\dagger b$. If its squared norm falls outside the
interval, the nearest endpoint sets the target squared norm. The
solution satisfies

$$
 (\Lambda+\mu I)y=V^\dagger b,\qquad
 \mu\geq-\lambda_{\min},\qquad c=Vy .
$$

The shift is nonnegative at the upper boundary and nonpositive at the
lower boundary. The shifted matrix is positive semidefinite, which
certifies global minimality. If the source misses the lowest eigenspace
and the shift reaches $-\lambda_{\min}$, a component in that eigenspace
completes the norm. The audit checks the witness in the original basis.
It uses the control curve only for this diagnostic. The result is a
limit for the sampled span and metric. It is neither an independent
prediction nor a bound on exact continuum data.

## Molecular spectra from singles and doubles

The `cisd` method computes the dipole response from the molecular geometry
and spin populations. The He example covers 1,201 frequencies from 0.75 to
1.05 Ha. The water example computes all three Cartesian polarizations.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
jaqmc lit run --yml contrib/lit/examples/cisd/he.yml workflow.save_path=runs/cisd_he
jaqmc lit run --yml contrib/lit/examples/cisd/water.yml workflow.save_path=runs/cisd_water
python contrib/lit/examples/cisd/audit.py
```

The last command checks the archived spectra in {ghsrc}`contrib/lit/examples/cisd`.
The directory includes example inputs, pointwise comparisons, the independent
one-electron reference calculations, and cases where a small basis fails.
Each fresh run saves its own `lit_spectrum.npz` and resolved configuration.
The calculation is deterministic up to numerical library and roundoff effects.
It needs no training, checkpoint, measured peak position, or reference curve.

### Orbital space and response

`lit.cisd.system` is a {class}`~jaqmc.app.molecule.config.MoleculeConfig`.
PySCF supplies restricted closed- or open-shell Hartree–Fock orbitals for an
all-electron molecule. The default `basis` is `aug-cc-pvdz`.
`frozen_core` holds the lowest doubly occupied orbitals fixed and incorporates
their Coulomb and exchange fields in the active Hamiltonian.
`uncontract` expands Gaussian shells into primitives. Each of the optional
`diffuse_layers` adds one shell for every angular momentum through
`diffuse_lmax` (default 1) at the center of nuclear charge. Exponents start
from the smallest available exponent of that angular momentum and decrease
by `diffuse_ratio` per layer. A missing channel inherits the nearest available
angular momentum. PySCF removes near-linear dependencies in the orbital metric.

The reference determinant and all spin-conserving single and double
promotions define a projector $P$. The lowest root $g$ in the reference
symmetry sector gives $E_0$. Each source is the projected, centered dipole
$b_q = (P-|g\rangle\langle g|)D_qg$. For eigenpairs of $PHP$ in sectors
coupled to the source, $e_j=E_j-E_0$ and $w_{jq}=|\langle j|b_q\rangle|^2$.
The entire grid shares one spectral measure per basis.

$$
F_q(z)=\sum_j \frac{w_{jq}}{e_j-z},\qquad
L_q(\omega,\eta)=\frac{\operatorname{Im} F_q(\omega+i\eta)}{\eta}.
$$

The archive includes `poles`, `dipole_strength`, `orbital_lit`, and the
energy-weighted sum $2\sum_j e_jw_{jq}$. With one or two active electrons
the determinant expansion spans the full fixed-spin space of this orbital
basis. Larger systems have an additional excitation-rank error. CISD lacks
size extensivity. A single reference can fail for strong correlation, near
degeneracies, and ground states of another spin or spatial symmetry.

### Optional basis extrapolation and continuum estimate

A cation calculation in the same orbitals estimates the ionization threshold
$I$ by removing a highest occupied electron and allowing singles and doubles
in that reference sector. Competing ionic states and additional channels
require independent checks. The following approximations are off by default.

* With `smaller_basis` and primary `cardinal` $X$, a consecutive basis pair
  gives $e_\infty=e_X+(e_X-e_{X-1})/[(X/(X-1))^p-1]$. The empirical
  `extrapolation_power` $p$ defaults to 4. Bright lines below $I-3\delta$
  are paired by mutual nearest binding energy within
  $\delta$, set by `fit_width` (default 0.003 Ha). Unmatched lines retain their
  primary energies. The dense region follows the extrapolated threshold
  shift. Strengths keep their primary values.
* With `continuum=true`, adaptive rational approximants (AAA) fit the complex
  response on 21 rays in the upper half plane. Their origins have imaginary
  part $\delta$ and real offsets of $-6\delta,-8\delta,-10\delta$ from $I$.
  Angles range from 72 to 90 degrees. Each fit uses 200 points and
  `continuation_tolerance` (default $3\times10^{-5}$). The ten curves with
  smallest median scaled deviations from the ensemble median on a fixed
  probe grid are averaged per polarization. A linear blend transitions from
  the pole sum at $I-3\delta$ to this estimate at $I-\delta$.
  The probe spans $I-3\delta$ through $I+50\delta$. Extrapolation far
  beyond that window needs additional convergence checks.

`adjusted_lit` uses the adjusted poles directly. `signed_lit` includes every
enabled approximation. `broadened` equals $\eta L/\pi$. The interquartile
spread `continuation_iqr` measures sensitivity to contour selection.
A small spread can coexist with large basis errors. Continuation can create
or suppress weak features and can yield negative values. The workflow
reports `spectrum_nonnegative` without clipping. The real-space residual
protocol is unevaluated, so `protocol_passed` and `real_space_validated`
remain false.

The following example evaluates another half-width from a saved measure.

```python
import numpy as np
from jaqmc_contrib_lit.cisd_response import evaluate_poles

with np.load("runs/cisd_he/lit_spectrum.npz") as data:
    direct, estimate, spread = evaluate_poles(
        data["adjusted_poles"],
        data["dipole_strength"],
        data["omega"],
        0.004,
        threshold=float(data["adjusted_threshold"]) if data["continuum"] else None,
        fit_width=float(data["fit_width"]),
        tolerance=float(data["continuation_tolerance"]),
    )
```

### Cost and convergence

For $o$ occupied and $v$ virtual spin orbitals, the retained determinant
count $D=O(o^2v^2)$ follows from generating the excitations before combining
spin strings. No full CI address table is needed. With $M$ active spatial
orbitals, the packed integrals take $O(M^4)$ space. Dense symmetry blocks
of sizes $d_s$ take $O(\max_s d_s^2)$ working space and
$O(\sum_s d_s^3)$ diagonalization work. The spectator lists also store
up to $O(DN^2)$ deletion records with keys of length $O(N)$ for $N$ active
electrons. `max_memory_mb` (default 4000) checks integral and dense sector
sizes approximately. It cannot bound peak memory in Python or external
libraries. After diagonalization each direct grid costs $O(n_\omega D)$
per axis or less. Only the small rational fits are repeated for continuation.

At fixed rank with converged orbitals, this is polynomial work, with a
worst-case dense diagonalization cost of $O(M^{12})$. The implementation
targets small systems. A fixed error tolerance has no such scaling guarantee.
For a new molecule, compare basis pairs, angular channels, radial densities,
active cores, and the raw and continued estimates. Resolve discrepancies
near thresholds before assigning a physical peak.

## Static NES-VMC and frozen orbital derivatives

The first-order He example trains five states directly from the nuclear geometry and
evaluates 1,201 frequencies from 0.75 to 1.05 Ha at $\eta=0.003$ Ha.
The following short run uses 1,024 joint walkers and 10,000 energy updates.

```bash
uv sync --package jaqmc-contrib-lit
source .venv/bin/activate
jaqmc lit run --yml contrib/lit/examples/he/config/nes.yml \
  lit.nes.walkers=1024 lit.nes.steps=10000 workflow.save_path=runs/he_nes_pilot
```

The YAML sets the proposed larger budget of 20,480 walkers and 50,000
updates. Each walker contains $K$ complete electron configurations.
`lit.nes.system` defines an all-electron molecule in the same format
as {class}`~jaqmc.app.molecule.config.MoleculeConfig`. The target spin
is $|M_S|$. The He preset uses a spin penalty of 1 Ha. The default
`lit.nes.spin_penalty=0` gives the physical energy trace.

### Static training and ground-state inference

A shared two-stream FermiNet supplies 64 single-electron and 16 pair
features per layer. Each state has separate spin-block orbital weights,
biases and exponential envelopes. PySCF supplies ordered HF targets
for orbital regression. For singlet targeting, the occupation list
covers distinct spatial promotions first. The He preset includes the
ground configuration and four singly excited configurations.

For $F_{ia}=\psi_a(R_i)$ and $G_{ia}=(H+\lambda S^2)\psi_a(R_i)$,
the Metropolis sampler moves one row at a time with density proportional
to $|\det F|^2$. Adam uses the sample covariance gradient
$2\operatorname{Cov}(\mathrm{Tr}(F^{-1}G),\nabla\log|\det F|)$.
The training objective depends only on the static Hamiltonian and
target spin. The determinant ensemble follows
[Pfau et al., Science 385 (2024)](https://doi.org/10.1126/science.adn0137).

The workflow saves the frozen parameters and trace history in
`nes_network.npz`. Setting `lit.nes.checkpoint` to this file repeats the
physical inference and response integration with the saved network.
By default a fresh ensemble with density proportional to $\sum_a|\psi_a|^2$
estimates the physical Hamiltonian, overlap and spin matrices.
The lowest root with $\langle S^2\rangle$ within $S+1$ of $S(S+1)$
defines $g$ and $E_0$. The archived spin and variance diagnostics
measure how well this approximate root represents the ground state.

### Symmetry projection of a frozen network

Two-electron systems with one electron of each spin support an exact
spatial singlet projection. The following comparison keeps the same
ten-state checkpoint for both response calculations.

```bash
for sector in singlet singlet_odd; do
  jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
    lit.nes.checkpoint=runs/he_nes_second/nes_network.npz \
    lit.nes.projection="$sector" lit.nes.diagnostic_samples=65536 \
    workflow.save_path="runs/he_$sector"
done
```

The default `lit.nes.projection=none` leaves the amplitudes unchanged.
With `singlet`, the spatial amplitude for fixed spin labels is
$P_s f(r_1,r_2)=[f(r_1,r_2)+f(r_2,r_1)]/2$. For an inversion-symmetric nuclear geometry
with charge center $R$, `singlet_odd` also projects under simultaneous inversion
$I_R:r_i\mapsto 2R-r_i$. Ground inference uses $(1+I_R)P_s/2$ and
the response uses $(1-I_R)P_s/2$. The exact dipole center is $2R$,
so each source $(2R_q-r_{1q}-r_{2q})g$ is odd. This projection fixes
spin and parity and leaves the orbital angular momentum unrestricted.

The spin penalty still applies only during training. Default inference
samples the original state mixture and solves for the physical ground in
the projected span, dropping numerically null overlap directions.
`raw_energies` and `raw_spins` describe this ground sector and may
have fewer entries than the checkpoint has states. The response-sector
projection is applied to the pilot states and both derivative orders
before evaluating the coordinate Laplacian, selection and integration.
Contraction with the orbital weights therefore recovers response-sector
states, which can have different parity from the ground.

The spectrum archive records `projection`. Each projection has its
own ground estimate, pilot ranking and integration density. Within a
run all derivative prefixes share the same samples. Across runs the
same seed and sample counts do not imply identical configurations.

### Frozen derivative basis

The columns are the centered sources $\Phi_q=(D_q-\langle D_q\rangle)g$
and all first derivatives of the raw amplitudes with respect to their
final linear orbital weights and biases. With $K$ states, $d$ determinant
products per state, $N$ electrons and width $M$, the derivative count
is $KdN(M+1)$. For He this gives 650 derivatives and one $z$ source.
The contractions of these derivatives with the original orbital weights
recover the raw states. Their overlap determines the retained rank.

The full coordinate Laplacian acts on each column, including the term
$(D_q-\langle D_q\rangle)(H-E_0)g$ in the source action.
The default integration density combines the ground, the mean of the scaled
squared column amplitudes, and a normalized guide covering nuclei,
electron pairs and diffuse regions. All columns use the same draw and
inverse square root density weight. The ground norm fixes the common
scale. Two independent fits each use `lit.response.fit_samples` draws.

Each fit protects the source span, projects it out of the derivatives,
normalizes the complement by column norm and discards overlap modes
below the relative `lit.nes.rank_tolerance` cutoff. One diagonalization
of the symmetrized projected $H-E_0$ gives Ritz shifts $\epsilon_n$ and
transition dipoles $t_{nq}$. At any requested frequency,

$$
L_{B,q}(\omega;\eta) =
\sum_n \frac{|t_{nq}|^2}{(\epsilon_n-\omega)^2+\eta^2}.
$$

In `lit_spectrum.npz`, `fit_projected_lit` and `refit_projected_lit`
store these sums. New frequencies can be evaluated from the saved
energies and dipoles. The corresponding coefficients and residuals
must be reevaluated at each new shift. The archive contains the fitted
Ritz vectors and each blind group's overlap, action and squared-action
matrices for this purpose. For example, the first fit on a finer He grid
can be evaluated directly from the archive.

```python
import numpy as np

with np.load("runs/he_nes_pilot/lit_spectrum.npz") as spectrum:
    energy = spectrum["fit_energies"]
    dipole = spectrum["fit_dipoles"][:, 0]
    omega = np.linspace(0.75, 0.81, 601)
    z = omega + 1j * spectrum["eta"]
    amplitudes = dipole[:, None] / (energy[:, None] - z)
    projected_lit = (abs(amplitudes) ** 2).sum(axis=0)
```

### Second-order screening

The ten-state He preset compares the same frozen network at several
dimensions. A single-level trial can reuse an existing ten-state,
single-determinant checkpoint.

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
  lit.nes.checkpoint=runs/he_nes_second/nes_network.npz \
  'lit.nes.second_order_columns=[512]' workflow.save_path=runs/he_nes_512
```

The checkpoint must match the molecule, spin populations and architecture.
For a fresh calculation, omitting the checkpoint runs HF initialization
and static optimization. The ten-state preset saves intermediate
`nes_network_010000.npz` and `nes_network_020000.npz` snapshots at the
updates listed in `lit.nes.save_steps` when they precede the final update.
Each snapshot contains a frozen wavefunction and its training history.
The final file is `nes_network.npz`.

Each mixed amplitude derivative replaces **two distinct orbital rows**
in the same state and determinant. Replacements in the same spin block
act on the same determinant. Opposite-spin replacements act on separate
factors. Repeating a row or crossing states or determinants gives zero.
The enumeration uses one ordering of each pair and retains both feature
indices, including the bias. There are $Kd\binom{N}{2}(M+1)^2$ candidates.
With one electron per spin, a selected entry is simply

$$
b^{(2)}_{ak;\mu\nu}
= (e^{ak\uparrow}_{11}\chi_{\mu 1})
  (e^{ak\downarrow}_{11}\chi_{\nu 2}).
$$

Coordinate derivatives act on both factors, including their dependence
on all electrons. Contracting the second feature index with the original
row weights recovers the corresponding first derivative. This identity
also holds at nodes. For ten-state He the bias-inclusive dictionary has
1,300 first derivatives, 42,250 second derivatives and one $z$ source.

The default pilot density combines the ground, the source mean, the original
state mean and the positive diffuse guide, with individual norm scales.
On `lit.nes.pilot_samples` fresh configurations the implementation forms
the column-normalized graph matrix $[V; W/E_*]$ with $E_*=1$ Ha, where
$V$ and $W$ are the values and shifted Hamiltonian actions divided by the
square root of the actual pilot density. Pivoted QR protects the source
span and independent first-order directions. Each successive second
derivative maximizes the remaining orthogonal length. Selection stops
at the largest requested count or the `lit.nes.screen_tolerance` threshold.
This step uses neither frequency nor width. The rectangular pilot matrix
is generated in sample batches and cached for pivoting. For 8,192 samples
the He cache takes about 5.7 GB in double precision before device copies
and workspace. No square matrix of all 43,551 columns is allocated.

The default ten-state prefixes are `[512, 1024, 2048]`. An empty list
disables second derivatives. For Markov chains the largest selected set
defines the density shared by all prefixes. Both independent fits use
the same selected columns. In each fit the first-order space is truncated
first. Each new block is projected against the retained span, normalized
and truncated separately. The smaller spaces are therefore nested even
when overlap truncation removes directions. By default each prefix gets one
diagonalization per fit for the entire frequency grid.

The archive records `second_indices` in pivot order, with zero-based state,
determinant, row pair and feature pair as listed in `second_index_columns`.
Rows are numbered across both spin blocks, spin up first. The last
feature is the bias. `graph_pivot_residual` and `graph_protected_rank`
describe the pilot selection. `stage_names` and `stage_second_order_columns`
identify the paired stages, ordered by increasing prefix. The largest
space keeps the `fit` and `refit` keys. The first-order and intermediate
results use prefixes such as `first_fit` and `second_512_fit`. All fits
of one sample pool share leading submatrices of its archived overlap
and action matrices. Spectra, spin diagnostics and held-out residuals
are available for every stage.

### Resolving an isolated peak

A frozen ten-state He checkpoint supports a calculation limited to the
first dipole line. The following example uses the 0.750 to 0.810 Ha window
and the original half-width of 0.003 Ha. It requires no reference spectrum.

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes_second.yml \
  lit.nes.checkpoint=runs/he_nes_second/nes_network.npz \
  lit.nes.projection=singlet_odd lit.nes.integration=atomic_sobol \
  lit.nes.folded_spectrum=true 'lit.nes.diagnostic_omega=[]' \
  lit.omega.minimum=0.75 lit.omega.maximum=0.81 lit.omega.points=241 \
  workflow.save_path=runs/he_nes_peak
```

With finite samples, a reliable action on a near eigenstate can coexist
with large errors in the reverse matrix elements of high-variance
derivatives. Symmetrizing both estimates gives them equal influence.
The [VMC linear method](https://doi.org/10.1063/1.2437215) discusses
this sampling issue. The optional filter uses the
[folded spectrum](https://doi.org/10.1021/acs.jctc.3c01378) to restrict
the final Hermitian solve.

Let $V$ and $W$ denote the weighted columns and their $H-E_0$ actions.
For grid midpoint $c$ and half-span $b$, each overlap-truncated parent
basis $U$ satisfies $U^T V^T V U=I$. The filter retains eigenvectors
with eigenvalues at most $b^2$ in

$$
U^T (W-cV)^T(W-cV) U .
$$

This criterion includes the action outside the parent span. A normalized
mode must have a sum of energy variance and squared detuning no larger
than $b^2$. The selected span and all original sources undergo a joint
Rayleigh-Ritz solve with the physical Hamiltonian. The pole positions
come from that solve. The Lorentz half-width $\eta$ enters the response
after selection. If no mode survives, a warning identifies the source-only
result. Each prefix is filtered independently, so the final small spaces
need not be nested. Window selection can bias a line near a boundary.
Checking shifted windows and the independent residual remains important.
This procedure targets an isolated line and gives no accuracy guarantee
for other frequencies or the full driven equation.

With `lit.nes.folded_spectrum=true`, the grid must span a nonzero interval.
Each prefix has `fit`, `refit` and `pooled` stages. Equal-sized fitting
pools contribute equally to the pooled overlap, action and shifted Gram
matrices before truncation. The archive stores `folded_center`,
`folded_half_width`, the `*_shifted_gram` matrices, `*_parent_rank` and
the selected `*_folded_values` in squared Hartree. The last pooled
model supplies `signed_lit` from the independent validation groups.
The acceptance test checks all three final models. The two separate
fits measure sensitivity to matrix sampling.

For two-electron atoms, `lit.nes.integration=atomic_sobol` uses a fresh
scrambled Sobol sequence for ground inference, the screening pilot,
each fit and each validation group. A random electron has density
$p_a(\mathbf r)=a^3\exp(-a|\mathbf r-\mathbf R|)/(8\pi)$ with $a=2Z$.
The other uses an equal mixture of rates $a$, $a/2$, $a/4$ and $a/8$.
Weights use the full density averaged over both electron assignments.
Powers of two preserve Sobol balance. Markov-chain settings and
`tail_weight` only affect the default `mcmc` integration. Static training
uses the same determinant ensemble in both cases.

### Training a neural dipole response across a band

The He comparison starts from two ten-state NES checkpoints. Only the
initial HF regression targets differed between their training runs.

```bash
data=contrib/lit/examples/closed_shell/nes_packets
for label in dz tz; do
  jaqmc lit run --yml contrib/lit/examples/he/config/nes_packets.yml \
    lit.nes.checkpoint="$data/checkpoints/$label.npz" \
    workflow.save_path="runs/packets/${label}_trained"
done
python "$data/audit.py"
```

The audit checks the archived spectra. Fresh runs can be collected with
the instructions in {ghsrc}`contrib/lit/examples/closed_shell/nes_packets`.
Omitting the checkpoint trains from geometry. In this mode
`lit.nes.hf_basis` supplies the initial orbital regression only.
All later energies, actions and transition moments use electronic
configurations and coordinate derivatives. The response calculation has
no orbital basis cutoff. Initialization can still influence finite
training, so basis sensitivity and spectral accuracy need separate tests.

#### Why change the objective after NES training?

For trial columns $B$, the static determinant ensemble minimizes
$\operatorname{Tr}[(B^\dagger B)^{-1}B^\dagger HB]$. This targets the
lowest subspace and is invariant under nonsingular rotations of its
columns. Mixing a retained eigenstate $i$ with an omitted orthogonal
eigenstate $j$ by angle $t$ costs $(E_j-E_i)\sin^2 t$. Small gaps
therefore weaken the penalty. A rotation inside the retained space costs
nothing and leaves the exact projected spectrum unchanged. The trace
provides little information about a dipole transition into an omitted
state. Continuum wave packets can be targeted directly at positive
broadening.

Write $A=H-E_0$, $Q_s=(A-s)^2+\eta^2$ and let $\Phi$ be the centered
dipole source. The correction-vector functional of
[Jeckelmann (2002)](https://doi.org/10.1103/PhysRevB.66.045114) gives

$$
L(s,\eta)=\max_u\left[2\operatorname{Re}\langle\Phi,u\rangle
       -\|(A-s)u\|^2-\eta^2\|u\|^2\right].
$$

The unique optimizer is $Q_s^{-1}\Phi$. Its error in the $Q_s$ norm
squared equals the loss in objective value. Equivalently a rank-one
generalized eigenproblem selects the lowest quotient
$\langle u,Q_su\rangle/|\langle\Phi,u\rangle|^2$. This suppresses
directions with vanishing dipole strength. It also gives a
square-integrable target inside the continuum.

For weighted network columns $V$ and their physical actions $W=AV$,
the optimal readout is $c_s=G_s^{-1}b$ with

$$
G_s=(W-sV)^\dagger(W-sV)+\eta^2 V^\dagger V,
\qquad b=V^\dagger\Phi.
$$

Each Adam update minimizes the negative mean log of
$b^\dagger c_s/\|\Phi\|^2$ over `packet_shifts` uniformly spaced
locations and requested polarizations. The gradient holds the optimal
coefficients fixed in the quadratic functional. A diagonal regularizer
scaled by `rank_tolerance` stabilizes the solve. The full action includes
components outside the learned space. Only exact integration gives a
variational lower bound, and the value optimized during training is
distinct from the independently measured final LIT.

#### Neural representation and verification

Positive `lit.nes.packet_width` enables a sine layer on electron distances,
the charge-weighted mean and variance of distances to the nuclei, and
opposite-spin pair distances. Positive exponential gates localize each
unit. One third of the layer starts with diffuse decays. The scalar
features of the compact part augment the selected ground root with a
variational readout. Multiplying by charge-centered electron coordinates
gives the vector features for the response. Signed minors of the frozen
reference determinant enforce like-spin antisymmetry. Fully polarized
systems use single replacements. In a two-electron singlet both minors
are unity. Spin purity needs separate verification for larger systems.

The response hidden parameters train on `pilot_samples` independent
Sobol configurations with a cosine learning-rate schedule starting at
`packet_rate`. Setting `packet_steps=0` freezes the initial features.
The archive stores their initial parameters as `packet_initial`, trained
parameters as `radial_odd`, ground features as `radial_even`, and the
training shifts and losses as `packet_omega` and `packet_loss`.
The optimizer retains one shared network for all frequencies. Its
training cost for $P$ features, $B$ pilot samples, and $J$ shifts is
$O(BP^2+JP^3)$ per step in addition to neural field evaluation and
differentiation. Convergence at a fixed accuracy is empirical.

This mode uses `molecular_sobol` or `atomic_sobol`, with
`radial_order=0`, `krylov_steps=0`, empty `envelope_scales` and
`second_order_columns`, and folding disabled. After optimization the
existing real-space workflow performs two independent fits, a pooled
fit, and fresh validation. The pooled blind norm and full residual are
the primary outputs. The example also explores rational continuation
of the pooled poles as a separate scalar diagnostic. That estimate
has no independently validated solution of the driven equation.

### Molecular response from frozen states

The two examples start from the nuclear geometry and train ten NES states.
Adding the checkpoint override below skips training. Each configuration
builds one response space for the full frequency grid.

```bash
jaqmc lit run --yml contrib/lit/examples/closed_shell/nes_h2.yml \
  lit.nes.checkpoint=contrib/lit/examples/closed_shell/nes_molecules/h2_network.npz \
  workflow.save_path=runs/h2_response
jaqmc lit run --yml contrib/lit/examples/closed_shell/nes_lih.yml \
  lit.nes.checkpoint=contrib/lit/examples/closed_shell/nes_molecules/lih_network.npz \
  workflow.save_path=runs/lih_response
```

With `lit.nes.krylov_steps=0`, the default empty `lit.nes.envelope_scales`
and zero `lit.nes.radial_order` and `lit.nes.packet_width` select the derivative basis. Enabling either extension retains the frozen
states and replaces the uncontracted derivative basis. These examples
leave `folded_spectrum` disabled and `second_order_columns` empty. Both
extensions preserve the size of the trained ensemble.

#### Diffuse orbital replacements

Each scale $0<s<1$ replaces orbital decay rates $\alpha$ by $s\alpha$
in a copy of the spin blocks, with the original learned weights and
features. For each frozen state let $F$ combine the signed determinants
of its spin blocks $M$ and let $M_s$ denote the diffuse copy. The additional
column is

$$
\left.\frac{d}{dt} F(M+tM_s)\right|_{t=0}.
$$

Multilinearity gives the sum over all single electron-column replacements.
The derivative uses no matrix inverse and remains defined at a node.
The archive stores the scales. Raw response columns are ordered by
source axis, original projected states, then states for each scale in
configuration order. The H₂ input adds 30 such columns.
Setting `lit.nes.radial_order=0` in either example isolates this
network-based extension and keeps the original ground estimate.

#### Correlated pair replacements

Positive `lit.nes.radial_order` requires opposite spins and Sobol
integration. In the first determinant of the first network state,
replace the last orbital of each spin by a correlated pair. For each
up electron $i$ and down electron $j$, the product of their signed
row cofactors multiplies both assignments of the pair function. The
other electrons retain the learned orbitals. This construction preserves
antisymmetry within each spin block. The two cofactors are unity for
a single up and a single down electron. General spin purity still
requires independent checks.

For charges $Z_A$ at $R_A$, define $w_A=Z_A/\sum_B Z_B$, the center
$C=\sum_A w_A R_A$, distances $d_{iA}=|x_i-R_A|$, mean distance
$s_i=\sum_A w_A d_{iA}$ and spread $t_i=\sum_A w_A(d_{iA}-s_i)^2$.
Multicenter basis functions use

$$
e^{-a s_i-b s_j}(a s_i)^n (b s_j)^m |x_i-x_j|^k t_i^l t_j^h .
$$

The response multiplies each product by the selected component of
$x_i-C$ or $\sum_A w_A(d_{iA}-s_i)(R_A-C)$. For the diffuse products
$b=\sum_A w_A Z_A$ and $a=2b/2^j$ for $0\le j\le 5$. The archive records
the full tuples $(a,b,n,m,k,l,h,v)$, with $v=0,1$ selecting the vector.
Scalar products refine the initial ground by Rayleigh-Ritz. The code
recomputes the dipole center from this refined ground unless symmetry
fixes it. Noncentrosymmetric systems such as LiH use `projection=none`.
The choice of spectator determinant and the degree cutoff are
approximations that can affect transfer to larger systems.

#### Molecular quadrature

`lit.nes.integration=molecular_sobol` draws each electron around a
uniformly chosen nucleus. Compact draws have spatial density
$a^3 e^{-a r}/(8\pi)$ with $a=2Z_A$. One uniformly chosen electron
uses an equal mixture of eight rates $a/2^j$, $0\le j\le 7$.
If $p_c$ and $p_d$ are the respective densities averaged over nuclei,
the full density used for every weight is

$$
q(X)=\prod_i p_c(x_i)\,\frac{1}{N}\sum_i\frac{p_d(x_i)}{p_c(x_i)} .
$$

This proposal covers all geometries but can give very low effective
sample sizes for several diffuse electrons. The archive reports
`blind_importance_ess`, two independent fits, a pooled fit and the
full equation residuals. The [molecular benchmark](https://github.com/YuleZhang936/jaqmc_now/tree/main/contrib/lit/examples/closed_shell/nes_molecules)
compares the measured spectra with independent finite-basis calculations.

#### Distinguishing a coefficient error from a missing response direction

For the final real-space NES model the archive splits the independent
equation residual using the pooled validation metric. The projector $P$
is onto the **retained** Ritz space, including the dipole sources. The
sampled action $T=V^\dagger W$ need not be symmetric. With $V$ the
retained fields, $W=(H-E_0)V$, $S=V^\dagger V$ and $K=W^\dagger W$,

$$
F=K-T^\dagger S^{-1}T,\qquad
\ell^2=\lambda_{\min}(F,S).
$$

For $X=Vc$, the squared relative residual is the sum of
`in_space_residual` squared and `out_of_space_residual` squared. The
latter is $c^\dagger F c/\|\Phi\|^2$. `minimum_action_leakage` is
$\ell$ in Ha and `leakage_residual_floor` is
$\ell\sqrt{L}/\|\Phi\|$ at each measured norm squared $L$.
A floor above 0.01 excludes *every* coefficient choice at that norm in
the sampled space. A small floor gives no assurance about a particular
peak. These are finite-sample diagnostics. An unresolved metric or a
missing source disables the split and leaves the direct residual intact.

#### Molecular orbital Krylov control

The following calculation reuses the frozen network and expands the
dipole response with a separate orbital Hamiltonian. It can help isolate
the effects of the orbital basis, the finite response space and the NES
initialization.

```bash
base=contrib/lit/examples/closed_shell
jaqmc lit run --yml "$base/nes_h2.yml" \
  lit.nes.checkpoint="$base/nes_molecules/h2_network.npz" \
  lit.nes.radial_order=0 'lit.nes.envelope_scales=[]' \
  lit.nes.krylov_steps=260 lit.nes.response_basis=aug-cc-pvtz \
  lit.nes.diffuse_layers=2 lit.response.fit_samples=131072 \
  lit.response.blind_samples=65536 workflow.save_path=runs/h2_krylov
python "$base/nes_molecules/krylov.py" runs/h2_krylov runs/h2_control.csv
```

The control uses two independent Sobol estimates of the overlaps of
the frozen NES amplitudes with orthonormal spin determinants. The
pooled fit averages the two overlap estimates. In each fit a single
Davidson ground refinement starts from the lowest projected NES
combination. The centered dipoles of this refined ground generate
one block Krylov space for all requested axes,

$$
\mathcal K_m=\mathrm{span}\{\Phi,A\Phi,\ldots,A^{m-1}\Phi\},
\qquad A=H_{\mathrm{orb}}-E_{0,\mathrm{orb}} .
$$

Here $m$ is `lit.nes.krylov_steps`. Each new block is orthogonalized
against all preceding blocks. The independent projected NES response
directions augment this span after removal of the ground component.
The grid and half-width enter only when evaluating the resulting poles
and checking the residual. For the underlying Lanczos formulation of
the LIT see [Marchisio et al.](https://arxiv.org/abs/nucl-th/0202009).

`response_basis` defaults to `hf_basis`. Each optional `diffuse_layers`
step divides the smallest existing s and p primitive exponents by three
and adds uncontracted shells on every nucleus. `frozen_core` fixes that
many lowest orbitals as doubly occupied. `active_orbitals` selects the
next orbitals, with zero selecting all remaining ones. The algorithm
uses a common spatial orbital basis and fixed spin populations. It does
not enforce a total spin or spatial irrep during orbital refinement.
The PySCF determinant indexing here supports up to 63 active orbitals.
For $a$ active orbitals and $n_\uparrow,n_\downarrow$ active electrons
the dimension is $\binom{a}{n_\uparrow}\binom{a}{n_\downarrow}$.
Above 4,096 determinants, direct Hamiltonian contractions save dense
matrix storage. The projected states, Krylov vectors and quadrature
batches still scale with determinant count. Larger molecules can
require a restricted active space. Its convergence needs a separate check.

`pooled_projected_lit` and `pooled_finite_residual` use this orbital
Hamiltonian. Each blind group independently evaluates the determinants
and their all-electron Laplacians at electron coordinates, including
the frozen core. `equation_relative_residual` uses the physical Coulomb
potential and the full centered position source. `norm_lit` is the
blind norm estimate. `stage_ground_validation` gives the energy shift,
second moment about the fitted energy and ground effective sample size.
Only the real-space measurements enter the usual acceptance criteria.
The control script repeats the orbital calculation from a Hartree–Fock
determinant with no NES augmentation. Agreement with this control limits
what can be attributed to the network.

### Shared radial response for two-electron atoms

The helium preset reads the frozen ten-state network and evaluates one
response model across the entire band. The input path is relative to
the repository root.

```bash
jaqmc lit run --yml contrib/lit/examples/he/config/nes_radial.yml \
  workflow.save_path=runs/he_radial
```

For a single nucleus the original two-electron examples use
`singlet_odd` with `atomic_sobol`. Here $p$ is `lit.nes.radial_order`.

Let $y_i$ be the displacement of electron $i$ from the nucleus,
$r_i=|y_i|$ and $u=|y_1-y_2|$. The product for either electron assignment is

$$
F_{ij}(a,b,n,m,k)=
  e^{-a r_i-b r_j}(a r_i)^n(b r_j)^m u^k .
$$

The even ground correction mixes the selected NES ground with
$F_{12}+F_{21}$ for $a=Z/2,Z/4$, $b=Z$, $n=2,\ldots,p+1$ and $m=k=0$.
One small Rayleigh-Ritz solve fixes the corrected ground $g$ and its
energy $E_0$. The dipole source for axis $q$ is $-(y_{1q}+y_{2q})g$.
In addition to the sources and projected odd network states, each axis
contributes $y_{1q} F_{12}+y_{2q} F_{21}$. These channels have two parts.

- Diffuse products have $a=Z/2^j$ for $0\le j\le 5$, $b=Z$,
  $0\le n\le p+1$ and $m=k=0$.
- Correlated products have $1\le n+m+k\le p$ and
  $(a,b)=(Z/2,Z),(Z,Z/2),(Z/4,Z)$. Duplicate tuples enter once.

Explicit dependence on $u$ follows the Hylleraas approach to
[helium Rydberg states](https://journals.aps.org/pra/abstract/10.1103/1dbh-rjjn).
The fixed exponents and truncation above are choices for this solver.
Sobol integration extends the diffuse mixture to eight rates $2Z/2^j$,
$0\le j\le 7$. No reference transitions enter the solve.

For $V$ the weighted response columns and $W=(H-E_0)V$, each fit
stores $S=V^T V$, $T=V^T W$ and $K=W^T W$. The pooled model averages
each matrix over the two independent fits. After source-preserving
rank truncation, let $Q^T S Q=I$ and choose the columns of $Q$ to
diagonalize $Q^T K Q$ in ascending order. In $M=Q^T T Q$ the sampled
off-diagonal estimates can differ. The extended solver mirrors the lower
triangle, using the action on the column with smaller norm $\|WQ_j\|$.
Ties use the average. This sampling heuristic agrees with ordinary
Galerkin projection for symmetric $T$. The resulting real symmetric
matrix supplies the poles for every frequency and width. Independent
validation still uses the full unsymmetrized action.

The archive stores the exponent and power tuples in `radial_even` and
`radial_odd`. The first entry of `radial_ground_coefficients` multiplies
the original NES ground given by `ground_coefficients`. The remaining
entries multiply the even products. For $p=4$ the helium calculation
has eight ground corrections and 130 radial response columns per axis.
The [benchmark and ablations](https://github.com/YuleZhang936/jaqmc_now/tree/main/contrib/lit/examples/closed_shell/nes_he)
compare peak heights and full equation residuals separately. A finite
set of diffuse functions can produce spurious peaks near the ionization
threshold and in the continuum.

### Independent checks

At each frequency in `lit.nes.diagnostic_omega`, an additional sample of
`lit.nes.diagnostic_samples` configurations fits minimum-residual
coefficients. For the retained Ritz vectors $U$, the solver minimizes
$\|(W-zV)Uy - VJ\|$ by QR reduction and SVD with relative cutoff
`lit.nes.rank_tolerance`. The in-sample estimate is saved as
`diagnostic_fit_residual`. The same independent validation groups measure
the resulting `diagnostic_residual` and `diagnostic_norm` for every stage,
frequency and axis. This comparison isolates the effect of the coefficient
solver within the retained space. The reported Galerkin spectrum and its
acceptance check still use the original projected coefficients.


For $A=H-E_0$, $z=\omega+i\eta$, fixed coefficients $c$ and raw fields
$V=B/\sqrt{\Pi}$, $W=AB/\sqrt{\Pi}$, the independent check measures
$\|Wc-V(zc+e_q)\|/\|Ve_q\|$. Near cancellation the live calculation
evaluates the residual directly on the weighted fields.
`stage_norm` and `stage_residual` have axes fit, frequency and polarization.
By default `signed_lit` exposes the second fit's independently measured
norm to the inversion workflow. Group errors are conditional on fixed fit coefficients.
The two fits reveal additional variation from matrix sampling.

`independent_metric` evaluates the first fit's Ritz overlap in the second
pool. `ground_validation` contains the ground energy shift, squared defect,
spin expectation and overlaps with the centered sources. The two
`*_validation_ritz` arrays give per-group norms, spin expectations and
spin defects. `blind_importance_ess` measures weight concentration before
accounting for serial correlation. The internal 1% residual and 2%
resolvent-bound checks below apply to the inferred ground state.
Comparison with an external spectrum at matched width is a separate test.

## Frequency-trained Galerkin calculation

This solver uses a trained ground-state FermiNet checkpoint that also
supplies the nuclear geometry.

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
All stages use the requested width. The He example above covers the first
dipole peak near 0.77975 Ha with 41 Simpson nodes and 241 output frequencies
from 0.750 to 0.810 Ha at $\eta=0.003$ Ha. The full-band He benchmark in
{ghsrc}`contrib/lit/examples/closed_shell/he.yml` spans 0.750 to 1.050 Ha
with 201 Simpson nodes and 1,201 output frequencies.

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

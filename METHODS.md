# nekabl — post-processing methods

This note lists what every function computes, the formulas it uses and the
assumptions behind them. Function names are given as `module.function`.

## 1. Conventions

| Item | Convention |
|---|---|
| Axes | $z$ vertical; $x, y$ horizontal, periodic and statistically homogeneous. |
| Nek5000 ($y$ up) | Proper rotation (no mirror, so Coriolis veering keeps its sign): $x\to x$, $y_{nek}\to z$, $z_{nek}\to -y$; $u\to u$, $v_{nek}\to w$, $w_{nek}\to -v$. Statistics are renamed and their signs flipped accordingly (`nek5000.rotate_name`). |
| Averages | $\langle\cdot\rangle$ = horizontal average (exact GLL quadrature) and time average. Fluctuations: $a' = a - \langle a\rangle$. |
| Pressure | Kinematic ($\rho = 1$ in the cases), as Neko and Nek5000 write it. |
| Raw vs. derived | `load_stats` returns raw moments $\langle uw\rangle$, $\langle uuw\rangle$ … (`raw`). `derive` returns physical quantities: upper case = means ($U, V, W, P, T$), the same letters = central moments ($uw = \langle u'w'\rangle$). |
| SGS sign | Neko stores $\langle 2\nu_t S_{ij}\rangle$ and $\langle\alpha_t\,\partial\theta/\partial x_i\rangle$. On reading they become SGS fluxes, $\tau_{ij} = -\langle 2\nu_t S_{ij}\rangle$ (`uw_sgs`, …) and $\langle u_i'\theta'\rangle_{sgs} = -\langle\alpha_t\,\partial\theta/\partial x_i\rangle$ (`wt_sgs`, …), so that resolved + SGS = total. |
| Buoyancy | $g$ and $\theta_0$ come from the case file (Boussinesq term), with defaults of 9.81 and 300. |

## 2. Reading data

**`stats.load_stats`** (Neko CSV files, `avg_direction = "xy"`)
- Column order follows the Neko statistics guide. The *basic* set has 11 fluid
  or 5 scalar statistics; the *full* set has 44 or 42. The set is detected
  from the number of columns.
- Each time stamp is the average over the window since the previous write.
  The first window starts at `start_time`, which is read from the case file.
  Window lengths are stored in the `window` coordinate.
- Neko writes element-interface heights twice; rows at the same height are
  averaged. The polynomial order is recovered from these duplicates:
  $n_{el} = n_{rows} - n_{unique} + 1$ and $N = (n_{unique}-1)/n_{el}$. The
  recovered order is accepted only if the heights match GLL points.
- Restart pieces (`fluid_stats0.csv`, `fluid_stats3.csv`, …) are concatenated
  in time and duplicate times are dropped.

**`fields.read_field` / `read_fields`** (fld files, Neko and Nek5000)
- Pure-numpy reader for header, endianness, element map, groups X/U/P/T/S
  and 2D/3D files. Elements are placed on the box lattice by their
  centroids. Nodes shared by several elements are **averaged**, as the
  gather–scatter does. The largest difference between the element copies of
  a node is stored in `attrs['interface_jump']`.
- Checked against `pymech.readnek` on the example: all 1.87·10⁶ nodal values
  (7 field files plus the sampling-height file, coordinates included) are
  identical, and every interface jump is 0. Nothing is lost.
- Limits: Cartesian box meshes only (elements may be stretched), no multi-file
  output (`nfiles > 1`).

**`stats.read_stats_fld` / `load_stats_fld`** (3D statistics in fld files)
and **`stats.read_nek5000_avg`** (Nek5000 `avg_all` output: `avg`, `rms`, `rm2`).
Both average horizontally with GLL weights and return the same raw format.

**`nek5000.load_stats`** (KTH-toolbox `sts` files, 2D spanwise-averaged or 3D)
- Each file is the time average over the window since the previous write (the
  module resets its accumulators); `window` = difference of the file times, the
  first window starts at 0.
- Averages over the remaining homogeneous direction(s) with the GLL weights,
  rotates to $z$ up, and maps the 84 variables of the case's `stat.f`
  (`KTH_FIELDS`: 1-44 moments and gradients, 45-54 $\langle\nu_{tot}\partial_j u_i\rangle$ and
  $\langle\nu_{tot}\rangle$, 55-68 temperature moments, $\langle\xi_{tot}\partial_i T\rangle$ and
  $\langle\xi_{tot}\rangle$, 69-71 wall stress, 72-84 second scalar = SGS TKE).
- SGS terms: $\tau_{ij} = -\langle\nu_{tot}(\partial_j u_i + \partial_i u_j)\rangle$
  and $\langle u_i'\theta'\rangle_{sgs} = -\langle\xi_{tot}\,\partial_i\theta\rangle$,
  where $\nu_{tot} = \nu + \nu_t$. `nut` $= \langle\nu_{tot}\rangle - \nu$, `alpha_t` likewise.
- The second-scalar statistics (72-84) are dropped by default: see the caveat in §7.
- `nek5000.read_step_series`: `diagnostics.dat` (time, $u_*$ from the wall torque, dt, CFL)
  and `wmles.dat` (time, wall heat flux, $L$ of the wall model) written every step.

**`case.read_case`** reads $g$, $\theta_0$, $\kappa$, $z_0$, $z_{0h}$, Pr, `h_index`,
the surface flux or temperature, $f = 2\Omega_z$, $U_g$, the LES model, and
the statistics settings. Named constants are resolved.
**`nek5000.read_par`** reads the `.par` file (`[_WMLES]`: $z_0$, $z_{0h}$, $\kappa$,
$\theta_0$, surface temperature), `SIZE` (order $N$) and the `.usr`
(`parameter(fcor=...)`, `ugeo`, `theta0`, `g`; the WMLES sampling height from
`user_set_sampling_height`) and the SGS-model constants of `tke.f`. The Coriolis
force of the `.usr` ($+f w$ in $x$, $-f(u-u_g)$ in $z$ with $y$ up) has the
sense of $f<0$ in the $z$-up frame, so `case.f = -fcor`. Anything else:
`Run(case=dict(...))`.
**`logfile.read_log`** parses the Neko log (step, $t$, CFL, $\Delta t$, Krylov
iterations and residuals, step and elapsed wall time, warnings, normal end)
and the Nek5000 log (step line and pressure iterations).

## 3. Spectral-element operations (`sem.py`)

| Operation | Method |
|---|---|
| Integral, average | GLL quadrature: $\int f\,dz = \sum_e \frac{h_e}{2}\sum_j w_j f_{e,j}$. This is exact for polynomials of degree $\le 2N-1$. |
| Derivative `ddz` | Element-wise GLL collocation derivative, with interface values averaged between neighbouring elements, as in Neko. Exact for polynomials of degree ≤ N; the test error is about 1e-13. |
| Interpolation `interp`, `at_height`, `to_uniform` | Lagrange polynomial of the element containing the point. This gives planes at exact heights and uniform grids for FFTs. |
| Fallback | If the coordinates are not GLL points, the code falls back to 2nd-order finite differences, trapezoidal weights and linear interpolation. |

## 4. Profiles (`profiles.py`)

**`time_average(raw, t0, t1)`**: $\overline{\langle a\rangle} = \sum_k \Delta t_k\langle a\rangle_k/\sum_k\Delta t_k$, using only windows that lie entirely in $[t_0, t_1]$.
Central moments (`moments="window"`, default since 0.4): the fluctuations
are taken about the mean of *each* statistics window, $a' = a - \langle a\rangle_k$,
and the window central moments are averaged,
$\overline{\langle a'b'\rangle} = \sum_k \Delta t_k\,(\langle ab\rangle_k - \langle a\rangle_k\langle b\rangle_k)/\sum_k\Delta t_k$
(the same for third/fourth moments, $\langle a\,\partial_z b\rangle$ and $e_{ij}$).
In a horizontally homogeneous LES the Reynolds average is the horizontal
mean; time averaging only improves the sampling. A slow drift of the mean
during $[t_0,t_1]$ (inertial oscillation of the wind, surface cooling, BL
growth) is therefore *not* turbulence. If the raw moments are averaged first
(`moments="global"`, the behaviour of 0.3), this drift
$\overline{\langle a\rangle_k\langle b\rangle_k} - \overline{\langle a\rangle}\,\overline{\langle b\rangle}$
adds to every variance. On the example cases that inflates $\langle\theta'^2\rangle$
by ×3.6 (stable Nek5000 case: surface cooling over 16000 s) and $\langle u'u'\rangle$
by ×2 (Neko convective case, still developing). Fluxes $\langle u_i'w'\rangle$
are hardly affected ($\langle w\rangle\approx 0$). Implementation: the averaged raw moments are
rebuilt as $\sum_{A\subseteq\{a,b,\dots\}} \overline{C(A)}\prod_{\notin A}\overline{\langle\cdot\rangle}$, so
that `derive` returns exactly the averaged window central moments (checked to round-off).
The window is the output interval of the statistics (`output_value` in Neko,
`iostep` of the KTH toolbox in Nek5000): a drift *within* one window still
counts, so windows should be short compared with the drift time scale.

**`Run.evolution(t0, t1)`** returns the derived profiles of every window in
$[t_0, t_1]$. With `evolution=` the profile plots (`plot_profiles`,
`plot_fluxes`, `plot_overview`, `plot_hodograph`, `plot_sgs`,
`plot_eddy_viscosity`, and `plot_similarity` with `similarity_evolution`)
draw them as thin lines behind the mean, coloured by the end time of the
window (`STYLE["evolution_cmap"]`, default viridis_r: yellow = first,
violet = last; colour bar on the right). The mean is then drawn in black.
One simulation only. In $z/z_i$ they use the $z_i$ of the mean profile, so a
growing BL shows as a shift (the similarity plot uses the $u_*$, $\theta_*$,
$L$, $z_i$ of each window). Budgets are not drawn per window, because
colour already identifies the term there.

Titles: profile figures made by the package carry the averaging window, the
number of windows and the output interval of the statistics
(`stats every ...`, a range when the windows differ, as in Nek5000 with a
variable time step: the KTH toolbox writes every `iostep` steps). `title=False`
removes it, a string replaces it.

**`derive(raw)`**:
- Means: $U, V, W, P, T$. Wind speed $M=\sqrt{U^2+V^2}$. Direction
  `wdir` $=(270^\circ - \mathrm{atan2}(V,U)) \bmod 360^\circ$ (meteorological,
  i.e. where the wind comes from, with $+y$ = north).
- Gradients: $\partial_z U$, $\partial_z V$, $\partial_z T$ (spectral). Shear $S=\sqrt{(\partial_zU)^2+(\partial_zV)^2}$, $N^2=\frac{g}{\theta_0}\partial_z T$, $Ri_g = N^2/S^2$.
- Central moments of any product, by inclusion–exclusion:
  $\langle\prod_i a_i'\rangle=\sum_{A\subseteq I}(-1)^{|I\setminus A|}\langle\prod_{i\in A}a_i\rangle\prod_{i\notin A}\langle a_i\rangle$.
  For example, $\langle u'u'w'\rangle = \langle uuw\rangle - 2U\langle uw\rangle - W\langle uu\rangle + 2U^2W$.
  This corrects `neko_utils`, which subtracted only the product of the means for third- and fourth-order moments.
- Gradient correlations, with horizontal homogeneity $\Rightarrow \langle\partial_x a\rangle = \langle\partial_y a\rangle = 0$:
  $\langle p'\partial_z u'\rangle = \langle p\,\partial_z u\rangle - P\,\partial_z U$, and
  $e_{ab}' = e_{ab} - \partial_z A\,\partial_z B$.
- $k = \frac12(\langle u'u'\rangle+\langle v'v'\rangle+\langle w'w'\rangle)$ (resolved). Skewness $S_a=\langle a'^3\rangle/\langle a'^2\rangle^{3/2}$ and kurtosis $K_a$ need the full sets.
- SGS and totals: `uw_tot = uw + uw_sgs`, `wt_tot = wt + wt_sgs`. Stress magnitude $|\tau|=\sqrt{uw_{tot}^2+vw_{tot}^2}$.
  $Ri_f = \frac{g}{\theta_0}\langle w'\theta'\rangle_{tot}/(\langle u'w'\rangle_{tot}\partial_zU+\langle v'w'\rangle_{tot}\partial_zV)$. $Pr_{sgs}=\langle\nu_t\rangle/\langle\alpha_t\rangle$.
- Bulk Richardson profile `Ri_b` $=\frac{g}{\theta_0}\frac{(T(z)-T(z_1))(z-z_1)}{M(z)^2}$ with $z_1$ the lowest grid point. `Ri_g` is masked where $S<1\%$ of its maximum and `Ri_f` where the shear production is $<1\%$ of its maximum (above the BL both are ratios of near-zero numbers).
- Cumulative mass transport (per unit density): with $\mathbf a=\mathbf u_g/|\mathbf u_g|$ and $\mathbf c=\hat{\mathbf z}\times\mathbf a$ (90° to the left of $\mathbf u_g$, towards low pressure for $f>0$), `Q_along(z)` $=\int_0^z(\mathbf u-\mathbf u_g)\cdot\mathbf a\,dz'$ and `Q_cross(z)` $=\int_0^z(\mathbf u-\mathbf u_g)\cdot\mathbf c\,dz'$ (trapezoidal cumulative integral). $\mathbf u_g$ comes from `case.u_geo`; if it is unknown, the wind at the top of the domain is used (`attrs['geostrophic']`).
- If the SGS TKE $e$ is available (field files, or scalar stats of the TKE scalar): `tke_res_frac` $= k/(k+\langle e\rangle)$.
- Assumption: only the deviatoric SGS stress is known (as in Neko). The normal SGS terms `uu_sgs` therefore exclude $\frac23 e$.

**`from_fields(fld)`** computes the same raw moments from snapshots, using
exact horizontal averages with equal weights per snapshot. With few
snapshots there is a large sampling error. Use it for quantities that are
not in the statistics (e.g. $e$, $\nu_t$).

## 5. Diagnostics (`diagnostics.py`)

All functions accept profiles with dimensions $(z)$ or $(time, z)$.

| Function | Definition / assumption |
|---|---|
| `abl_height('flux')` | Height of the minimum of $\langle w'\theta'\rangle_{tot}$ (convective BL). The grid-point minimum is refined with a parabola through its neighbours (robust on coarse grids). |
| `abl_height('gradient')` | Height of the maximum of $\partial_zT$ (Sullivan et al. 1998). |
| `abl_height('stress')` | $z(|\tau| = 0.05|\tau|_s)/0.95$ (Kosović & Curry 2000). Neutral/stable BL. |
| `abl_height('tke')` | First height above the TKE maximum where $k(+e)$ falls to 5 % of that maximum (ad hoc). |
| `abl_height('richardson')` | First height where $Ri_b=\frac{g}{\theta_0}\frac{(T(z)-T_0)\,z}{U^2+V^2} > 0.25$, with $T_0$ the temperature at the lowest point (Vogelezang & Holtslag 1996). |
| `scales` | $u_*=|\tau|_{z=0}^{1/2}$ (total stress at the wall node). $\langle w'\theta'\rangle_s$ = total heat flux at $z=0$. $\theta_*=-\langle w'\theta'\rangle_s/u_*$. $L=-u_*^3\theta_0/(\kappa g\langle w'\theta'\rangle_s)$. $w_*=(\frac{g}{\theta_0}\langle w'\theta'\rangle_s z_i)^{1/3}$ (0 if stable). Also $-z_i/L$, $z_i/w_*$, $u_*/|f|$. `zi_method='auto'` uses `flux` if $\langle w'\theta'\rangle_s>0$ and `stress` otherwise. |
| `timeseries` | `scales` per statistics window. Windows are short, so the values are noisy. |
| `similarity` | $\phi_m=\frac{\kappa z}{u_*}S$ and $\phi_h=\frac{\kappa z}{\theta_*}\partial_zT$, compared with MOST at $\zeta=z/L$ (`most.py`, same functions as the Neko wall model: Businger–Dyer with $\gamma=16$ for unstable; Beljaars–Holtslag for stable; $\phi_h(0)=Pr$). Only meaningful for $z \lesssim 0.1z_i$. |
| `wall_model_check` | Sampling height $h=z[h_{index}]$ relative to $z_0$, $z_i$ and $L$. Compares $u_*$ from the LES stress with $u_*$ from MOST applied to the *mean* wind at $h$; the two differ slightly because $\langle u_*(M)\rangle\ne u_*(\langle M\rangle)$. Also gives the LES wind vs. the MOST profile at the first points (log-layer mismatch). |
| `ekman_transport` | Layer-integrated transport $Q_\parallel,Q_\perp=\rho\int_0^{z_{max}}(\mathbf u-\mathbf u_g)\cdot(\mathbf a,\mathbf c)\,dz$ (exact GLL quadrature; default $z_{max}$ = domain top). Compared with the steady Ekman balance $f\hat{\mathbf z}\times\mathbf Q=-\boldsymbol\tau_s$, i.e. $\mathbf Q=\rho(\langle v'w'\rangle_s,-\langle u'w'\rangle_s)/f$ with the total surface stress (assumes stationarity, horizontal homogeneity, no stress at $z_{max}$; an inertial oscillation or a short run makes the two differ). Also the turning angle $\alpha$ between the wind at the first point above the wall (and at $z_i$) and $\mathbf u_g$ (counter-clockwise positive: $>0$ in the NH) and the meteorological directions. Run.timeseries contains these per window. |
| `surface_check` | Surface heat flux $q$, surface temperature $\theta_s$, $u_*$, $L$: LES statistics at the wall node (total flux/stress, temperature of the wall node) vs. `most.neko_wall_model` applied to the *mean* $M(h)$, $T(h)$. For a Neumann BC $q$ is prescribed and the model's heat law gives the implied $\theta_s$; for a Dirichlet BC $\theta_s$ is prescribed and the model gives $q$. Nek5000: the time-dependent surface temperature of the `.usr` (`wmles_surface_temp = ...`) is used. `plot_surface` adds the per-step output of the model: Neko log "Wall model diagnostics" (sums over the wall nodes divided by `Run.n_wall_nodes()` $=$ wall elements $\times(N+1)^2$) or Nek5000 `wmles.dat`. |
| `sgs_fraction` | $|\tau_{sgs}|/|\tau|$, $\langle w'\theta'\rangle_{sgs}/\langle w'\theta'\rangle_{tot}$ (masked where the total is < 2 % of its maximum), $e/(k+e)$, $Pr_{sgs}$. |
| `resolution` | Grid points in the BL and surface layer, first-point height, horizontal spacing, minimum resolved-TKE fraction (Pope: > 80 %). |
| `cfl_dt` | Largest $\Delta t$ giving the target CFL, with Neko's definition $\Delta t\max(|u|/\delta x+|v|/\delta y+|w|/\delta z)$, where $\delta$ is the local GLL spacing (centred inside elements, one-sided at element ends). |

## 6. Turbulence (`turbulence.py`)

**`tke_budget(prof, eps=None)`** — budget of the **total** (resolved + SGS) TKE
in horizontally homogeneous flow:

$$\partial_t(k+\langle e\rangle)=\underbrace{-\langle u'w'\rangle\partial_zU-\langle v'w'\rangle\partial_zV}_{\texttt{shear\_res}}\;\underbrace{-\tau_{13}\partial_zU-\tau_{23}\partial_zV}_{\texttt{shear\_sgs}}+\underbrace{\tfrac{g}{\theta_0}\langle w'\theta'\rangle}_{\texttt{buoyancy\_res}}+\underbrace{\tfrac{g}{\theta_0}\langle w'\theta'\rangle_{sgs}}_{\texttt{buoyancy\_sgs}}\underbrace{-\partial_z\tfrac12\langle w'u_i'u_i'\rangle}_{\texttt{turb\_transport}}\underbrace{-\partial_z\langle p'w'\rangle}_{\texttt{pres\_transport}}-\varepsilon+\dots$$

- The resolved→SGS transfer $\langle\tau_{ij}'S_{ij}'\rangle$ cancels in the
  total, which is why the total is the natural budget for wall-modelled LES.
  Coriolis does no work on TKE.
- The transports need the **full** fluid set. With *basic* they are reported
  as missing (printed and stored in `attrs['missing']`) and end up in the residual.
- $\varepsilon$ comes from `dissipation_from_fields`:
  - Deardorff model, exactly as in Neko: $l=\min(0.76\sqrt{e/N^2},\Delta)$ if $N^2>0$, else $\Delta$, and $\varepsilon=(0.19+0.74\,l/\Delta)\,e^{3/2}/l$.
  - Any other eddy-viscosity model: local equilibrium, $\varepsilon\approx 2\nu_tS_{ij}S_{ij}$.
  - The profile is horizontally averaged over the available snapshots.
- `viscous` term ($\nu\partial_z^2k-\nu\langle\partial_ku_i'\partial_ku_i'\rangle$): only with the full set and when $\nu$ is known. It is negligible in an ABL.
- `residual` $=-\sum$(available terms) = SGS transport + storage + whatever is missing.
- Check on the example case: with $\varepsilon$ from Deardorff the residual is small over most of the BL. This is an independent test of the SGS sign conventions.

**`heat_flux_budget`**: $\partial_t\langle w'\theta'\rangle=-\langle w'w'\rangle\partial_zT-\partial_z\langle w'w'\theta'\rangle+\frac{g}{\theta_0}\langle\theta'^2\rangle-\langle\theta'\partial_zp'\rangle$, with $-\langle\theta'\partial_zp'\rangle=-\partial_z\langle p'\theta'\rangle+\langle p'\partial_z\theta'\rangle$. Transport and pressure need the **full** scalar set. The residual is mostly molecular/SGS destruction (no SGS terms are available).

**`theta_variance_budget`**: $\partial_t\frac12\langle\theta'^2\rangle=-\langle w'\theta'\rangle\partial_zT\,[-\langle w'\theta'\rangle_{sgs}\partial_zT]-\frac12\partial_z\langle w'\theta'\theta'\rangle-\chi$. The transport term needs the full scalar set; the residual is $\approx-\chi$.

**`eddy_viscosity`**:
- $K_m=-(\langle u'w'\rangle\partial_zU+\langle v'w'\rangle\partial_zV)/S^2$, the stress projected on the shear. It is masked where $S < 2\%\,S_{max}$.
- $K_h=-\langle w'\theta'\rangle/\partial_zT$, masked where $|\partial_zT|<10^{-4}$ K/m (well-mixed layer, counter-gradient flux).
- $Pr_t=K_m/K_h$ where both are positive. Mixing length $l_m=\sqrt{K_m/S}$.
- Both are computed with total and with resolved fluxes, and compared with the model's $\langle\nu_t\rangle$ and $\langle\alpha_t\rangle$.

**`spectrum`**:
- Planes at exact heights are interpolated spectrally to a uniform periodic
  grid, and the plane mean is removed.
- 1D spectra along $x$ or $y$ are averaged over the other direction and over snapshots. One-sided, with $\sum E\,\Delta k$ = variance minus the variance of the line means.
- The radial spectrum is summed on rings of width $\Delta k=\max(2\pi/L_x,2\pi/L_y)$, with $\sum E\,\Delta k$ = variance. This normalisation was checked numerically.
- Cospectra are computed with `var2`. The premultiplied form $kE$ vs. $\lambda=2\pi/k$ shows the dominant scales.

**`autocorrelation`**: Wiener–Khinchin, $R=\mathcal F^{-1}|\mathcal F a'|^2$ normalised to $R(0)=1$. This is the circular correlation, which is exact for periodic domains. **`integral_length`** integrates $R$ up to its first zero crossing (linearly interpolated).

**`quadrant_analysis`** gives the fraction of $\langle a'b'\rangle$ and of the area in each quadrant (Q1: $a'>0, b'>0$, …). **`pdf`** gives the histogram of $a'/\sigma_a$ and its skewness.

**`most.neko_wall_model`** — offline replica of `src/wall_models/bcknd/cpu/most_cpu.f90` and `richardson_cpu.f90`:
- MOST: $Ri_b=\frac{g h}{\theta_h}\frac{\theta_h-\theta_s}{M^2}$ (Dirichlet) or $-\frac{g h}{\theta_h}\frac{q\,Pr}{\kappa^2M^3}$ (Neumann). $L$ by Newton on $Ri_b=Pr\frac hL\frac{\Psi_h}{\Psi_m^2}$ (Dirichlet) or $Pr\frac hL\frac1{\Psi_m^3}$ (Neumann), with $\Psi_m=\ln\frac h{z_0}-\psi_m(\frac hL)+\psi_m(\frac{z_0}L)$ (and $\Psi_h$). Then $u_*=\kappa M/\Psi_m$ and $q=\frac\kappa{Pr}u_*(\theta_s-\theta_h)/\Psi_h$. The reference temperature is $\theta_h$, not $\theta_0$.
- Richardson (Louis-type): regimes by $Ri_b$ ($|Ri_b|\le10^{-4}$ neutral). Stable: $u_*^2=\frac{\kappa^2M^2}{\ln^2(h/z_0)}\left(0.25+\frac{0.75}{1+4Ri_b}\right)$, $q=\frac{\kappa u_*}{Pr\ln(h/z_{0h})}\frac{\theta_s-\theta_h}{1+4Ri_b}$. Convective: $u_*^2=a^2M^2\left(1-\frac{2Ri_b}{1+c|Ri_b|^{1/2}}\right)$, $a=\kappa/\ln(h/z_0)$, $c=14.8a^2(h/z_0)^{1/2}$, $q=\frac{a_h^2}{0.74}M(\theta_s-\theta_h)(1-\dots)$ with $c_h=10.6a_h^2(h/z_{0h})^{1/2}$ (Pr fixed at 0.74 there).
- Two sign conventions in the Neko Richardson source look inconsistent, and nekabl uses the consistent form ($q>0$ upward, $q=C(\theta_s-\theta_h)$): (i) the *neutral* heat flux is coded as $\kappa u_*(\theta_h-\theta_s)/\ln(h/z_{0h})$, the opposite sign of the stable/convective branches and of the Dirichlet initial guess (only hit when $|Ri_b|\le10^{-4}$), and it has no $1/Pr$, unlike the stable branch, so $q$ jumps at the threshold (nekabl uses $\kappa u_*(\theta_s-\theta_h)/(Pr\ln(h/z_{0h}))$, the $Ri_b\to0$ limit of the stable branch); (ii) for the Neumann BC the surface temperature used for $L$ is $\theta_h-q\,Pr\ln(h/z_{0h})/(\kappa u_*)$, i.e. a surface colder than the air for an upward flux (only affects the logged $L$). Worth checking with the Neko developers.

## 7. Entrainment (`entrainment.py`)

All functions take `scalars=None` (every scalar, temperature included) or names / symbols
(`["co2", "temperature"]`). The inversion is always defined by the temperature.

- **Inversion height** $z_i$: minimum of the total heat flux (`method="flux"`, convective), or maximum of
  $d\langle\theta\rangle/dz$ (`"gradient"`; also the automatic fallback when the heat flux is nowhere negative).
  Both are always returned (`zi_flux`, `zi_grad`).
- **Entrainment zone** $[z_b,z_t]$: $z_b$ = highest zero crossing of the heat flux below $z_i$; $z_t$ = first height
  above $z_i$ with $|F_\theta|<f\,|F_\theta(z_i)|$ ($f$ = `frac`, 0.05). Alternative depth: FWHM of the gradient peak (`ez_grad`).
  The two depths differ: the first contains the flux-decay region, the second only the sharp interface.
- **Jump** $\Delta_c=c_{ft}(z_i)-c_{ml}$: $c_{ml}$ is the mean over $0.2$–$0.7\,z_i$; $c_{ft}(z_i)$ is a linear fit of
  the free atmosphere over $[z_t,z_t+0.3z_i]$ extrapolated to $z_i$ (so the result does not depend on the smoothing of the interface;
  `gamma_c` is the fitted gradient). `Delta_top_c` is the simpler $c(z_t)-c_{ml}$. A jump smaller than $10^{-3}$ of the profile range is NaN (no jump).
- **Entrainment flux** $F_e=\langle w'c'\rangle_{tot}(z_i)$ (resolved + SGS; `Fpeak_c` is the extreme in the EZ),
  **velocity** $w_e=-F_e/\Delta_c$, **ratio** $A=-F_e/F_s$ (the classical value for heat is 0.1–0.3), SGS share of $F_e$
  (`sgs_c`, a resolution check: it should be small), scalings $E=w_e/w_*$, $Ri_w=\frac g{\theta_0}\Delta_\theta z_i/w_*^2$,
  $Ri_u$ with $u_*$. Momentum uses $\langle u'w'\rangle$, $\langle v'w'\rangle$ and $\Delta U,\Delta V$: the stress at $z_i$ also
  contains shear production, so $w_e$ of momentum is an *effective* rate, and with $\Delta\approx0$ (geostrophic wind constant) it is NaN.
- **Budget** (`entrainment_budget`, needs $\geq 4$ statistics windows): $w_e=dz_i/dt+Dz_i$ and
  $F_e=F_s+\langle c\rangle(z_i)\,dz_i/dt-\frac d{dt}\int_0^{z_i}\langle c\rangle dz$ (Leibniz rule). Both neglect advection,
  forcing and sources/sinks of the scalar, and are only meaningful in a quasi-steady growing layer with output intervals short
  compared with the growth (in the spin-up of the example they disagree strongly: that is the physics, not a bug). The code is tested on a
  jump model whose fluxes are consistent with the profile evolution (error < 1 %).
- **Fields**: local inversion height $h(x,y)$ (maximum of $\partial\theta/\partial z$ per column, parabolic refinement; or the
  $\theta$ isosurface at the plane-mean value of $z_i$); `inversion_stats` gives mean, std and skewness (corrugation of the interface compared with the
  Eulerian EZ depth); `interface_composite` averages $c$ and $w'c'$ in $s=z-h(x,y)$ (no smearing of the interface by its own motion: its thickness
  and the flux across it are seen directly); `quadrants_at_inversion` gives the quadrant flux fractions of $w'c'$ at $z_i$.

## 8. Caveats

- `nek5000.KTH_FIELDS` is the order of the `stat.f` of the stable_16_TKE case
  (84 variables, checked variable by variable against the source and against
  the field files: $\langle u\rangle$, $\langle T\rangle$ agree with the snapshot means). Another
  `stat.f` needs another table: pass `fields_map=` (a warning is printed if the
  number of variables in the file differs).
- In that case `user_stat_trnsv` copies only the first scalar into `temp`, so the
  statistics of the second scalar (slots 72-84, the SGS TKE) are NOT the SGS TKE
  (they are piecewise constant per element and differ from the field `s1`).
  Copy `t(1,1,1,1,2)` too and rerun to get them; then use `Run(nek=dict(scalar2=True))`.
  Until then the SGS TKE comes from the field files (`rename s1 -> e`).
- SGS dissipation of the TKE model: `dissipation_from_fields` with the model of
  `tke.f` ($\theta_0=265$, $g=9.81$, $\Delta$ = `fields.elementwise_delta`, the largest GLL
  spacing per element, 5.23 m here, consistent with $\ell=\nu_t/(0.1\sqrt e)\approx 4.9$ m at the wall).
  In this case the reconstructed SGS-TKE equation does not close: $\int\varepsilon\,dz$ is about
  1.8 times the SGS production, so the total-TKE budget has a large residual
  near the wall. Candidates: the clipping $e\ge10^{-9}$ in `tke.f`, the high-pass filter acting on $e$,
  the gradient definition (element-wise `gradm1`). The budget plot shows this honestly.
- Time series and budgets inherit the sampling error of the averaging window.
  Budgets from *field snapshots* are much noisier than those from statistics.
- $u_*$ uses the stress at the wall node. With a wall model this is the SGS
  stress evaluated at the wall, which is close to, but not identical to, the
  imposed wall traction (see `wall_model_check`).

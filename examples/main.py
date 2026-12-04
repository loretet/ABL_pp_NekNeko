"""
main.py -- Full walkthrough of nekabl on a Neko ABL case (+ comparison with
other runs, e.g. Nek5000).

Run it as a script (python main.py) or cell by cell (# %% cells work in
VS Code, Spyder, PyCharm, Jupytext). Figures are saved in ./figures.
For a hands-off version of all of this:   nekabl-explore <case> [<case> ...]

The example case is a sheared convective boundary layer: Ug = 10 m/s,
surface heat flux 0.05 K m/s, f = 1e-4 1/s, MOST wall model, Deardorff SGS
model (with its SGS TKE transported as a scalar), stats from t = 1000 s.

Structure
    0. setup                    paths, plot style, the Run object
    1. summary                  case + log + files at a glance
    2. statistics               time-height evolution, choice of averaging window
    3. bulk diagnostics         u*, L, zi, w* in time; zi definitions
    4. mean profiles            wind, temperature, fluxes (resolved/SGS/total), variances
    5. surface layer & SGS      MOST similarity, wall-model check, SGS fractions
    6. turbulence (stats)       TKE / heat-flux / theta-variance budgets, K_m, K_h, Pr_t
    7. field files              slices, profiles from fields, SGS TKE and dissipation,
                                spectra, autocorrelations, quadrant analysis, PDFs
    8. time step                dt and CFL from the log (if available)
    9. several simulations      the same plots with one colour per run
"""

# %% 0. Setup ------------------------------------------------------------------
import os

import matplotlib.pyplot as plt

import nekabl as nk

HERE = os.path.dirname(os.path.abspath(__file__))
CASE_DIR = os.environ.get("NEKABL_CASE", os.path.abspath(os.path.join(HERE, "..", "..")))  # .case folder
FIG_DIR = os.path.join(HERE, "figures")

# one place for the figure look (see nekabl/plotstyle.py for all keys)
nk.set_style(font_size=10, usetex=False, save_format="png", figure_dir=FIG_DIR)

# A Run = one simulation folder (Neko or Nek5000, detected automatically).
# Field-file slots: Neko writes p, u, v, w, temperature ('t') and then the other
# fields; for this case: SGS TKE, LES filter width, nu_t.
run = nk.Run(CASE_DIR, label="Neko", rename={"s1": "e", "s2": "delta", "s3": "nut"})
case = run.case                        # g, theta_0, z0, surface flux, f, stats settings ...
ZMAX = 1500.0                          # top of the profile plots (below the sponge)


def show(fig, name):
    path = nk.save(fig, name)
    print("  saved", os.path.relpath(path, HERE))
    plt.close(fig)


# %% 1. Summary ----------------------------------------------------------------
nk.summarize(CASE_DIR)

# %% 2. Statistics: time evolution -------------------------------------------
raw = run.raw                 # raw Neko moments <u>, <uw>, <wt>, ... (time, z), all *stats*.csv
hist = run.history()          # derived profiles for every statistics window
ts = run.timeseries(zmax=ZMAX)   # u*, L, zi, w*, ... per window

fig, ax = nk.plot_time_height(hist, "wt_tot", zi=ts.zi, zmax=ZMAX)
show(fig, "02_time_height_heatflux")
fig, ax = nk.plot_time_height(hist, "M", zmax=ZMAX)
show(fig, "02_time_height_windspeed")

# %% 3. Bulk diagnostics -----------------------------------------------------
fig, axs = nk.plot_timeseries(ts, ["ustar", "wt_s", "zi", "zi_L"])
show(fig, "03_timeseries")

# averaging window: the last 1000 s (after the initial transient)
prof = run.profile(2000.0, 3100.0, zmax=ZMAX)     # derived profiles + scales in prof.attrs
sc = prof.attrs
zi = sc["zi"]
print(f"\naveraging {sc['t0']:.0f}-{sc['t1']:.0f} s ({sc['n_windows']} windows)")
for k in ("ustar", "wt_s", "thetastar", "L", "zi", "wstar", "zi_L", "t_conv", "h_ekman"):
    print(f"  {k:<10} = {sc[k]:.4g}")
print("  zi by definition:", {k: round(v) for k, v in nk.abl_heights(prof, zmax=ZMAX).items()})

# the same with the plain functions (no Run object):
#   raw = nk.load_stats(OUT, case=case); prof = nk.derive(nk.time_average(raw, 2000, 3100), case=case)

# %% 4. Mean profiles ------------------------------------------------------------
fig, axs = nk.plot_profiles(prof, ["U", "V", "M", "T"], zmax=ZMAX)
for ax in axs:
    ax.axhline(zi, color="0.5", ls=":", lw=0.8)       # easy to add things on top
show(fig, "04_mean_profiles")

fig, ax = nk.plot_hodograph(prof, zmax=ZMAX)
show(fig, "04_hodograph")

# fluxes: total (solid), resolved (dashed), SGS (dotted)
fig, axs = nk.plot_fluxes(prof, ["uw", "vw", "wt"], zi=zi, zmax=ZMAX / zi)
show(fig, "04_fluxes")

# convective scaling: variances / w*^2 against z/zi
ws2 = sc["wstar"] ** 2
scaled = prof.assign(uu=prof.uu / ws2, vv=prof.vv / ws2, ww=prof.ww / ws2)
fig, axs = nk.plot_profiles(scaled, ["uu", "vv", "ww"], zi=zi, zmax=ZMAX / zi)
for ax in axs:
    ax.set_xlabel(ax.get_xlabel().split("(")[0] + r"$/w_*^2$")
show(fig, "04_variances")

# compare averaging windows (any dict of profiles works: windows, runs, ...)
windows = {f"{a:.0f}-{a + 400:.0f} s": run.profile(a, a + 400) for a in (1200.0, 1600.0, 2200.0, 2600.0)}
fig, axs = nk.plot_profiles(windows, ["M", "T", "wt_tot"], zmax=ZMAX)
show(fig, "04_profiles_by_window")

# all profiles of a group in one figure (momentum / heat / scalar / stability);
# evolution= adds the profile of every statistics window as thin lines (one run only)
evo = run.evolution(1600.0, 3100.0)
for group in ("momentum", "heat", "stability"):
    fig, axs = nk.plot_overview(prof, group, zi=zi, zmax=ZMAX / zi, evolution=evo)
    show(fig, f"04_overview_{group}")       # stability: Ri_g, Ri_b, Ri_f, N2, S

# cross-isobaric mass transport and wind turning (prof.attrs, and per window in ts)
print(f"cross-isobaric transport {prof.attrs['Q_cross']:.1f} m2/s "
      f"(Ekman balance -tau_s/f: {prof.attrs.get('Q_cross_ekman', float('nan')):.1f}), "
      f"surface turning angle {prof.attrs['alpha_s']:+.1f} deg, "
      f"surface wind direction {prof.attrs['wdir_s']:.0f} deg")
fig, axs = nk.plot_ekman(ts)
show(fig, "04_ekman_transport")

# %% 5. Surface layer, wall model and SGS -------------------------------------
# surface heat flux / temperature / u*: LES vs the wall model (same formulas as Neko)
chk = nk.surface_check(hist, case)
fig, axs = nk.plot_surface(chk, run.wall_model_series())   # + log output if there is a log
show(fig, "05_surface_flux_temperature")

sim = nk.similarity(prof, sc, case)
res_wm = nk.wall_model_check(prof, case, sc)
fig, axs = nk.plot_similarity(sim, zmax_zi=0.4, h=res_wm["h"])
show(fig, "05_most_similarity")

fig, axs = nk.plot_sgs(prof, zi=zi, zmax=ZMAX / zi)
show(fig, "05_sgs")

# %% 6. Turbulence from statistics (+ dissipation from the field files) ---------
fld = run.fields(tmin=1500.0)            # last 4 snapshots (t >= 1500 s)
print(f"\nfield snapshots at t = {fld.time.values}")
eps = nk.dissipation_from_fields(fld, case)        # Deardorff: (0.19 + 0.74 l/D) e^1.5 / l

# total-TKE budget: shear and buoyancy (resolved dashed, SGS dotted), transports
# (only with 'full' fluid stats), dissipation, residual; convective scaling
tke = nk.tke_budget(prof, eps=eps)
fig, ax = nk.plot_budget(tke, zi=zi, scale=zi / sc["wstar"] ** 3, zmax=ZMAX / zi)
show(fig, "06_tke_budget")

fig, axs = nk.subplots(1, 2, figsize=(6.6, 3.2))
nk.plot_budget(nk.heat_flux_budget(prof), zi=zi, zmax=ZMAX / zi, ax=axs[0])
nk.plot_budget(nk.theta_variance_budget(prof), zi=zi, zmax=ZMAX / zi, ax=axs[1])
show(fig, "06_scalar_budgets")

ev = nk.eddy_viscosity(prof)
fig, axs = nk.plot_eddy_viscosity(ev, zi=zi, zmax=ZMAX / zi)
show(fig, "06_eddy_viscosity")

# %% 7. Field files ----------------------------------------------------------
fig, ax = nk.plot_hslice(fld, "w", z=0.5 * zi)
show(fig, "07_hslice_w")
fig, axs = nk.plot_hslices(fld, "t", heights=[50.0, 0.5 * zi, 0.9 * zi], fluct=True)
show(fig, "07_hslices_theta")
fig, ax = nk.plot_vslice(fld, "w", y=2500.0, zmax=ZMAX)
show(fig, "07_vslice_w")
fig, ax = nk.plot_vslice(fld, "nut", y=2500.0, zmax=ZMAX)
show(fig, "07_vslice_nut")

# mean profiles from the snapshots (+ SGS TKE e and nu_t, not in the CSV stats)
prof_f = nk.derive(nk.time_average(nk.from_fields(fld, extra=["e", "nut"])), case=case)
fig, axs = nk.plot_profiles({"stats CSV": prof, "4 snapshots": prof_f},
                            ["M", "T", "wt", "nut"], zmax=ZMAX)
show(fig, "07_stats_vs_fields")

# resolved vs SGS TKE (Pope: resolved >~ 80 %) and resolution metrics
fig, axs = nk.plot_profiles(prof_f, ["tke", "tke_sgs", "tke_res_frac"], zi=zi, zmax=ZMAX / zi)
show(fig, "07_resolved_tke")
nk.resolution(prof_f, zi, fld)

# spectra at three heights, premultiplied, against wavelength / zi
heights = [0.1 * zi, 0.5 * zi, 0.9 * zi]
Ew = nk.spectrum(fld, "w", heights, direction="radial")
fig, ax = nk.plot_spectra(Ew, premultiplied=True, zi=zi)
show(fig, "07_spectra_w")
Eu = nk.spectrum(fld, "u", heights, direction="x")
fig, ax = nk.plot_spectra(Eu)
show(fig, "07_spectra_u")

# autocorrelation and integral length scales
R = nk.autocorrelation(fld, "w", heights, direction="x")
print("integral length of w (m):", nk.integral_length(R).round(0).values)
fig, ax = nk.plot_autocorrelation(R, zi=zi)
show(fig, "07_autocorr_w")
fig, ax = nk.plot_autocorrelation(nk.autocorrelation(fld, "w", [0.5 * zi], "2d"), zi=zi)
show(fig, "07_autocorr2d_w")

# quadrant analysis of the heat flux and PDFs
q = nk.quadrant_analysis(fld, "w", "t", [0.3 * zi])
print("heat-flux quadrant fractions at 0.3 zi:",
      dict(zip(q.quadrant.values.tolist(), q.flux_fraction.isel(z=0).values.round(2).tolist())))
fig, ax = nk.plot_joint_pdf(fld, "w", "t", z=0.3 * zi)
show(fig, "07_joint_pdf_wt")
fig, ax = nk.plot_pdf(nk.pdf(fld, "w", heights))
show(fig, "07_pdf_w")

# %% 8. Time step ---------------------------------------------------------------
print(f"\nlargest dt for CFL 0.5 on the last snapshot: {nk.cfl_dt(fld, 0.5):.2f} s")
lg = run.log()
if lg is not None:
    fig, axs = nk.plot_timestep(lg[0])
    show(fig, "08_timestep")
else:
    print("no log file found: put the Neko log in the case folder to get dt/CFL plots")

# %% 9. Several simulations ------------------------------------------------------
# Every plot takes a dict {label: data}: colour = simulation, line style = component.
# Add your other runs here (Neko or Nek5000; Nek5000 parameters from the .usr):
#   runs = [run, nk.Run("../../nek5000", label="Nek5000", case=dict(T0=263.5, z0=0.1, f=1.39e-4))]
runs = [run]
for name in ("stable_16_TKE", "nek5000"):
    NEK_DIR = os.path.join(CASE_DIR, name)
    if os.path.isdir(NEK_DIR):          # parameters are read from the .par / .usr
        runs.append(nk.Run(NEK_DIR, label="Nek5000"))
        break
if len(runs) > 1:
    profs = {r.label: r.profile() for r in runs}           # default: 2nd half of the stats
    fig, axs = nk.plot_profiles(profs, ["M", "wdir", "T"], zi=True, zmax=1.5)   # z / own zi
    show(fig, "09_compare_profiles")
    fig, axs = nk.plot_fluxes(profs, ["uw", "vw", "wt"], zi=True, zmax=1.5)
    show(fig, "09_compare_fluxes")
    fig, axs = nk.plot_budget({k: nk.tke_budget(p) for k, p in profs.items()}, zi=True, zmax=1.5)
    show(fig, "09_compare_tke_budget")
    fig, axs = nk.plot_timeseries({r.label: r.timeseries() for r in runs}, ["ustar", "L", "zi"])
    show(fig, "09_compare_timeseries")

# %% 10. Entrainment ------------------------------------------------------------
# Inversion, entrainment fluxes / velocities of momentum, heat and every passive
# scalar (here only temperature). scalars=None -> all; scalars=["co2"] -> some.
ent = run.entrainment(scalars=None)
print("\n" + nk.entrainment_table(ent))
fig, axs = nk.plot_inversion(prof, scalars=None, momentum=True, ent={run.label: ent})
show(fig, "10_inversion")
fig, axs = nk.plot_entrainment(ent)
show(fig, "10_entrainment")
if "flds" in globals() or "fld" in globals():       # local inversion height from the snapshots
    h = nk.inversion_height_map(fld, float(prof.attrs["zi"]))
    print("inversion height map:", {k: round(v, 3) for k, v in nk.inversion_stats(h).items()})
    fig, ax = nk.plot_inversion_map(h, zi=float(prof.attrs["zi"]))
    show(fig, "10_inversion_map")
    fig, axs = nk.plot_interface_composite(nk.interface_composite(fld, h))
    show(fig, "10_interface_composite")

# %% Combining plots ---------------------------------------------------------
# every plot function returns (fig, ax) and accepts ax= / axs=, so panels from
# different functions can share one figure:
fig, axs = nk.subplots(1, 3, figsize=(7.5, 3.2))
nk.plot_profiles(prof, "M", axs=axs[0], zmax=ZMAX)
nk.plot_fluxes(prof, "wt", axs=axs[1], zmax=ZMAX)
nk.plot_budget(tke, ax=axs[2], zmax=ZMAX, legend=False)
show(fig, "10_combined")
print("\ndone.")

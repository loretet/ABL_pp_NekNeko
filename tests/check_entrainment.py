"""
Check of nekabl.entrainment against an analytic mixed-layer (jump) model.

    python tests/check_entrainment.py

A convective boundary layer is integrated in time with the zero-order jump
model  dzi/dt = w_e = A F_s / Delta  (entrainment flux F_e = -A F_s for heat,
F_e = -w_e Delta for a passive scalar), profiles with a smoothed inversion and
a linear flux are built from it, and the functions must give back zi, the
jumps, F_e, w_e, A, the SGS fraction and (from the time evolution alone) w_e
and F_e of the mixed-layer budget. No simulation data is needed.
"""

import numpy as np
import xarray as xr

import nekabl as nk
import nekabl.entrainment as en

g, T0 = 9.81, 300.0
z = np.arange(0.0, 2500.0 + 1, 2.5)
delta = 5.0                          # half-thickness of the smoothed inversion (m)
Fs_t, A, gam_t = 0.1, 0.2, 0.004     # K m/s, -, K/m
Fs_q, gam_q = 2.0e-3, -2.0e-6        # (units m/s), units/m
sgs = 0.1

# --- integrate the zero-order model (time step 5 s) -------------------------
zi, th, qm = 800.0, 300.0, 0.4
th0, q0 = 303.0, 0.30                # free-atmosphere values extrapolated to z = 0
snap_dt, T_end = 600.0, 4 * 3600.0
times, rows = [], []
for step in range(int(T_end / 5) + 1):
    t = step * 5.0
    Dt, Dq = th0 + gam_t * zi - th, q0 + gam_q * zi - qm
    we = A * Fs_t / Dt
    if step % int(snap_dt / 5) == 0 and step > 0:
        rows.append((t, zi, th, qm, Dt, Dq, we))
    zi += we * 5.0
    th += Fs_t * (1 + A) / zi * 5.0
    qm += (Fs_q + we * Dq) / zi * 5.0

def sm(x, z0):                       # smooth step centred at z0
    return 0.5 * (1 + np.tanh((x - z0) / delta))

def flux(Fs, Fe, zi):
    below = Fs + (Fe - Fs) * z / zi
    above = Fe * np.exp(-(((z - zi) / (4 * delta)) ** 2))
    return np.where(z <= zi, below, above)

T, Q, WT, WQ, DT = [], [], [], [], []
for (t, zi_, th_, qm_, Dt, Dq, we) in rows:
    prof = th_ + (th0 + gam_t * zi_ - th_) * sm(z, zi_) + gam_t * (z - zi_) * sm(z, zi_)
    T.append(prof)
    Q.append(qm_ + (q0 + gam_q * zi_ - qm_) * sm(z, zi_) + gam_q * (z - zi_) * sm(z, zi_))
    WT.append(flux(Fs_t, -A * Fs_t, zi_))
    WQ.append(flux(Fs_q, -we * Dq, zi_))
T, Q, WT, WQ = map(np.array, (T, Q, WT, WQ))
t = np.array([r[0] for r in rows])

D = lambda a: np.gradient(a, z, axis=1)       # noqa: E731
ds = xr.Dataset({
    "T": (("time", "z"), T), "dTdz": (("time", "z"), D(T)),
    "Q": (("time", "z"), Q), "dQdz": (("time", "z"), D(Q)),
    "wt_tot": (("time", "z"), WT), "wt": (("time", "z"), (1 - sgs) * WT), "wt_sgs": (("time", "z"), sgs * WT),
    "wq_tot": (("time", "z"), WQ), "wq": (("time", "z"), (1 - sgs) * WQ), "wq_sgs": (("time", "z"), sgs * WQ),
    "U": (("time", "z"), 5 + 0 * T), "V": (("time", "z"), 0 * T),
    "tau": (("time", "z"), 0.1 + 0 * T),
}, coords={"time": t, "z": z}, attrs=dict(g=g, T0=T0, scalars="tq", scalar_names={"q": "co2"}))
true = dict(zi=np.array([r[1] for r in rows]), Dt=np.array([r[4] for r in rows]),
            Dq=np.array([r[5] for r in rows]), we=np.array([r[6] for r in rows]))

fails = []
def check(name, got, want, tol):
    err = np.nanmax(abs(np.asarray(got) - np.asarray(want)) / abs(np.asarray(want)))
    ok = err < tol
    print(f"  {name:34s} max rel. error {err:8.2e}  (tol {tol:.0e})  {'ok' if ok else 'FAILED'}")
    if not ok:
        fails.append(name)

print("scalar selection:", en.resolve_scalars(ds), en.resolve_scalars(ds, "co2"),
      en.resolve_scalars(ds, ["T", "CO2"]), en.resolve_scalars(ds, "q"))
assert en.resolve_scalars(ds, "CO2") == ["q"] and en.resolve_scalars(ds) == ["t", "q"]
try:
    en.resolve_scalars(ds, "nitrogen")
    fails.append("unknown scalar not rejected")
except KeyError as err:
    print("  unknown scalar rejected:", str(err)[:60])

ent = nk.entrainment_rates(ds, momentum=True)
print(en.entrainment_table(ent))
check("zi (heat-flux minimum)", ent.zi, true["zi"], 5e-3)
check("zi (gradient maximum)", ent.zi_grad, true["zi"], 5e-3)
check("jump Delta_t", ent.Delta_t, true["Dt"], 2e-2)
check("jump Delta_q", ent.Delta_q, true["Dq"], 2e-2)
check("F_e heat", ent.Fe_t, -A * Fs_t, 2e-2)
check("w_e heat = -F_e/Delta", ent.we_t, true["we"], 3e-2)
check("entrainment ratio A", ent.A_t, A, 2e-2)
check("F_e scalar", ent.Fe_q, -true["we"] * true["Dq"], 2e-2)
check("w_e scalar (= w_e heat)", ent.we_q, true["we"], 5e-2)
check("SGS fraction", ent.sgs_t, sgs, 1e-6)
check("momentum: no jump -> NaN", np.isnan(ent.Delta_u).astype(float) + 1.0, 2.0, 1e-9)

only = nk.entrainment_rates(ds, scalars="co2", momentum=False)
assert "we_q" in only and ent.attrs["quantities"] == ["u", "v", "t", "q"]
check("scalars='co2' same result", only.we_q, ent.we_q, 1e-12)

# The budget needs profiles whose evolution is consistent with their flux
# (dC/dt = -dF/dz); the smoothed-interface model above is only consistent to
# the order of the interface thickness, so the fluxes are rebuilt from the
# time evolution of the profiles themselves: F(z) = F_s - int_0^z dC/dt dz'.
print("budget closure (fluxes rebuilt from the profile evolution):")
dsb = ds.isel(time=slice(1, -1)).copy(deep=True)
dtw = t[2] - t[0]
for c, Fs in (("T", Fs_t), ("Q", Fs_q)):
    dCdt = (ds[c].values[2:] - ds[c].values[:-2]) / dtw
    F = Fs - np.concatenate([np.zeros((dCdt.shape[0], 1)),
                             np.cumsum(0.5 * (dCdt[:, 1:] + dCdt[:, :-1]) * np.diff(z), axis=1)], axis=1)
    w = "wt" if c == "T" else "wq"
    for v in (w + "_tot", w, w + "_sgs"):
        dsb[v] = (("time", "z"), F * {w + "_tot": 1.0, w: 1 - sgs, w + "_sgs": sgs}[v])
entb = nk.entrainment_rates(dsb, momentum=False)
eb = nk.entrainment_budget(dsb, entb, smooth=2)
inner = slice(2, -2)
tr = true["we"][1:-1]
check("w_e from dzi/dt", eb.we_growth[inner], tr[inner], 8e-2)
check("F_e budget heat", eb.Fe_budget_t[inner], eb.Fe_t[inner], 5e-2)
check("F_e budget scalar", eb.Fe_budget_q[inner], eb.Fe_q[inner], 5e-2)

# --- fields: local inversion height of a corrugated interface ---------------
nx = ny = 32
x = np.linspace(0, 3000, nx, endpoint=False)
rng = np.random.default_rng(1)
hmap = 800 + 40 * (np.sin(2 * np.pi * x[None, :] / 1500) + np.cos(2 * np.pi * x[:, None] / 1000))
zz = np.arange(0, 1600.1, 10.0)
th3 = 300 + 3 * 0.5 * (1 + np.tanh((zz[:, None, None] - hmap[None]) / 15.0)) + 0.004 * (zz[:, None, None] - hmap[None]).clip(0)
fld = xr.Dataset({"t": (("z", "y", "x"), th3), "w": (("z", "y", "x"), rng.normal(size=th3.shape))},
                 coords={"z": zz, "y": x, "x": x})
fld.attrs["scalar_fields"] = ["t"]
h = en.inversion_height_map(fld, 800.0, method="gradient")
print("local inversion height (gradient):", {k: round(v, 2) for k, v in en.inversion_stats(h).items()})
check("h(x,y) gradient method", h.values, hmap, 1.5e-2)
hi = en.inversion_height_map(fld, 800.0, method="isotherm")
check("h(x,y) isotherm method", hi.values, hmap, 3e-2)
comp = en.interface_composite(fld, h, extent=0.1, n=21)
m = comp["mean_t"].values
gmax = float(np.gradient(m, comp.s.values).max())
check("composite: sharp interface (max dtheta/ds)", [gmax], [3 / (2 * 15.0) + 0.002], 0.15)
print("OK" if not fails else f"FAILED: {fails}")
raise SystemExit(1 if fails else 0)

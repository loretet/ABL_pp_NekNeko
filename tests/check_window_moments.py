"""
Check of the time averaging of the central moments (profiles.time_average).

    python tests/check_window_moments.py path/to/case [t0]

moments='window' must give exactly the window-weighted average of the
central moments of every statistics window; the script also prints how much
the old 'global' averaging differs (drift of the mean counted as turbulence).
"""

import sys

import numpy as np

import nekabl as nk
from nekabl import profiles as pr

run = nk.Run(sys.argv[1])
raw = run.raw
t, win = raw.time.values, raw.window.values
start = t - win
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else start[len(t) // 2]
sel = start >= t0 - 1e-6 * max(1.0, abs(t).max())
w = win[sel] / win[sel].sum()

pw = pr.derive(pr.time_average(raw, t0, None, "window"), case=run.case)
pg = pr.derive(pr.time_average(raw, t0, None, "global"), case=run.case)
per_window = pr.derive(raw.isel(time=np.where(sel)[0]), case=run.case)

print(f"{run.label}: {sel.sum()} windows from t0 = {t0:.0f} s")
print(f"{'variable':10s} {'window vs mean of windows':>26s} {'global / window - 1 (max)':>27s}")
worst = 0.0
for v in ("uu", "vv", "ww", "uv", "uw", "vw", "tt", "wt", "ut", "www", "wtt", "wwt", "tke",
          "pdwdz", "e11", "e22", "e33"):
    if v not in pw or "time" not in per_window[v].dims:
        continue
    ref = (per_window[v] * w[:, None]).sum("time")
    scale = float(abs(ref).max()) or 1.0
    err = float(abs(pw[v] - ref).max()) / scale
    worst = max(worst, err)
    print(f"{v:10s} {err:26.1e} {float(abs(pg[v] - pw[v]).max()) / scale:27.2f}")
print("OK" if worst < 1e-8 else f"FAILED (worst relative difference {worst:.1e})")

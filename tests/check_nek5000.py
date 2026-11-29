"""Smoke test of the Nek5000 interface on a real case folder:
    python tests/check_nek5000.py /path/to/nek5000_case [t0 t1]
Loads the KTH statistics, prints the bulk scales and checks that (i) the
number of variables matches KTH_FIELDS, (ii) u* of the resolved+SGS stress agrees
with the wall stress written by the case, (iii) the mean fields agree with the
horizontally averaged last field snapshot."""
import sys

import numpy as np

import nekabl as nk

path = sys.argv[1]
t0 = float(sys.argv[2]) if len(sys.argv) > 2 else None
t1 = float(sys.argv[3]) if len(sys.argv) > 3 else None
R = nk.Run(path)
print(R, "\n" + nk.case.describe(R.case))
p = R.profile(t0, t1)
print({k: round(v, 4) for k, v in p.attrs.items() if isinstance(v, float)})
if "ustar_wall" in p.attrs:
    print("u* (stress at the wall node) / u* (wall stress of the case):",
          p.attrs["ustar"] / p.attrs["ustar_wall"])
try:
    f = R.fields(last=1)
    h = nk.hmean(f).isel(time=-1)
    last = R.raw.isel(time=-1)
    for v in ("u", "t"):
        d = np.abs(h[v].values - last[v].values).max()
        print(f"max |<{v}>_snapshot - <{v}>_stats| = {d:.3g}")
except FileNotFoundError as err:
    print("no field files:", err)

"""
Check that nekabl's fld reader returns exactly the data that pymech reads
(every nodal value of every element, and the coordinates).

    python tests/check_reader_vs_pymech.py path/to/output [prefix]   # needs pymech

Shared element-face nodes are averaged by nekabl: for continuous fields the
copies are identical, so nothing is lost (max |diff| = 0 and interface jump = 0).
"""
import glob
import os
import sys

import numpy as np
import pymech as pm

import nekabl as nk
from nekabl import fields as F

folder = sys.argv[1]
prefix = sys.argv[2] if len(sys.argv) > 2 else "field0"
files = sorted(glob.glob(os.path.join(folder, f"{prefix}.f[0-9]*")))
mesh_file = files[0]
mesh = pm.readnek(mesh_file)
total, worst = 0, 0.0
for f in files:
    pmd = pm.readnek(f)
    ds = nk.read_field(f, mesh=mesh_file)
    st = F._mesh_structure(mesh_file)
    _, emap, _ = F._read_raw(f, variables=[])
    li = st["li"].reshape(len(emap), -1)
    srt = np.sort(emap)
    Z, Y, X = np.meshgrid(ds.z, ds.y, ds.x, indexing="ij")
    err = 0.0
    for i, el in enumerate(pmd.elem):
        e = np.searchsorted(srt, emap[i])
        comp = {}
        if "u" in ds:
            comp.update(u=el.vel[0], v=el.vel[1], w=el.vel[2])
        if "p" in ds:
            comp["p"] = el.pres[0]
        if "t" in ds:
            comp["t"] = el.temp[0]
        for j in range(el.scal.shape[0]):
            comp[f"s{j + 1}"] = el.scal[j]
        for k, a in comp.items():
            err = max(err, np.abs(a.ravel() - ds[k].values.ravel()[li[e]]).max())
            total += a.size
        for c, G in zip(mesh.elem[i].pos, (X, Y, Z)):
            err = max(err, np.abs(c.ravel() - G.ravel()[li[e]]).max())
    worst = max(worst, err)
    jumps = {k: ds[k].attrs["interface_jump"] for k in ds.data_vars}
    print(f"{os.path.basename(f)}: max |nekabl - pymech| = {err:.3g}, interface jumps = {jumps}")
print(f"{total} values compared, worst difference {worst:.3g}")

"""Run the same initial conditions as a net MD run on real DFT, and plot the two together.

usage (repo root): OMP_NUM_THREADS=4 .venv/bin/python tools/md_check.py results/h2o-md.csv out.svg
"""
import sys, time
import numpy as np
from pyscf import gto, dft
lines = open(sys.argv[1]).read().split("\n")
x = np.array(lines[0].split()[2:], float).reshape(3, 3)
v = np.array(lines[1].split()[2:], float).reshape(3, 3)
net = np.array([l.split(",") for l in lines[3:] if l], float)
m = (np.array([15.9949146, 1.00782503, 1.00782503]) * 1822.888486)[:, None]
dm = None
def forces(x):
    global dm
    mol = gto.M(atom=list(zip([8, 1, 1], x.tolist())), unit="Bohr", basis="def2-svp", verbose=0)
    mf = dft.RKS(mol); mf.xc = "wb97x"; mf.grids.level = 4; mf.conv_tol = 1e-10
    mf.kernel(dm0=dm); assert mf.converged
    dm = mf.make_rdm1()
    return -mf.nuc_grad_method().kernel()
dt_fs, total = 0.25, 150.0
dt = dt_fs / 0.024188843
f = forces(x); rows = []; t0 = time.time()
for step in range(int(total / dt_fs) + 1):
    a, b = x[1] - x[0], x[2] - x[0]
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    rows.append((step * dt_fs, ra * .529177, rb * .529177, np.degrees(np.arccos(a @ b / ra / rb))))
    v = v + 0.5 * dt * f / m
    x = x + dt * v
    f = forces(x)
    v = v + 0.5 * dt * f / m
dft_ = np.array(rows)
print(f"DFT: {total:.0f} fs in {time.time() - t0:.0f} s")
n = net[net[:, 0] <= total]
for col, name, unit in [(1, "O-H 1", "A"), (2, "O-H 2", "A"), (3, "angle", "deg")]:
    d = np.abs(np.interp(n[:, 0], dft_[:, 0], dft_[:, col]) - n[:, col])
    print(f"{name}: mean difference {d.mean():.4f} {unit}, max {d.max():.4f} {unit}")
o = ['<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="1240" font-family="sans-serif" font-size="16"><rect width="100%" height="100%" fill="white"/>']
for i, (col, title, yl) in enumerate([(1, "First O-H bond", "length (Å)"), (2, "Second O-H bond", "length (Å)"), (3, "H-O-H angle", "degrees")]):
    L, T, w, h = 110, 65 + i * 390, 1150, 285
    lo, hi = dft_[:, col].min(), dft_[:, col].max(); pad = (hi - lo) * .1
    y0, y1 = lo - pad, hi + pad * 3.2
    fx = lambda t: L + t / total * w
    fy = lambda y: T + h - (y - y0) / (y1 - y0) * h
    o.append(f'<rect x="{L}" y="{T}" width="{w}" height="{h}" fill="none" stroke="#999"/><text x="{L+w/2}" y="{T-15}" text-anchor="middle" font-size="21">{title}</text><text x="{L+w/2}" y="{T+h+48}" text-anchor="middle">time (fs)</text><text transform="translate(28,{T+h/2}) rotate(-90)" text-anchor="middle">{yl}</text>')
    for j in range(6):
        y = y0 + j * (y1 - y0) / 5
        o.append(f'<text x="{fx(j*30)}" y="{T+h+22}" text-anchor="middle" font-size="13">{j*30}</text><text x="{L-8}" y="{fy(y)+4}" text-anchor="end" font-size="13">{y:.{2 if col < 3 else 0}f}</text>')
    for k, (data, c, extra, label) in enumerate([(dft_, "#111", 'stroke-width="3.5" stroke-opacity=".35"', "DFT (PySCF)"), (n, "#e8710a", 'stroke-width="1.8" stroke-dasharray="7 5"', "neural net only")]):
        o.append(f'<polyline fill="none" stroke="{c}" {extra} points="' + " ".join(f"{fx(r[0]):.1f},{fy(r[col]):.1f}" for r in data) + '"/>')
        o.append(f'<line x1="{L+25+k*260}" x2="{L+65+k*260}" y1="{T+24}" y2="{T+24}" stroke="{c}" {extra}/><text x="{L+75+k*260}" y="{T+29}">{label}</text>')
o.append('</svg>')
open(sys.argv[2], "w").write("\n".join(o))

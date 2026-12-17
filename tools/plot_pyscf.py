"""Plot the PySCF water data: training set coverage plus two slices through the DFT surface.

usage (from the repo root): OMP_NUM_THREADS=1 .venv/bin/python tools/plot_pyscf.py out.svg
"""
import sys
from multiprocessing import Pool
import numpy as np
from pyscf import gto, dft
B = 0.529177  # bohr -> angstrom
ref = [l.split() for l in open("datasets/h2o/reference.txt")]
E0 = float(next(l[1] for l in ref if l[0] == "energy"))
eq = np.array([[float(v) for v in l[2:]] for l in ref if l[0] == "atom"])

def internal(x):
    a, b = x[1] - x[0], x[2] - x[0]
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    return ra * B, rb * B, np.degrees(np.arccos(a @ b / ra / rb))

def energy(p):
    r, deg = p
    t = np.radians(deg) / 2
    r /= B
    m = gto.M(atom=[("O", (0, 0, 0)), ("H", (0, r*np.sin(t), r*np.cos(t))), ("H", (0, -r*np.sin(t), r*np.cos(t)))],
              unit="Bohr", basis="def2-svp", verbose=0)
    mf = dft.RKS(m); mf.xc = "wb97x"; mf.grids.level = 4
    return 1e3 * (mf.kernel() - E0)

if __name__ == "__main__":
    lines = open("datasets/h2o/train.txt").read().split("\n")
    pts = []
    for i in range(0, len(lines) - 4, 5):
        e = 1e3 * (float(lines[i+1].split("energy=")[1]) - E0)
        x = np.array([[float(v) for v in lines[i+2+j].split()[1:4]] for j in range(3)])
        ra, rb, th = internal(x)
        pts.append(((ra + rb) / 2, th, e))
    r0, _, th0 = internal(eq)
    rs, ths = np.linspace(.78, 1.25, 60), np.linspace(75, 140, 60)
    with Pool(16) as p:
        stretch = p.map(energy, [(r, th0) for r in rs])
        bend = p.map(energy, [(r0, t) for t in ths])
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="1800" height="640" font-family="sans-serif" font-size="16"><rect width="100%" height="100%" fill="white"/>']
    def panel(i, xr, yr, title, xl, yl):
        L, T, w, h = i*600 + 85, 75, 485, 470
        fx = lambda x: L + (x-xr[0])/(xr[1]-xr[0])*w
        fy = lambda y: T + h - (y-yr[0])/(yr[1]-yr[0])*h
        o.append(f'<rect x="{L}" y="{T}" width="{w}" height="{h}" fill="none" stroke="#999"/><text x="{L+w/2}" y="48" text-anchor="middle" font-size="20">{title}</text><text x="{L+w/2}" y="{T+h+55}" text-anchor="middle">{xl}</text><text transform="translate({i*600+25},{T+h/2}) rotate(-90)" text-anchor="middle">{yl}</text>')
        for j in range(6):
            x, y = xr[0]+j*(xr[1]-xr[0])/5, yr[0]+j*(yr[1]-yr[0])/5
            fmt = ".2f" if xr[1] < 3 else ".0f"
            o.append(f'<text x="{fx(x)}" y="{T+h+24}" text-anchor="middle" font-size="13">{x:{fmt}}</text><text x="{L-8}" y="{fy(y)+4}" text-anchor="end" font-size="13">{y:.0f}</text>')
        return fx, fy
    P = np.array(pts)
    fx, fy = panel(0, (P[:,0].min()-.01, P[:,0].max()+.01), (P[:,1].min()-3, P[:,1].max()+3), "3,000 training geometries", "mean O-H length (Å)", "H-O-H angle (degrees)")
    cap = np.percentile(P[:,2], 95)
    stops = [(68,1,84), (59,82,139), (33,145,140), (94,201,98), (253,231,37)]
    def colour(e):
        t = min(e/cap, 1) * 4; k = min(int(t), 3); f = t - k
        return "rgb(%d,%d,%d)" % tuple(a + (b-a)*f for a, b in zip(stops[k], stops[k+1]))
    for r, th, e in sorted(pts, key=lambda p: -p[2]):
        o.append(f'<circle cx="{fx(r):.1f}" cy="{fy(th):.1f}" r="3.2" fill="{colour(e)}"/>')
    o.append(f'<circle cx="{fx(r0)}" cy="{fy(th0)}" r="9" fill="none" stroke="red" stroke-width="2.5"/>')
    for j in range(100):
        o.append(f'<rect x="{95+j*1.6}" y="84" width="2" height="12" fill="{colour(cap*j/99)}"/>')
    o.append(f'<text x="95" y="114" font-size="12">0</text><text x="255" y="114" font-size="12" text-anchor="end">{cap:.0f}+ mEh above minimum</text>')
    for i, xs, ys, title, xl, at in [(1, rs, stretch, "PySCF: stretch both O-H bonds", "O-H length (Å)", r0), (2, ths, bend, "PySCF: bend the molecule", "H-O-H angle (degrees)", th0)]:
        fx, fy = panel(i, (xs[0], xs[-1]), (-max(ys)*.05, max(ys)*1.08), title, xl, "energy above minimum (mEh)")
        o.append('<polyline fill="none" stroke="#111" stroke-width="2.5" points="' + " ".join(f"{fx(x):.1f},{fy(y):.1f}" for x, y in zip(xs, ys)) + '"/>')
        label = f"{at:.3f} Å" if i == 1 else f"{at:.1f}°"
        o.append(f'<line x1="{fx(at)}" x2="{fx(at)}" y1="75" y2="545" stroke="red" stroke-dasharray="5 5"/><text x="{fx(at)+10}" y="130" fill="red">minimum: {label}</text>')
    o.append('<text x="900" y="628" text-anchor="middle" font-size="14" fill="#666">H2O, ωB97X / def2-SVP. Red marks the DFT equilibrium.</text></svg>')
    open(sys.argv[1], "w").write("\n".join(o))
    print(f"equilibrium: O-H {r0:.3f} A, angle {th0:.2f} deg")

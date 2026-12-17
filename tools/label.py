"""Offline labelling tool: the only Python in nqmd. Writes plain-text datasets for the Rust code.

usage: OMP_NUM_THREADS=1 .venv/bin/python tools/label.py h2o datasets/h2o
writes <out>/{train,val,test}.txt and <out>/reference.txt

Frame format (atomic units: bohr, hartree, hartree/bohr):
    <natoms>
    charge=<q> mult=<2S+1> energy=<E>
    <Z> <x> <y> <z> <fx> <fy> <fz>     (one line per atom)
"""
import os, sys
from multiprocessing import Pool
import numpy as np
from pyscf import gto, dft
from scipy.optimize import minimize

MOLECULES = {
    # name: (atomic numbers, initial guess in bohr, charge, multiplicity)
    "h2o": ([8, 1, 1], [[0, 0, 0], [0, 1.43, 1.1], [0, -1.43, 1.1]], 0, 1),
}
XC, BASIS = "wb97x", "def2-svp"
MASS = {1: 1.00782503, 6: 12.0, 7: 14.0030740, 8: 15.9949146}  # amu
Z, GUESS, CHARGE, MULT = MOLECULES[sys.argv[1]]

def scf(x):
    mol = gto.M(atom=list(zip(Z, x.reshape(-1, 3).tolist())), unit="Bohr", basis=BASIS,
                charge=CHARGE, spin=MULT - 1, verbose=0)
    mf = dft.RKS(mol) if MULT == 1 else dft.UKS(mol)
    mf.xc, mf.grids.level, mf.conv_tol = XC, 4, 1e-10
    mf.kernel()
    return mf

def label(x):
    mf = scf(x)
    if not mf.converged:
        return None
    return mf.e_tot, -mf.nuc_grad_method().kernel()

def write(path, xs, labels):
    n = 0
    with open(path, "w") as f:
        for x, l in zip(xs, labels):
            if l is None:
                continue
            f.write(f"{len(Z)}\ncharge={CHARGE} mult={MULT} energy={l[0]:.12f}\n")
            for z, r, g in zip(Z, x.reshape(-1, 3), l[1]):
                f.write(f"{z} " + " ".join(f"{v:.10f}" for v in [*r, *g]) + "\n")
            n += 1
    print(f"{path}: {n} frames", flush=True)

if __name__ == "__main__":
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    def eg(x):
        e, f = label(x)
        return e, -f.ravel()
    res = minimize(eg, np.array(GUESS, float).ravel(), jac=True, method="BFGS", options={"gtol": 2e-5})
    eq = res.x
    mf = scf(eq)
    n = len(Z)
    h = mf.Hessian().kernel().transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    m = np.repeat([MASS[z] * 1822.888486 for z in Z], 3)
    ev = np.linalg.eigvalsh(h / np.sqrt(np.outer(m, m)))
    nu = np.sort(np.sqrt(np.abs(ev)) * 219474.63)[-(3 * n - 6):]
    with open(f"{out}/reference.txt", "w") as f:
        f.write(f"# {XC}/{BASIS}, equilibrium (bohr) and harmonic wavenumbers (cm^-1)\n")
        f.write(f"energy {mf.e_tot:.12f}\n")
        for z, r in zip(Z, eq.reshape(-1, 3)):
            f.write(f"atom {z} " + " ".join(f"{v:.10f}" for v in r) + "\n")
        f.write("frequencies " + " ".join(f"{v:.2f}" for v in nu) + "\n")
    print(open(f"{out}/reference.txt").read(), flush=True)
    rng = np.random.default_rng(2026)
    for split, count in [("train", 3000), ("val", 500), ("test", 1000)]:
        xs = [eq + rng.normal(size=eq.size) * rng.uniform(0.02, 0.18) for _ in range(count)]
        with Pool(16) as p:
            write(f"{out}/{split}.txt", xs, p.map(label, xs, chunksize=8))

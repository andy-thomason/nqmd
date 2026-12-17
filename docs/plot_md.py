"""Plot results/md.csv as SVG. No dependencies.  usage: python3 docs/plot_md.py in.csv out.svg"""
import sys
rows = [l.strip().split(',') for l in open(sys.argv[1])]
W, H = 1300, 1290
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="16"><rect width="100%" height="100%" fill="white"/>']
series = [('fci', 'full CI (truth)', '#111', ''), ('forces', 'net, trained with forces', '#e8710a', 'stroke-dasharray="9 6"'), ('energies-only', 'net, energies only', '#2a6fdb', '')]
def panel(i, kind, title, xl, yl):
    d = {k: [(float(r[2]), float(r[3])) for r in rows if r[0] == kind and r[1] == k] for k, *_ in series}
    pts = [p for v in d.values() for p in v]
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    pad = (y1 - y0) * .08; y0 -= pad; y1 += pad * 3.5
    L, T, w, h = 110, 60 + i * 415, 1150, 310
    fx = lambda x: L + (x - x0) / (x1 - x0) * w
    fy = lambda y: T + h - (y - y0) / (y1 - y0) * h
    o.append(f'<rect x="{L}" y="{T}" width="{w}" height="{h}" fill="none" stroke="#999"/><text x="{L+w/2}" y="{T-15}" text-anchor="middle" font-size="21">{title}</text><text x="{L+w/2}" y="{T+h+50}" text-anchor="middle">{xl}</text><text transform="translate(30,{T+h/2}) rotate(-90)" text-anchor="middle">{yl}</text>')
    for j in range(6):
        x, y = x0 + j * (x1 - x0) / 5, y0 + j * (y1 - y0) / 5
        o.append(f'<text x="{fx(x)}" y="{T+h+23}" text-anchor="middle" font-size="13">{x:.0f}</text><text x="{L-8}" y="{fy(y)+4}" text-anchor="end" font-size="13">{y:.3g}</text>')
    for n, (k, label, c, dash) in enumerate(series):
        p = ' '.join(f'{fx(a):.1f},{fy(b):.1f}' for a, b in d[k])
        o.append(f'<polyline points="{p}" fill="none" stroke="{c}" stroke-width="1.8" {dash}/>')
        lx = L + 25 + n * 310
        o.append(f'<line x1="{lx}" x2="{lx+40}" y1="{T+24}" y2="{T+24}" stroke="{c}" stroke-width="3" {dash}/><text x="{lx+50}" y="{T+29}">{label}</text>')
panel(0, 'bond', 'One H-H bond, same starting condition, first 150 fs', 'time (fs)', 'distance (bohr)')
panel(1, 'energy', 'Energy conservation over 5 ps', 'time (fs)', 'change in total energy (mEh)')
panel(2, 'spectrum', 'Vibrational spectrum, 16 trajectories at 2,000 K', 'wavenumber (1/cm)', 'power (normalised)')
o.append('</svg>')
open(sys.argv[2], 'w').write('\n'.join(o))

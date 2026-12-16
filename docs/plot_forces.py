"""Plot results/forces.csv as SVG. No dependencies.  usage: python3 docs/plot_forces.py in.csv out.svg"""
import csv, math, sys
rows = list(csv.DictReader(open(sys.argv[1])))
W, H = 1500, 660
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="16"><rect width="100%" height="100%" fill="white"/>']
col = {'false': '#2a6fdb', 'true': '#e8710a'}
name = {'false': 'energies only', 'true': 'energies + forces'}

def panel(x0, key, yr, ticks, title, ylabel):
    L, T, w, h = x0 + 90, 80, 595, 480
    xr = (80, 25000)
    fx = lambda x: L + math.log(x / xr[0]) / math.log(xr[1] / xr[0]) * w
    fy = lambda y: T + h - math.log(y / yr[0]) / math.log(yr[1] / yr[0]) * h
    o.append(f'<text x="{L+w/2}" y="50" text-anchor="middle" font-size="21">{title}</text><rect x="{L}" y="{T}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    o.append(f'<text x="{L+w/2}" y="{T+h+58}" text-anchor="middle">training geometries</text><text transform="translate({x0+25},{T+h/2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    for x in [100, 300, 1000, 3000, 10000, 20000]:
        o.append(f'<line x1="{fx(x)}" x2="{fx(x)}" y1="{T}" y2="{T+h}" stroke="#eee"/><text x="{fx(x)}" y="{T+h+25}" text-anchor="middle" font-size="13">{x:,}</text>')
    for y in ticks:
        o.append(f'<line x1="{L}" x2="{L+w}" y1="{fy(y)}" y2="{fy(y)}" stroke="#eee"/><text x="{L-8}" y="{fy(y)+4}" text-anchor="end" font-size="13">{y:g}</text>')
    for i, k in enumerate(['false', 'true']):
        sel = [r for r in rows if r['forces'] == k]
        ns = sorted({int(r['geometries']) for r in sel})
        pts = []
        for n in ns:
            v = [float(r[key]) for r in sel if int(r['geometries']) == n]
            pts.append(f'{fx(n):.1f},{fy(sum(v)/len(v)):.1f}')
            for y in v:
                o.append(f'<circle cx="{fx(n):.1f}" cy="{fy(y):.1f}" r="5" fill="{col[k]}" fill-opacity=".4"/>')
        o.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col[k]}" stroke-width="2.5"/>')
        o.append(f'<line x1="{L+w-235}" x2="{L+w-195}" y1="{T+28+i*26}" y2="{T+28+i*26}" stroke="{col[k]}" stroke-width="3"/><text x="{L+w-183}" y="{T+33+i*26}">{name[k]}</text>')

panel(0, 'energy_mae_mEh', (0.1, 2), [0.1, 0.2, 0.5, 1, 2], 'Energy error', 'mean absolute error (mEh)')
panel(755, 'force_mae_mEh_per_bohr', (0.4, 6), [0.5, 1, 2, 5], 'Force error', 'mean absolute error (mEh/bohr)')
o.append(f'<text x="{W/2}" y="{H-12}" text-anchor="middle" font-size="14" fill="#666">H3+ against full CI/STO-3G, 4,000 test geometries. 30k training steps. Dots: 3 seeds. Lines: mean. Log scales.</text></svg>')
open(sys.argv[2], 'w').write('\n'.join(o))

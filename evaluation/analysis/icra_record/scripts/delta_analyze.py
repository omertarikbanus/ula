"""Delta on the shared ladder: J50, ratios, paired tests against gamma5 and WBIC.

Uses the same J50 interpolation, bootstrap (4000 replicates, seed 7), Wilson
intervals and Fisher/McNemar machinery as gen_results.py, so the numbers are
directly comparable rather than merely similar.
"""
import csv, re, math, random, json
from pathlib import Path
from scipy.stats import fisher_exact, binomtest

random.seed(7)
LAD = Path("/home/tarik/ula/evaluation/results/20260909_j50_ladder")
DEL = Path("/home/tarik/ula/evaluation/results/20260910_delta_ladder")
DIRS = ["fwd", "back", "left", "right", "up", "down"]
SRC = {"WBIC": LAD/"wbic", "gamma5@4M": LAD/"rl_X", "gamma7": LAD/"rl_Y",
       "Delta": DEL/"rl_delta"}

def outcomes(d):
    rows = list(csv.DictReader((d/"summary.csv").open()))
    return [1 if str(r["survived"]).strip() in ("1","True","true") else 0 for r in rows]

data = {}
for name, root in SRC.items():
    for d in sorted(root.glob("*Ns")):
        m = re.match(r"([a-z]+)_(\d+)Ns", d.name)
        if m:
            data.setdefault(m.group(1), {}).setdefault(name, {})[int(m.group(2))] = outcomes(d)

def wilson(s, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = s/n; den = 1+z*z/n; c = (p+z*z/(2*n))/den
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (max(0, c-h), min(1, c+h))

def j50(pts):
    pts = sorted(pts)
    for i in range(len(pts)-1):
        (x0,p0),(x1,p1) = pts[i], pts[i+1]
        if p0 >= 0.5 > p1: return x0 + (p0-0.5)*(x1-x0)/(p0-p1)
    return None

def boot(cd, B=4000):
    out = []
    for _ in range(B):
        pts = [(x, sum(random.random() < sum(v)/len(v) for _ in v)/len(v)) for x, v in cd.items()]
        v = j50(pts)
        if v is not None: out.append(v)
    out.sort()
    if len(out) < 100: return (float('nan'), float('nan'), len(out)/B)
    return (out[int(.025*len(out))], out[int(.975*len(out))], len(out)/B)

print("="*78); print("DELTA SURVIVAL, shared ladder, n=128/cell"); print("="*78)
for dn in DIRS:
    print(f"\n{dn}")
    for x in sorted(data[dn]["Delta"]):
        row = []
        for c in ("WBIC","gamma5@4M","Delta"):
            v = data[dn].get(c,{}).get(x)
            row.append(f"{sum(v):3d}/{len(v)}" if v else "   -   ")
        print(f"  {x:5d} N·s   WBIC {row[0]}   gamma5 {row[1]}   Delta {row[2]}")

print("\n"+"="*78); print("J50 (N·s), 4000-replicate bootstrap CI"); print("="*78)
print(f"{'dir':6s} {'WBIC':>8s} {'gamma5@4M':>20s} {'Delta':>20s}  {'D/W':>6s} {'D/g5':>6s}")
j50s = {}
for dn in DIRS:
    line = [f"{dn:6s}"]
    vals = {}
    for c in ("WBIC","gamma5@4M","Delta"):
        cd = data[dn][c]
        pts = [(x, sum(v)/len(v)) for x, v in cd.items()]
        v = j50(pts); vals[c] = v
        if c == "WBIC":
            line.append(f"{v:8.1f}" if v else "     n/a")
        else:
            lo, hi, f = boot(cd)
            line.append(f"{v:8.1f} [{lo:5.1f},{hi:5.1f}]" if v else "                 n/a")
    j50s[dn] = vals
    dw = vals["Delta"]/vals["WBIC"] if vals["Delta"] and vals["WBIC"] else None
    dg = vals["Delta"]/vals["gamma5@4M"] if vals["Delta"] and vals["gamma5@4M"] else None
    line.append(f"  {dw:6.2f}" if dw else "     -")
    line.append(f" {dg:6.2f}" if dg else "     -")
    print("".join(line))

print("\n"+"="*78); print("PAIRED McNEMAR: Delta vs gamma5@4M (same onset schedule)"); print("="*78)
sig = []
for dn in DIRS:
    for x in sorted(data[dn]["Delta"]):
        a = data[dn]["gamma5@4M"].get(x); b = data[dn]["Delta"].get(x)
        if not a or not b or len(a) != len(b): continue
        b01 = sum(1 for u, v in zip(a, b) if u == 1 and v == 0)   # gamma5 only
        b10 = sum(1 for u, v in zip(a, b) if u == 0 and v == 1)   # Delta only
        n = b01 + b10
        if n == 0: continue
        p = binomtest(b10, n, 0.5).pvalue
        if p < 0.05:
            who = "Delta" if b10 > b01 else "gamma5"
            sig.append((dn, x, sum(a), sum(b), b01, b10, p, who))
for dn, x, sa, sb, b01, b10, p, who in sig:
    print(f"  {dn:5s} {x:5d} N·s  gamma5 {sa:3d}/128  Delta {sb:3d}/128  "
          f"discordant {b01}/{b10}  p={p:.2e}  -> {who}")
print(f"\n  {len(sig)} significant cells of "
      f"{sum(len(data[d]['Delta']) for d in DIRS)}")

print("\n"+"="*78); print("TAIL: cells where WBIC <= 10%"); print("="*78)
for dn in DIRS:
    for x in sorted(data[dn]["Delta"]):
        w = data[dn]["WBIC"].get(x)
        if not w or sum(w)/len(w) > 0.10: continue
        for c in ("gamma5@4M","Delta"):
            v = data[dn][c].get(x)
            if not v: continue
            _, p = fisher_exact([[sum(w), len(w)-sum(w)], [sum(v), len(v)-sum(v)]])
            print(f"  {dn:5s} {x:5d} N·s  WBIC {sum(w):3d}/128  {c:10s} {sum(v):3d}/128  p={p:.2e}")

print("\n"+"="*78); print("MONOTONICITY: upward steps in survival"); print("="*78)
for c in ("WBIC","gamma5@4M","Delta"):
    hits = []
    for dn in DIRS:
        xs = sorted(data[dn][c])
        for x0, x1 in zip(xs, xs[1:]):
            a, b = data[dn][c][x0], data[dn][c][x1]
            if sum(b)/len(b) > sum(a)/len(a):
                _, p = fisher_exact([[sum(a), len(a)-sum(a)], [sum(b), len(b)-sum(b)]])
                hits.append((dn, x0, x1, sum(a), sum(b), p))
    nsig = sum(1 for h in hits if h[5] < 0.05)
    print(f"  {c:10s}: {len(hits)} rises, {nsig} significant")
    for dn, x0, x1, a, b, p in hits:
        flag = "  <-- SIGNIFICANT" if p < 0.05 else ""
        print(f"      {dn:5s} {x0:3d}->{x1:3d} N·s  {a:3d}->{b:3d}/128  p={p:.4f}{flag}")

print("\n=== noforce control gate ===")
nf = DEL/"rl_delta"/"noforce"
if nf.exists():
    v = outcomes(nf); print(f"  Delta noforce: {sum(v)}/{len(v)}")

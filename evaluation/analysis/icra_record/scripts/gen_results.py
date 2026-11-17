import csv, re, math, random, json
from pathlib import Path
from scipy.stats import fisher_exact
random.seed(7)
SRC = Path("/home/tarik/ula/evaluation/results/20260909_j50_ladder")
REC = Path("/home/tarik/ula/evaluation/analysis/icra_record")
CTRL = {"wbic":"WBIC","rl_X":"gamma5@4M","rl_Y":"gamma7"}
DIRS = ["fwd","back","left","right","up","down"]
RUNGS_PER_DIRECTION = 7
EXPECTED_TAIL_TESTS = 10

def cell(d):
    rows=list(csv.DictReader((d/"summary.csv").open()))
    return sum(1 for r in rows if str(r["survived"]).strip() in ("1","True","true")), len(rows)
data={}
for c in CTRL:
    for d in sorted((SRC/c).glob("*Ns")):
        m=re.match(r"([a-z]+)_(\d+)Ns",d.name)
        if m: data.setdefault(m.group(1),{}).setdefault(c,{})[int(m.group(2))]=cell(d)

# This script reproduces one fixed archival record. Refuse to silently emit a
# report with stale denominators if a source directory is partial or the ladder
# changes. Six directions × seven rungs gives 36 adjacent transitions per
# controller, not 24.
assert set(data) == set(DIRS), f"directions: {sorted(data)}"
for dn in DIRS:
    assert set(data[dn]) == set(CTRL), f"controllers missing in {dn}"
    for c in CTRL:
        assert len(data[dn][c]) == RUNGS_PER_DIRECTION, (
            f"{dn}/{c}: expected {RUNGS_PER_DIRECTION} rungs, got {len(data[dn][c])}")
TRANSITIONS_PER_CONTROLLER = sum(
    len(data[dn][next(iter(CTRL))]) - 1 for dn in DIRS)
assert TRANSITIONS_PER_CONTROLLER == 36

def wilson(s,n,z=1.96):
    if n==0: return (0.0,1.0)
    p=s/n; den=1+z*z/n; c=(p+z*z/(2*n))/den
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (max(0,c-h), min(1,c+h))
def j50(pts):
    pts=sorted(pts)
    for i in range(len(pts)-1):
        (x0,p0),(x1,p1)=pts[i],pts[i+1]
        if p0>=0.5>p1: return x0+(p0-0.5)*(x1-x0)/(p0-p1)
    return None
def boot(cd,B=4000):
    out=[]
    for _ in range(B):
        pts=[(x, sum(random.random()<s/n for _ in range(n))/n) for x,(s,n) in cd.items()]
        v=j50(pts)
        if v is not None: out.append(v)
    out.sort()
    if len(out)<100: return (float('nan'),float('nan'),len(out)/B)
    return (out[int(.025*len(out))], out[int(.975*len(out))], len(out)/B)

# ---- flat CSV of every cell ----
with (REC/"data"/"survival_cells.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["direction","impulse_Ns","controller","survived","episodes","rate","wilson_lo","wilson_hi"])
    for dn in DIRS:
        for x in sorted(data[dn]["wbic"]):
            for c in CTRL:
                s,n=data[dn][c][x]; lo,hi=wilson(s,n)
                w.writerow([dn,x,CTRL[c],s,n,f"{s/n:.6f}",f"{lo:.6f}",f"{hi:.6f}"])

# ---- J50 table ----
j50rows=[]
with (REC/"data"/"j50.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["direction","controller","j50_Ns","ci_lo","ci_hi","ratio_to_wbic","boot_valid_frac"])
    for dn in DIRS:
        base=None
        for c in CTRL:
            cd=data[dn][c]; j=j50([(x,s/n) for x,(s,n) in cd.items()]); lo,hi,fr=boot(cd)
            if c=="wbic": base=j
            r=(j/base) if (base and j) else float('nan')
            w.writerow([dn,CTRL[c],f"{j:.2f}" if j else "",f"{lo:.2f}",f"{hi:.2f}",f"{r:.3f}",f"{fr:.3f}"])
            j50rows.append((dn,c,j,lo,hi,r))

# ---- tail tests ----
tail=[]
for dn in DIRS:
    for x,(sw,nw) in sorted(data[dn]["wbic"].items()):
        if sw/nw>0.10: continue
        for c in ("rl_X","rl_Y"):
            sr,nr=data[dn][c][x]
            if sr<=sw: continue
            p=fisher_exact([[sw,nw-sw],[sr,nr-sr]])[1]
            tail.append((dn,x,sw,nw,CTRL[c],sr,nr,p))
with (REC/"data"/"tail_tests.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["direction","impulse_Ns","wbic_surv","wbic_n","policy","policy_surv","policy_n","fisher_p"])
    for t in tail: w.writerow(list(t[:7])+[f"{t[7]:.3g}"])
assert len(tail) == EXPECTED_TAIL_TESTS, (
    f"historical tail-test count changed: expected {EXPECTED_TAIL_TESTS}, got {len(tail)}")

# ---- monotonicity ----
mono=[]
for c in CTRL:
    for dn in DIRS:
        pts=sorted(data[dn][c].items())
        for i in range(len(pts)-1):
            x0,(s0,n0)=pts[i]; x1,(s1,n1)=pts[i+1]
            if s1>s0:
                p=fisher_exact([[s0,n0-s0],[s1,n1-s1]])[1]
                mono.append((CTRL[c],dn,x0,x1,s0,n0,s1,n1,p))
with (REC/"data"/"monotonicity_violations.csv").open("w",newline="") as f:
    w=csv.writer(f); w.writerow(["controller","direction","imp_lo","imp_hi","surv_lo","n_lo","surv_hi","n_hi","fisher_p"])
    for m in mono: w.writerow(list(m[:8])+[f"{m[8]:.4g}"])

json.dump({"cells":len(list(SRC.glob('*/*Ns'))),"tail_tests":len(tail),
           "directions":len(DIRS), "rungs_per_direction":RUNGS_PER_DIRECTION,
           "transitions_per_controller":TRANSITIONS_PER_CONTROLLER,
           "monotonicity_tests":TRANSITIONS_PER_CONTROLLER * len(CTRL),
           "mono_violations":len(mono)},
          open("/tmp/gen_stats.json","w"))
print("cells:",sum(len(data[d][c]) for d in DIRS for c in CTRL))
print("tail rows:",len(tail)," mono rows:",len(mono))
for dn,c,j,lo,hi,r in j50rows:
    if c=="wbic": print()
    print(f"  {dn:<5} {CTRL[c]:<10} J50={j if j else float('nan'):6.1f} [{lo:5.1f},{hi:5.1f}] ratio={r:.2f}")

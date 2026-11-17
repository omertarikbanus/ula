import csv, math
from pathlib import Path
from scipy.stats import binomtest, fisher_exact
NEW=Path("results/20260909_lr_symmetry"); OLD=Path("results/20260909_j50_ladder")
CTRL={"wbic":"WBIC","rl_X":"gamma5@4M","rl_Y":"gamma7"}
IMP=[18,24,30,36,42]
def surv(p):
    rows=list(csv.DictReader((p/"summary.csv").open()))
    return [1 if str(r["survived"]).strip() in ("1","True","true") else 0 for r in rows]

print("=== DETERMINISM CHECK: right cells re-run vs principal ladder ===")
ok=True
for c in CTRL:
    for x in IMP:
        a=surv(NEW/c/f"right_{x}Ns"); b=surv(OLD/c/f"right_{x}Ns")
        same_tot = sum(a)==sum(b); same_seq = a==b
        if not same_seq: ok=False
        print(f"  {CTRL[c]:<10} right {x:>2}: new {sum(a):>3}/128  old {sum(b):>3}/128   "
              f"totals {'MATCH' if same_tot else 'DIFFER'}  per-episode {'IDENTICAL' if same_seq else 'DIFFER'}")
print(f"  -> {'fully deterministic' if ok else 'NOT deterministic'}\n")

def j50(pts):
    pts=sorted(pts)
    for i in range(len(pts)-1):
        (x0,p0),(x1,p1)=pts[i],pts[i+1]
        if p0>=0.5>p1: return x0+(p0-0.5)*(x1-x0)/(p0-p1)
    return None

print("=== SHARED LADDER: left vs right, paired (McNemar) ===")
for c in CTRL:
    print(f"\n{CTRL[c]}")
    jl=j50([(x,sum(surv(NEW/c/f'left_{x}Ns'))/128) for x in IMP])
    jr=j50([(x,sum(surv(NEW/c/f'right_{x}Ns'))/128) for x in IMP])
    for x in IMP:
        L=surv(NEW/c/f"left_{x}Ns"); R=surv(NEW/c/f"right_{x}Ns")
        b=sum(1 for l,r in zip(L,R) if l==1 and r==0)   # left only
        cc=sum(1 for l,r in zip(L,R) if l==0 and r==1)  # right only
        n=b+cc
        p=binomtest(b,n,0.5).pvalue if n>0 else 1.0
        pf=fisher_exact([[sum(L),128-sum(L)],[sum(R),128-sum(R)]])[1]
        flag=" *" if p<0.05 else ""
        print(f"  {x:>2} N.s  L {sum(L):>3}/128  R {sum(R):>3}/128 | discordant {n:>3} "
              f"(L-only {b:>3}, R-only {cc:>3})  McNemar p={p:.4f}{flag}   Fisher p={pf:.4f}")
    print(f"  J50 left={jl:.1f}  right={jr:.1f}  ratio L/R={jl/jr:.2f}" if jl and jr else "  J50 n/a")

"""5 vs 6 A error distributions, EC:EMC, models that differ only in r_max -> dist/dist_{g20,fresh}.png, dist/stats.md. Student minus teacher."""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.io import read
exec("import collections\nimport numpy as np\ndef whole"+open("volume_scan.py").read().split("def whole")[1].split("\n\n\n")[0])
exec("def decompose"+open("eval_inter_intra.py").read().split("def decompose")[1].split("calc = ASEC")[0])
SETS={"g20":(["g20_l1e3_s%d"%i for i in (1,2,3,4)],["g20_r6t5_l1e3_s%d"%i for i in (1,2,3,4)]),"fresh":(["fresh","fresh_s2"],["fresh_r6t5","fresh_r6t5_s2"])}
COL={"5 Å":"#E69F00","6 Å":"#0072B2"}; TESTS=("md","gen")
TR={t:read(f"data/test_{t}.extxyz",":") for t in TESTS}
def parts(fr,Fl):
    i=0;o={c:[] for c in("all","trans","rot","intra")}
    for a in fr:
        f=Fl[i:i+len(a)]; i+=len(a); d=decompose(a,f,a.arrays["mol_id"]); o["all"].append(f)
        for c in d: o[c].append(d[c])
    return {c:np.concatenate(v) for c,v in o.items()}
T={t:(np.array([a.get_potential_energy()/len(a) for a in TR[t]]),parts(TR[t],np.concatenate([a.get_forces() for a in TR[t]]))) for t in TESTS}
def errs(arm,t):
    d=np.load(f"dist/{arm}_{t}.npz"); n=np.array([len(a) for a in TR[t]]); eE=1e3*(d["E"]/n-T[t][0]); P=parts(TR[t],d["F"]); return eE,{c:1e3*(P[c]-T[t][1][c]).ravel() for c in P}
def stat(e):
    a=np.abs(e); return dict(bias=e.mean(),std=e.std(),rmse=np.sqrt((e**2).mean()),mae=a.mean(),q50=np.quantile(a,.5),q95=np.quantile(a,.95),q99=np.quantile(a,.99),q999=np.quantile(a,.999),kurt=((e-e.mean())**4).mean()/e.var()**2)
lines=[]
for tag,(a5,a6) in SETS.items():
    R={k:{t:[errs(x,t) for x in arms] for t in TESTS} for k,arms in (("5 Å",a5),("6 Å",a6))}
    QTY=[("E","energy error (meV/atom)",lambda r:r[0],None),("all","force component error (meV/Å)",lambda r:r[1]["all"],None),("trans","translational force error (meV/Å)",lambda r:r[1]["trans"],None)]
    fig,ax=plt.subplots(3,4,figsize=(19,12),layout="constrained")
    for i,(q,lab,get,_) in enumerate(QTY):
        for j,t in enumerate(TESTS):
            allv=np.concatenate([get(r) for k in R for r in R[k][t]]); lim=np.quantile(np.abs(allv),.9995)*1.05; b=np.linspace(-lim,lim,61 if q=="E" else 121)
            for k in R:
                for r in R[k][t]:
                    ax[i,j].hist(get(r),bins=b,density=True,histtype="step",color=COL[k],lw=1.1,alpha=.9)
                    e=np.sort(np.abs(get(r))); ax[i,j+2].plot(e,1-np.arange(len(e))/len(e),color=COL[k],lw=1.3,alpha=.9)
            ax[i,j].set(yscale="log",xlabel=lab,ylabel="density",title=f"test_{t}"); ax[i,j+2].set(xscale="linear",yscale="log",xlabel="|"+lab.split(" (")[0]+"|"+" ("+lab.split(" (")[1],ylabel="fraction above x",title=f"test_{t}, tail",xlim=(0,lim),ylim=(1e-4 if q!="E" else 2e-3,1))
            for x in (ax[i,j],ax[i,j+2]): x.grid(color="#e6e6e6",lw=.6); x.spines[["top","right"]].set_visible(False)
            for k in R:
                S=[stat(get(r)) for r in R[k][t]]; m={s:np.mean([x[s] for x in S]) for s in S[0]}; d={s:np.std([x[s] for x in S]) for s in S[0]}
                lines.append(f"| {tag} | {t} | {q} | {k} | {m['bias']:+.2f} ({d['bias']:.2f}) | {m['std']:.2f} ({d['std']:.2f}) | {m['q50']:.2f} | {m['q95']:.2f} | {m['q99']:.2f} | {m['q999']:.2f} | {m['kurt']:.1f} |")
    for k in COL: ax[0,0].plot([],[],color=COL[k],lw=2.5,label=f"{k} ({len(a5 if k=='5 Å' else a6)} seeds)")
    ax[0,0].legend(frameon=False,fontsize=12)
    fig.suptitle(f"EC:EMC {'g20 + pairwise λ=1e3' if tag=='g20' else 'fresh'}: 5 vs 6 Å, models differ only in r_max. One line per seed. Student minus PET-MAD-m teacher.",fontsize=14); fig.savefig(f"dist/dist_{tag}.png",dpi=120)
hdr="| arm | test | qty | r_max | bias (seed sd) | std (seed sd) | \\|e\\| 50% | 95% | 99% | 99.9% | kurtosis |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
open("dist/stats.md","w").write(hdr+"\n".join(lines)+"\n"); print(hdr+"\n".join(lines))

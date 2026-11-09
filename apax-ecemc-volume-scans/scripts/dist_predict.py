"""Per-frame E and per-atom F predictions of one model on one test set -> dist/ARM_TEST.npz. CPU."""
import sys
sys.path.insert(0,"/home/chronum/scratch/common"); import cpuload  # noqa: E401,F401
import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402
from apax.md import ASECalculator  # noqa: E402
arm,test=sys.argv[1:3]; fr=read(f"data/test_{test}.extxyz",":")
p=ASECalculator(f"models/arm_{arm}").batch_eval(fr,batch_size=8,silent=True)
E=np.array([x.get_potential_energy() for x in p]); F=np.concatenate([x.get_forces() for x in p]); assert F.shape[0]==sum(len(a) for a in fr) and np.isfinite(F).all()
np.savez(f"dist/{arm}_{test}.npz",E=E,F=F); print(arm,test,len(fr),"frames, F RMSE meV/A",round(1e3*float(np.sqrt(((F-np.concatenate([a.get_forces() for a in fr]))**2).mean())),2),flush=True)

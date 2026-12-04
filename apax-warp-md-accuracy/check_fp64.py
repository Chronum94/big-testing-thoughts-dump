"""End-to-end accuracy vs a full-fp64 reference (XLA path, exact radial, descriptor/readout fp64,
fp64 geometry; jax-md neighbour list) for the MD arms, on one structure. Reports energy and
force errors (auxiliary/trajectory forces, Cartesian; and MD-path forces, which drive the
dynamics) in ORIGINAL atom order.
usage: check_fp64.py model_config.yaml structure.extxyz [arm ...]"""
import sys, numpy as np, jax, jax.numpy as jnp
# as apax md (run_md, matmul_precision: highest): no TF32 in XLA dots
jax.config.update("jax_default_matmul_precision", "highest")
from apax.config import MDConfig, parse_config
from apax.md.simulate import md_setup, nbr_f32

cfg_path, struct = sys.argv[1:3]
BASE = dict(ensemble={"name": "nvt", "dt": 1.0}, duration=1, initial_structure=struct, dr_threshold=0.5,
            extra_capacity=16, properties=["energy", "forces"])
WARP = dict(moment_kernel="warp", neighbor_grad="pull", fuse_nlh=True, capacity_multiplier=1.05)
ARMS = {
    "ref_fp64": dict(),
    "xla_fp32": dict(tabulate_radial=True),
    "warp_jaxmd": dict(WARP),
    "warp_alchemi": dict(WARP, neighbor_builder="alchemi", sort_atoms=False),
    "warp_alchemi_sorted": dict(WARP, neighbor_builder="alchemi", sort_atoms=True),
    "warp_alchemi_contract": dict(WARP, neighbor_builder="alchemi", contract_kernel="warp"),
}
arms = ["ref_fp64"] + (sys.argv[3:] or [a for a in ARMS if a != "ref_fp64"])

def run(name):
    mc = parse_config(cfg_path)
    if name == "ref_fp64":
        mc.model.descriptor_dtype = "fp64"; mc.model.readout_dtype = "fp64"
    system, f = md_setup(mc, MDConfig(**BASE, **ARMS[name]))
    R = nbr_f32(system.positions, {})[0]
    nbrs = f.neighbor_fn.allocate(R, extra_capacity=16)
    assert not bool(nbrs.did_buffer_overflow)
    Rin = jnp.asarray(system.positions, jnp.float64 if name == "ref_fp64" else jnp.float32)
    aux = jax.jit(lambda r, n: f.auxiliary_fn(r, system.atomic_numbers, n, system.box,
                                              jnp.zeros((n.idx.shape[1], 3))))(jnp.asarray(system.positions), nbrs)
    g = jax.jit(jax.grad(lambda r, n: f.energy_fn(r, neighbor=n, box=system.box)))(Rin, nbrs)
    return dict(E=float(aux["energy"]), F=np.asarray(aux["forces"], np.float64), G=np.asarray(g, np.float64))

ref = run("ref_fp64"); N = ref["F"].shape[0]
print(f"N={N}, E_ref={ref['E']:.6f} eV, max|F_ref|={np.abs(ref['F']).max():.3f} eV/A")
for a in arms[1:]:
    r = run(a)
    dF = r["F"] - ref["F"]; dG = r["G"] - ref["G"]
    dM = -r["G"] - ref["F"]  # MD-path forces vs the fp64-geometry fp64-model reference
    print(f"{a:20s} |dE| {abs(r['E'] - ref['E']):.3e} eV ({abs(r['E'] - ref['E']) / N * 1e3:.2e} meV/atom) | "
          f"aux F max {np.abs(dF).max() * 1e3:.3f} rms {np.sqrt((dF ** 2).mean()) * 1e3:.4f} meV/A | "
          f"MD F vs ref(fp64 geom) max {np.abs(dM).max() * 1e3:.3f} rms {np.sqrt((dM ** 2).mean()) * 1e3:.4f} meV/A | "
          f"MD grad vs ref MD grad (fp32 geom) max {np.abs(dG).max() * 1e3:.3f}", flush=True)

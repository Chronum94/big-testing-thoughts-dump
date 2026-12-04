> **Note:** this script was written with Claude (Anthropic's AI assistant) under close human oversight.

# Accuracy check for the fast apax MD path (Warp kernels)

`check_fp64.py` compares the forces and energy of each fast MD setup against a reference model that
does everything in fp64 (64-bit floats).

- **Reference:** the plain JAX path, with the exact radial function, fp64 descriptor and readout, and
  fp64 positions.
- **Setups compared:** plain JAX in fp32, the Warp moment kernels with the jax-md neighbour list,
  the ALCHEMI neighbour list with and without atom sorting, and the Warp contraction kernels.
- **Output, per setup:** the energy difference, and the largest and typical (rms) force differences
  in meV/Å. Forces are checked both as the trajectory reports them and as the MD integrator uses them.

Usage (needs a trained apax model and the
[`warp-model-and-perf-improvements`](https://github.com/Chronum94/apax/tree/warp-model-and-perf-improvements)
branch of apax):

```
python check_fp64.py path/to/model/config.yaml structure.extxyz [setup ...]
```

Results are in the blog post
[Fused Warp Kernels for Apax Molecular Dynamics](https://chronum94.github.io/2026/11/25/warp-kernels-for-apax-md.html)
and in `SPEEDUPS.md` on the apax branch.

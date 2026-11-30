# Ceramic Agents Guidelines

## Running tests

Ceramic tests run through `tattletale/config.nims` tasks from the `tattletale/` directory.

```bash
nim test_ceramic          # all tests in workspace/ceramic/tests
```

Mechanics:
- Task scans int_tuples, kernels/copy_fill, layout, layout_algebra, tensor for test_* or t_* files and compiles with nim c via testerCmd.
- A new `test_*.nim` is picked up automatically. No registration is needed.
- `tests/gpu/` is not included. Run those directly with `nim cpp -r workspace/ceramic/tests/gpu/t_*.nim`.
- Task aborts at the first failure.

## Test structure

Run sections inside procs:
- Wrap each test section in a `proc` for example `proc sec1() = ...` and call it at module scope.
- Do not run test logic at module scope directly.
- Blocks may separate sections inside a proc.
- A test with only module-level blocks and no proc is invalid.

Scope and lifetime:
- A proc scopes locals and frees resources on return.
- Module-scope `var`/objects persist for the program lifetime.
- Nim templates do not scope `var` either.
- For CPU-only tests this is mostly harmless.

Backend resources:
- Any object holding a backend resource (CUDA context, NVRTC program, OpenCL/Vulkan handles, GPU buffers) must be function-local.
- Contexts hold a large device-memory reservation that is only returned on destruction.
- N module-scope contexts can exhaust the GPU.
- `CUDA_ERROR_OUT_OF_MEMORY` can appear on tiny allocs.

Const fixtures:
- `const` fixtures and `const` kernel sources at module scope are fine.
- Only runtime resource-holding objects need proc scope.

Single file, C backend:
```bash
nim c -r --hints:off --warnings:off \
  --outdir:build/tests/t_name --nimcache:nimcache/tests/t_name \
  workspace/ceramic/tests/<subdir>/t_file.nim
```

## Tensor access

`[]` vs `()`:
- `<tensor>(<args>)` dual dispatch:
  - If any arg is `_` (underscore/joker): returns a sub-view (TensorView). This is the primary use of `()`.
  - No `_`: returns a scalar element. Assignment via `()` is discouraged (`{.warning.}` emitted). Use `[]` / `[]=` instead.
- `<tensor>[<args>]` / `<tensor>[<args>] = val` is preferred for scalar access. Use this whenever there is no `_` in the args.

Rule: No `_` joker → prefer `[]=` for writes and `[]` for reads. Use `()` only when creating sub-views with `_`.

## Parameter ordering convention

Output/mutable parameters come first, except where the function name encodes the order:

| Operation | Ceramic | CuTe | Note |
|-----------|---------|------|------|
| copy | `copyFrom(dst, src)` | `copy(src, dst)` | output first |
| gemm | `gemm(C, A, B)` | `gemm(A, B, C)` | output first |
| epilogue | `apply(op, D, AB)` | (fused, no CuTe twin) | output first |

## Benchmarks

- Score of record: arithmetic flops done divided by end-to-end wall-clock. All loads, stores and copies are paid in the denominator.
- An mma-only rate is never an achievement metric. No percent-of-peak claims. No parity claims.
- Optimizing a kernel is mostly optimizing data movement. Keeping the cores busy is the goal.
- Roofline terms (bytes moved, achieved bandwidth, compute ceiling) are diagnostics that attribute time. They are never scores.

## Kernel file structure

GPU-suitable kernels use flat-index iteration (`for i: tv(i) = ...`).
This is acceptable on GPU. Divmod is hidden by parallelism.
CPU kernels may use contiguity-fused paths.

| Category | File |
|----------|------|
| Fill (GPU) | `k_layout_fillwith_gpu.nim` |
| Fill (CPU) | `k_layout_fillwith_cpu.nim` |
| Copy (GPU) | `k_layout_copy_gpu.nim` |
| Copy (CPU) | `k_layout_copy_cpu.nim` |
| GEMM | `k_layout_gemm.nim` |
| Epilogue | `k_layout_gemm_epilogues.nim` |

# Ceramic

Ceramic provides layout algebra and tensor primitives in Nim for CPU and GPU execution.

Ceramic exports Layout[Shape, Stride] and Int[N] types, layout construction, transformations, algebra, indexing, tensor types and kernels.

GPU code generation is performed by Crucible.

Public entry point is ceramic.nim.

## Capabilities

### Layout algebra

Core types
- Layout[Shape, Stride] and Int[N] in src/layouts_datatypes.nim and src/int_tuples.nim

Layout construction
- make_layout, col_major_strides, compact_order, LayoutCT in src/layout_constructors.nim

Transformations and selectors
- mode, isCompact, filter_zeros, padRight, padLeft,
  mapLeavesWith, upcast, downcast, zipModes, groupModes,
  takeModes, selectModes, replaceMode in src/layouts.nim

Algebra
- coalesce, complement, compose, logical_divide, zipped_divide,
  right_inverse, left_inverse, blocked_product, raked_product,
  tile_to_shape in src/layout_algebra.nim

Indexing
- crd2idx, idx2crd, slice, dice, X/Y markers in src/layout_indexing.nim and src/layout_indexing_gpu.nim

Tests
- tests/test_layout_algebra.nim
- tests/test_layout_operators.nim
- tests/test_layout_indexing.nim
- tests/test_int_tuples.nim

### CPU and GPU kernels

| Op | CPU | GPU |
|----|-----|-----|
| fill | src/k_layout_fillwith_cpu.nim | src/k_layout_fillwith_gpu.nim |
| copy | src/k_layout_copy_cpu.nim | src/k_layout_copy_gpu.nim |
| GEMM | microkernels | src/k_layout_gemm.nim |
| epilogue | fused into GEMM | src/tile_algebra/epilogues.nim |

CPU kernels fuse contiguous trailing dimensions into copyMem and zeroMem and use stride-sorted nested loops otherwise.

GPU kernels use flat-index crd2idx iteration.

### CPU GEMM benchmark

benchmark/bench_ex02_matmul_cpu_simd.nim benchmarks three CPU GEMM variants against OpenBLAS/cblas.
It uses square float32 matrices at sizes 128, 512, 1024, 1920.

Variants
- examples/ex02a_matmul_handtuned.nim
- examples/ex02b_matmul_layout_algebra.nim
- benchmark/laser_matmul/gemm.nim

Numerical correctness is asserted against Laser reference and cblas via maxAbsErr with allClose tolerance 5e-4.

Layout-algebra GEMM reports within ~3 percent of OpenBLAS.

Run with -d:cblas to include OpenBLAS comparison.

Microkernels are in benchmark/laser_matmul/gemm_ukernel_*.nim and examples/ex02_matmul_microkernels/.

## Status

Layout algebra, tensor types, CPU fill and copy kernels are functional and tested.

GPU code generation is performed by Crucible.

GPU batch GEMM requires work.
sgemm_1 port in experiments/nvidia_cutlass_cute_tutorial/sgemm_1.nim has passing NVRTC kernel tests but full kernel fails.

## Source layout

```
workspace/ceramic/
  ceramic.nim
  AGENTS.md
  src/
    int_tuples.nim
    layouts_datatypes.nim
    layout_constructors.nim
    layouts.nim
    layout_algebra.nim
    layout_indexing*.nim
    tensor_datatypes.nim
    tensors.nim
    kernel_*_cpu.nim
    kernel_*_gpu.nim
  benchmark/
    bench_ex02_matmul_cpu_simd.nim
    laser_matmul/
  examples/
    ex02a_matmul_handtuned.nim
    ex02b_matmul_layout_algebra.nim
    ex02_matmul_microkernels/
  experiments/
    nvidia_cutlass_cute_tutorial/sgemm_1.nim
  tests/
```

## Build and run

All commands run from the tattletale repo root tattletale/.

Run a single test
```
nim cpp -r --verbosity:0 --hints:off --warnings:off \
  --outdir:build/tests --nimcache:nimcache/tests \
  workspace/ceramic/tests/test_layout_algebra.nim
```

CPU GEMM benchmark
```
nim cpp -r --outdir:build \
  workspace/ceramic/bench/bench_ex02_matmul_cpu_simd.nim
```

GPU kernels are emitted by Crucible and run through NVRTC. See workspace/crucible/AGENTS.md for codegen test commands.

## Related docs

- ARCHITECTURE.md
- AGENTS.md
- Crucible workspace/crucible/AGENTS.md
- tattletale README

## License

Dual-licensed under MIT or Apache-2.0 at your option. See license terms in repository root.

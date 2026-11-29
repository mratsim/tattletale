# Tensorcery

Tensorcery provides a lazy tensor surface for GPU inference.
It erases device details behind a `Tensor` handle.
It uses Ceramic tile algebra and Crucible code generation.
The Chrysalis engine and Transformers consume it.

```mermaid
graph TD
  App[Chrysalis / Transformers] --> Tensorcery
  Tensorcery --> Ceramic[Tile algebra and kernels]
  Tensorcery --> Crucible[Code generation and runtime]
  Ceramic --> Crucible
```

## Public API

`Tensor` is a `ref object` with an engine and a graph node.

| Symbol | Contract |
|---|---|
| `toTensor` | creates a tensor from host data and uploads it |
| `zeros` | allocates a zero-filled tensor |
| `ones` | allocates a one-filled tensor |
| `full` | allocates a constant tensor |
| `eye` | allocates an identity matrix |
| `arange` | allocates a range tensor |
| `shape` | returns the shape of the tensor |
| `strides` | returns the strides of the tensor |
| `dtype` | returns the dtype of the tensor |
| `size` | returns the total element count |
| `item` | downloads a scalar value and evaluates the graph |
| `eval` | evaluates tensors and replaces roots with leaves |
| `+` | elementwise addition |
| `gemm` | general matrix multiply with alpha beta |
| `matmul` | matrix multiply |
| `swapaxes` | view with two axes exchanged |
| `reshape` | view with new shape |
| `transpose` | view with axes reversed |
| `broadcast_to` | view with broadcasted shape |
| `squeeze` | view that removes a size-one axis |
| `expand_dims` | view that inserts a size-one axis |
| `narrow` | view with a window along an axis |
| `split` | returns views that partition an axis |
| `allClose` | returns true when two tensors match within tolerance |
| `rms_norm` | root mean square normalization |
| `linear` | matrix multiply plus optional bias |

## Op catalog

### ops_blas

| Op | Contract |
|---|---|
| `Gemm` | D = alpha·A·B + beta·C over the last two axes |

### ops_neuralnets

| Op | Contract |
|---|---|
| `Linear` | o = x·Wᵀ + b with optional bias |
| `RmsNorm` | RMS normalization along the last axis with optional weight |

### ops_0i1o

| Op | Contract |
|---|---|
| `Zeros` | allocates a zero tensor |
| `Ones` | allocates a one tensor |
| `Full` | allocates a constant tensor |
| `Eye` | allocates an identity matrix |
| `Arange` | allocates a range tensor |

### ops_2i1o

| Op | Contract |
|---|---|
| `Add` | elementwise addition of two tensors |

### ops_reductions

| Op | Contract |
|---|---|
| `AllClose` | elementwise tolerance comparison and reduction to bool |

### ops_metadata

| Op | Contract |
|---|---|
| `Swapaxes` | exchanges two axes as a view |
| `Reshape` | reshapes as a view |
| `Transpose` | reverses axes as a view |
| `BroadcastTo` | broadcasts as a view |
| `Squeeze` | removes size-one axis as a view |
| `ExpandDims` | inserts size-one axis as a view |
| `Narrow` | windowed view along an axis |
| `Split` | partitions axis into equal views |

## Evaluation and batching

Construction builds nodes with placeholder outputs and does not touch the device.

```mermaid
flowchart TB
  Build --> Collect
  Collect --> Allocate
  Allocate --> Enqueue
  Enqueue --> Submit
  Submit --> Collapse
```

Evaluation steps:

| Step |
|---|
| `evalRoots` walks the graph in post-order |
| Collection derives from the node fields |
| Allocation uses `engine.dispatchAlloc` at one site |
| Enqueue uses `batch.enqueue<<(grid, LaneWidth)>> kernel(...)` |
| `enqueue` macro stages kernels with `ctgAccumulateCir` at compile time |
| `batch.finalize` compiles the stream with `ctgArtifact` and `ctgCurrentGeneration` |
| `batch.submit` finalizes and replays the batch |
| `batch.replay` relaunches the recorded batch without recompilation |

Real procs:

| Proc |
|---|
| `recordBatch` |
| `enqueue` |
| `submit` |
| `replay` |
| `finalize` |
| `ctgArtifact` |
| `ctgCurrentGeneration` |

## Tests

Run a single test from the repo root.

```
nim cpp -r --verbosity:0 --hints:off --warnings:off \
  --outdir:build/tests --nimcache:nimcache/tests \
  workspace/tensorcery/tests/ops_0i1o/t_ops_0i1o_metal.nim
```

Suites live under `workspace/tensorcery/tests/` :

| Suite |
|---|
| `ops_0i1o` |
| `ops_2i1o` |
| `ops_blas` |
| `ops_neuralnets` |
| `ops_metadata` |
| `graph` |

The repo requires `nim cpp` builds. Tests must be compiled with the flags above.

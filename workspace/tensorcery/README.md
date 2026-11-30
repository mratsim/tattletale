# Tensorcery

Tensor math with NumPy syntax in Nim with no C++/CUDA framework dependency.
Kernels generated from Nim via Crucible specialize to dtype and tile configuration.
Batched launches replay without recompilation.

The examples assume Nim 2.2, a Metal-capable macOS host, and a GPU.

`item`, `allClose` and `eval` return host results.

Tensorcery sits between application code and GPU code generation.

* Chrysalis and Transformers call it with model math
* Ceramic supplies the tile algebra beneath it
* Crucible generates the GPU code it launches
* Positron supplies portable kernel specs

Model loading, tokenization, and sampling live in Transformers and Chrysalis.
Tensorcery covers tensors, their ops, their views, and their evaluation.

## Quick start

Save the snippet as a file and compile it.

```nim
{.experimental: "views".}
import workspace/crucible
import workspace/ceramic
import workspace/tensorcery

let a = toTensor([1.0f32, 2.0, 3.0, 4.0], [2, 2], runMetal)
let b = toTensor([5.0f32, 6.0, 7.0, 8.0], [2, 2], runMetal)
let c = a.matmul(b)
let want = toTensor([19.0f32, 22.0, 43.0, 50.0], [2, 2], runMetal)
echo c.allClose(want)
```

Compile and run from repository root

```
nim c -r --hints:off --warnings:off --outdir:build/wip --nimcache:nimcache/wip <file>
```

Expected output

```
true
```

Engine creation is implicit on first use.

## Concepts

Tensorcery executes the GPU work on read.

* `toTensor` uploads host data and returns a tensor
* Ops and views record intent. They launch no work
* `item`, `allClose`, and `eval` run the recorded work and return host values

The public API uses NumPy naming.

* Construction functions allocate or import data
* View operations reshape and reorder without copying
* Arithmetic and linear ops build expressions
* `allClose` compares tensors within a tolerance

## Public API

| Symbol | Contract |
|---|---|
| toTensor | creates a tensor from host data and uploads it |
| zeros | allocates a zero filled tensor |
| ones | allocates a one filled tensor |
| full | allocates a constant tensor |
| eye | allocates an identity matrix |
| arange | allocates a range tensor |
| shape | returns the shape of the tensor |
| strides | returns the strides of the tensor |
| dtype | returns the dtype of the tensor |
| size | returns the total element count |
| item | downloads a scalar value and evaluates the graph |
| eval | evaluates tensors and replaces roots with leaves |
| + | elementwise addition |
| gemm | general matrix multiply with alpha beta |
| matmul | matrix multiply |
| swapaxes | view with two axes exchanged |
| reshape | view with new shape |
| transpose | view with axes reversed |
| broadcast_to | view with broadcasted shape |
| squeeze | view that removes a size one axis |
| expand_dims | view that inserts a size one axis |
| narrow | view with a window along an axis |
| split | returns views that partition an axis |
| allClose | returns true when two tensors match within tolerance |
| rms_norm | root mean square normalization |
| linear | matrix multiply plus optional bias |

## Op catalog

### ops_blas

| Op | Contract |
|---|---|
| Gemm | D = alpha·A·B + beta·C over the last two axes |

### ops_neuralnets

| Op | Contract |
|---|---|
| Linear | o = x·Wᵀ + b with optional bias |
| RmsNorm | RMS normalization along the last axis with optional weight |

### ops_0i1o

| Op | Contract |
|---|---|
| Zeros | allocates a zero tensor |
| Ones | allocates a one tensor |
| Full | allocates a constant tensor |
| Eye | allocates an identity matrix |
| Arange | allocates a range tensor |

### ops_2i1o

| Op | Contract |
|---|---|
| Add | elementwise addition of two tensors |

### ops_reductions

| Op | Contract |
|---|---|
| AllClose | elementwise tolerance comparison and reduction to bool |

### ops_metadata

| Op | Contract |
|---|---|
| Swapaxes | exchanges two axes as a view |
| Reshape | reshapes as a view |
| Transpose | reverses axes as a view |
| BroadcastTo | broadcasts as a view |
| Squeeze | removes size one axis as a view |
| ExpandDims | inserts size one axis as a view |
| Narrow | windowed view along an axis |
| Split | partitions axis into equal views |

## Batching

A batch records kernel launches.
`finalize` compiles them and loads the result into the engine.
`replay` reruns a recorded batch without recompilation.

| Proc | Contract |
|---|---|
| recordBatch | start a batch on an engine |
| enqueue | add a kernel launch to the batch |
| finalize | compile the recorded kernels and load them into the engine |
| submit | finalize, then launch the batch |
| replay | launch a recorded batch again without recompilation |

## Tests

Tests live in `workspace/tensorcery/tests`. Each class has a suite:

| Suite | Covers |
|---|---|
| ops_0i1o | construction ops |
| ops_2i1o | elementwise ops |
| ops_blas | matrix multiply |
| ops_neuralnets | rmsnorm, linear, ffn |
| ops_metadata | view ops |
| ops_reductions | allClose |
| graph | eval semantics |

Metal backs the suites. Run one file from the repository root:

```
nim c -r --verbosity:0 --hints:off --warnings:off --outdir:build/tests --nimcache:nimcache/tests workspace/tensorcery/tests/ops_blas/t_ops_blas_metal.nim
```

Compile the suites with `nim c`. The C++ backend (`nim cpp`) fails to link these tests
with duplicate vtable symbols.

## Where next

* `workspace/tensorcery/DESIGN.md` for the graph and eval design
* `workspace/crucible/AGENTS.md` before editing the code generation layer
* `AGENTS.md` at the repository root for build, test, and style rules

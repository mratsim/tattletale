# Tattletale Workspace

This directory contains the subprojects that make up the Nim GPU stack for inference.
Each workspace/<name>/ directory has a <name>.nim entry file that re-exports its src modules.
See ARCHITECTURE.md for how the projects connect from model intent to emitted GPU code.
Agent guidelines live in AGENTS.md, crucible/AGENTS.md and ceramic/AGENTS.md.

## Importing packages

Each project exposes a <name>.nim shim at the workspace root.
The shim imports the project's public entry module and re-exports its API.

```nim
# workspace/crucible.nim
import workspace/crucible/crucible
export crucible
```

Import the shim to pull in a project's core modules under one name.

```nim
import workspace/ceramic        # layout algebra and tensor views with CPU and GPU kernels
import workspace/crucible       # Nim macros that emit CUDA, OpenCL, Vulkan, WebGPU and Metal source
import workspace/tensorcery     # lazy tensor expressions with eval and views
import workspace/transformers   # inference engine with pure forward passes and KV cache
import workspace/libtorch       # libtorch tensor layer
import workspace/toktoktok      # BPE tokenizer
import workspace/safetensors    # model I/O
import workspace/data_structures/wavl_trees # WAVL tree with longest prefix match
import workspace/positron       # inference primitives and CUDA kernels
```

The workspace shim at workspace/<name>/<name>.nim re-exports the package's public API. The public entry module varies per package.
See ARCHITECTURE.md for how the projects connect.

## Quick start

Save the snippet as a file and compile it.

```nim
echo true
```

Compile and run from repository root

```
nim c -r --hints:off --warnings:off --outdir:build/wip --nimcache:nimcache/wip <file>
```

The program prints true.

## Showcase

### Crucible

Crucible generates GPU source from Nim device functions.
It lowers Nim bodies to a backend neutral IR and emits native source at compile time.
The runtime compiles the emitted source and launches kernels.
BatchCommands records launches at compile time and replays them without recompilation.

* crucible/README.md
* crucible/ARCHITECTURE.md
* crucible/crucible.nim
* crucible/src/codegen/gpu_compiler.nim

### Ceramic

Ceramic provides layout algebra and tensor primitives for CPU and GPU execution.
Compile-time shape and stride combination turns tile size changes into rewrites of kernel index arithmetic and removes hand-indexed loops.
The algebra builds, coalesces and tiles layouts.

* ceramic/README.md
* ceramic/ARCHITECTURE.md
* ceramic/ceramic.nim
* ceramic/src/layout_algebra.nim

## Core

### Transformers

Transformers runs model inference with stateless forward passes.
Stateful pieces such as the KV cache live under transformers/src/stateful.
Transformers uses Tensorcery for ops and Crucible for kernels.

* transformers/transformers.nim
* transformers/src/stateful/kvcache.nim
* transformers/src/stateful/kvcache.lean
* transformers/README.md

### Tensorcery

Tensorcery is a tensor library for Nim with lazy expressions and GPU execution on read.
Operations and views record intent without launching work.
Reading a value with item or eval compiles and runs the recorded graph.

* tensorcery/README.md
* tensorcery/DESIGN.md
* tensorcery/src/tensors_public_api.nim
* tensorcery/src/compute_graph/eval.nim

### LibTorch

LibTorch wraps the C++ libtorch runtime.
LibTorch provides tensor ops and neural network primitives for host work.

* libtorch/libtorch.nim
* libtorch/src/tensors.nim
* libtorch/src/tensors_nn.nim

### Positron

Positron provides inference primitives and Nim wrappers for activations and Hadamard transforms.
Positron links a CUDA static library with fp16 RMSNorm and block Hadamard rotate.

* positron/README.md
* positron/positron.nim
* positron/src/kernels/portable/

### Toktoktok

Toktoktok encodes and decodes text with BPE tokenizers.
Toktoktok supports tiktoken compatible serialization and regex based pre-tokenization.

* toktoktok/toktoktok.nim
* toktoktok/src/bpe_codec.nim
* toktoktok/src/serialization.nim

### Safetensors

Safetensors reads safetensors model files and provides access to libtorch tensors.
Safetensors provides zero-copy views for host and GPU use.

* safetensors/safetensors.nim
* safetensors/src/safetensors.nim
* safetensors/src/safetensors_libtorch.nim

### Data structures

Data structures implements a WAVL tree for longest prefix match and backs the KV cache.

* data_structures/wavl_trees.nim
* data_structures/src/wavl_trees.nim
* data_structures/src/wavl_trees.lean

## Utility

Bencher provides benchmarking and reporting helpers.

* bencher/bencher.nim
* bencher/src/benchmarking.nim

Cpuplatforms provides x86 CPU detection and SIMD helpers.

* cpuplatforms/loadtime_functions.nim
* cpuplatforms/x86/cpudetect_x86.nim

Pcre2 provides vendored PCRE2 bindings.

* pcre2/pcre2.nim
* pcre2/vendor/pcre2/

## Formal verification

Correctness critical stateful structures are formalized in Lean4.
Specs are symlinked from formalities/.

* data_structures/src/wavl_trees.lean proves the intrusive WAVL tree in Lean 4.
* transformers/src/stateful/kvcache.lean defines PagedRadixTrie KV cache.

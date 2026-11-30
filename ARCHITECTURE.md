# Tattletale Architecture

## Golden rules and key facts

* The codebase is layered top-down. A layer may depend on layers below it.
* A layer never depends upward.
* `transformers` is the inference engine. It consumes tokenizer, tensor layer, model I/O and portable kernels.
* `crucible` emits native GPU code for CUDA, OpenCL, Vulkan and WebGPU.

* The layer stack is documented in the Mermaid diagram in this file.
* File paths, module names and extension points are fixed.

## Overview

Tattletale is an inference engine written in Nim.
Nim compiles to C, C++ or JavaScript.
Nim provides macros for compile-time code generation.
Tattletale uses macros to transform Nim code into CUDA, OpenCL, Vulkan or WebGPU code at compile time or at runtime.

This document describes the monorepo organization and how the pieces connect, from an inference goal down to emitted GPU code.

Goals are stated in [`README.md`](README.md).
Development conventions live in [`AGENTS.md`](AGENTS.md).
See [`workspace/README.md`](workspace/README.md) for a per-project catalog.

## Layer stack

The codebase is layered top-down.

```mermaid
flowchart TB
    subgraph App ["Application"]
        APP["Embedded single binary<br/>callable from C / C++ / Rust / Python"]
    end

    subgraph Engine ["Inference engine (workspace)"]
        TR["transformers<br/>inference engine, KV cache"]
        TC["toktoktok<br/>tokenizer (BPE)"]
        SF["safetensors<br/>model I/O"]
        LT["libtorch<br/>tensor layer"]
    end

    subgraph Kernels ["Kernel / codegen stack (workspace)"]
        CE["ceramic<br/>layout algebra + GEMM kernels"]
        CR["crucible<br/>GPU kernel code generator"]
        PO["positron<br/>portable + CUDA kernels"]
    end

    subgraph HW ["Hardware"]
        H["CUDA / OpenCL / Vulkan / WebGPU"]
    end

    APP --> TR
    TR --> TC
    TR --> SF
    TR --> LT
    TR --> CE
    TR --> PO
    CE --> CR
    PO --> CR
    CR --> H
```

Dependencies are transitive.
The engine builds on the tensor, tokenizer and model-I/O layers.
The code-generation stack builds on the layout algebra and kernel specs to emit native GPU code.

## How the pieces connect

The data flow runs top-down from an inference goal to emitted GPU code.

**`transformers`** ([`workspace/transformers/transformers.nim`](workspace/transformers/transformers.nim))
* inference engine with stateless pure forward() functions
* design in [`workspace/transformers/docs/DESIGN.md`](workspace/transformers/docs/DESIGN.md)
* KV cache in [`workspace/transformers/src/stateful/`](workspace/transformers/src/stateful/)

**`toktoktok`** ([`workspace/toktoktok/toktoktok.nim`](workspace/toktoktok/toktoktok.nim))
* BPE tokenizer that turns text into token sequences
* codec in [`workspace/toktoktok/src/bpe_codec.nim`](workspace/toktoktok/src/bpe_codec.nim)

**`safetensors`** ([`workspace/safetensors/safetensors.nim`](workspace/safetensors/safetensors.nim))
* loads model weights from safetensors files
* libtorch bridge in [`workspace/safetensors/src/safetensors_libtorch.nim`](workspace/safetensors/src/safetensors_libtorch.nim)

**`libtorch`** ([`workspace/libtorch/libtorch.nim`](workspace/libtorch/libtorch.nim))
* wraps the C++ libtorch runtime
* tensors in [`workspace/libtorch/src/tensors.nim`](workspace/libtorch/src/tensors.nim)
* tensors nn in [`workspace/libtorch/src/tensors_nn.nim`](workspace/libtorch/src/tensors_nn.nim)
* README states libtorch dependency removal not implemented (assumed).

**`ceramic`** ([`workspace/ceramic/ceramic.nim`](workspace/ceramic/ceramic.nim))
* layout-algebra library, CuTe port
* algebra in [`workspace/ceramic/src/layout_algebra.nim`](workspace/ceramic/src/layout_algebra.nim)
* kernels in [`workspace/ceramic/src/kernel_gemm_gpu.nim`](workspace/ceramic/src/kernel_gemm_gpu.nim)

**`positron`** ([`workspace/positron/positron.nim`](workspace/positron/positron.nim))
* portable kernel specs in [`workspace/positron/src/kernels/portable/`](workspace/positron/src/kernels/portable/)
* prebuilt CUDA library from [`workspace/positron/make_libpositron_cuda.cu`](workspace/positron/make_libpositron_cuda.cu)
* wired through [`workspace/positron/libpositron_cuda.nim`](workspace/positron/libpositron_cuda.nim)

**`crucible`** ([`workspace/crucible/crucible.nim`](workspace/crucible/crucible.nim))
* GPU kernel code generator, Nim macros emit CUDA, OpenCL, Vulkan and WebGPU code
* generator in [`workspace/crucible/src/codegen/gpu_compiler.nim`](workspace/crucible/src/codegen/gpu_compiler.nim)
* backends in [`workspace/crucible/src/codegen/backends/`](workspace/crucible/src/codegen/backends/)
* ABIs in [`workspace/crucible/src/abis/`](workspace/crucible/src/abis/)

## Repo layout

```
tattletale/
├── README.md              # project goals and highlights
├── AGENTS.md              # build/test/lint and conventions
├── ARCHITECTURE.md        # this document
├── config.nims            # Nim build configuration and task aliases
├── formalities/           # symlinks to Lean4 formal specs (kvcache, wavl_tree)
├── docs/                  # design notes (design/, dev/)
├── examples/              # end-to-end examples (build outputs only)
├── papers/                # reference material (CuTe layout, data structures, matmul)
├── _experimental/         # exploratory code (cutile, nimcuda)
└── workspace/
    ├── README.md          # per-project catalog
    ├── transformers/      # inference engine + KV cache
    ├── toktoktok/         # BPE tokenizer
    ├── safetensors/       # model I/O
    ├── libtorch/          # tensor layer
    ├── ceramic/           # layout algebra + GEMM kernels
    ├── crucible/          # GPU kernel code generator
    ├── positron/          # portable + CUDA kernels
    ├── data_structures/   # WAVL tree + longest-prefix-match
    ├── bencher/           # benchmarking
    ├── cpuplatforms/      # x86 CPU detection / SIMD
    └── pcre2/             # vendored PCRE2 bindings
```

Each `workspace/<name>/` directory has a `<name>.nim` entry file that re-exports its `src/` modules.

## Extension points

* Add hardware backend: [`workspace/crucible/src/codegen/backends/`](workspace/crucible/src/codegen/backends/)
* Add hardware ABI: [`workspace/crucible/src/abis/`](workspace/crucible/src/abis/)
* Add portable kernel: [`workspace/positron/src/kernels/portable/`](workspace/positron/src/kernels/portable/)
* Add CUDA kernel: [`workspace/positron/src/kernels/cuda/`](workspace/positron/src/kernels/cuda/)

* Add layout algebra: [`workspace/ceramic/src/layout_algebra.nim`](workspace/ceramic/src/layout_algebra.nim)
* Add ceramic kernel: [`workspace/ceramic/src/`](workspace/ceramic/src/)
* Add model: [`workspace/transformers/src/models/`](workspace/transformers/src/models/)
* Pass pipeline: [`workspace/crucible/src/codegen/gpu_compiler.nim`](workspace/crucible/src/codegen/gpu_compiler.nim)

## Formal verification

Tattletale uses Lean4 to formalize its stateful data structures.

* [`workspace/data_structures/src/wavl_trees.lean`](workspace/data_structures/src/wavl_trees.lean) - intrusive WAVL tree formalization.
* [`workspace/transformers/src/stateful/kvcache.lean`](workspace/transformers/src/stateful/kvcache.lean) - KV cache formalization.

Both are symlinked from [`formalities/`](formalities/).
See [`formalities/README.md`](formalities/README.md).

## Related documents

| Document |
|---|
| [`workspace/README.md`](workspace/README.md) - per-project catalog |
| [`workspace/crucible/README.md`](workspace/crucible/README.md) |
| [`workspace/crucible/ARCHITECTURE.md`](workspace/crucible/ARCHITECTURE.md) |
| [`workspace/ceramic/README.md`](workspace/ceramic/README.md) |
| [`workspace/ceramic/ARCHITECTURE.md`](workspace/ceramic/ARCHITECTURE.md) |
| [`workspace/transformers/README.md`](workspace/transformers/README.md) |
| [`workspace/transformers/ARCHITECTURE.md`](workspace/transformers/ARCHITECTURE.md) |
| [`workspace/transformers/docs/DESIGN.md`](workspace/transformers/docs/DESIGN.md) |
| [`docs/dev/CONVENTIONS.md`](docs/dev/CONVENTIONS.md) |
| [`docs/dev/Nim-C++_compat.md`](docs/dev/Nim-C++_compat.md) |
| Agent guidelines: [`AGENTS.md`](AGENTS.md) |
| Agent guidelines: [`workspace/crucible/AGENTS.md`](workspace/crucible/AGENTS.md) |
| Agent guidelines: [`workspace/ceramic/AGENTS.md`](workspace/ceramic/AGENTS.md) |

## License

Dual-licensed under either of the MIT license or the Apache License, Version 2.0, at your option.
Every source file includes this header.
See, for example, [`workspace/positron/libpositron_cuda.nim`](workspace/positron/libpositron_cuda.nim).

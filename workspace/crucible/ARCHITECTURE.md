# Crucible Architecture

Crucible generates GPU source or SPIR-V binary from Nim kernel bodies at compile time.
The design uses one intermediate representation CIRv2, a compile-time IR, one pass pipeline, a sequence of IR transforms,
one printer per target. Crucible acts as a compiler.

## Position in the stack

Crucible forms the base layer of the GPU stack.
`workspace/ceramic/` and `workspace/positron/` build on it.
Codegen macros produce output during Nim semantic analysis.
External toolchains consume the output.

| Toolchain | Input | Output |
| --- | --- | --- |
| NVRTC | CUDA C++ | PTX |
| glslangValidator | GLSL | SPIR-V |
| dxc | HLSL | SPIR-V |
| OpenCL ICD | OpenCL C | device binaries |
| wgpu-native | WGSL | ingested directly |
| Objective-C runtime | MSL | metallib |

## Module layering

One import satisfies use: `import workspace/crucible`.

| Module | Role |
| --- | --- |
| `crucible.nim` | Top-level API, re-exports curated surface and GPU builtins |
| `src/crucible_public_api.nim` | Engines, device memory, launch sugar, codegen macros, no builtins |
| `src/crucible_gpu_builtins.nim` | Builtin vocabulary callable from kernel bodies |
| `src/crucible_internal_compiler.nim` | Test surface for `tests/ir/`, re-exports compiler internals |

## CIRv2 intermediate representation

`src/codegen/ir/cirv2_lang.nim` defines CIRv2.
CIRv2 is an ordinary Nim object-variant tree usable at macro time,
shaped as a Final IR.

Shape rules:

| Rule | Form |
| --- | --- |
| Control flow | Statement-based: `sIte`, `sLoop`, `sCase`, `sScope` |
| Calls | `eCall` is an ordinary value node in any operand position, statement calls stay `sCall` |
| Typing | Every typed operation states its type, the `(add Type a b)` discipline where each operation lists its result type before its arguments |
| Inline assembly | First-class: `sAsm`, and `{.emit.}` lowers to the same shape as `sEmit` |

Tree composition:

| Node | Contents |
| --- | --- |
| `CirModule` | Nominal type declarations, proc set, program-scope declarations, analysis records |
| `CirProc` | One proc or kernel: name, typed params, return type, statement body, kernel and linkage flags |
| `CirStmt` | Statement vocabulary, Leng names |
| `CirExpr` | Expression vocabulary, Leng names, every typed operand states its type |
| `CirType` | Closed kind set: scalars by bit width, vectors, pointers, nominal structs, arrays, spans, proc types |

Pointer types and span types name memory class through `AddressSpace`.
`caThread` names per-thread registers and is the unannotated default.
`caThreadgroup`, `caConstant`, and `caDevice` name shared classes.

The frontend derives a value's class once at the boundary.
Passes never re-derive it.

Type identity uses two contracts.

* `sameType` compares nominal structs by name.
  Every other kind compares field by field recursively
* structural identity in `resolveStructType` registers a struct once per field list.
  First registration wins, so two type texts reaching one structure share one
  registered struct and one name

`src/codegen/ir/cirv2_build.nim` defines the constructors.
`src/codegen/ir/cirv2_pretty.nim` renders the tree as an s-expression dump for tests
and pass development.

`src/codegen/ir/ast_datatypes.nim` keeps the small cross-boundary vocabulary.
`BackendKind` names runtime engines, `GpuTypeKind` enumerates builtin scalar and vector types.
`GpuContext` is the compilation state handed to a printer.
Its `module` field is the CIRv2 module after the pass registry.

## Pipeline

Each target exposes one untyped macro:
`cuda:`, `opencl:`, `glsl:`, `webgpu:`, `metal:`, `hlsl:`, `spirv:`.
The macro in `src/codegen/gpu_compiler.nim` records the compile target.
It delegates to a typed macro that runs four steps.

1. `lowerCirv2` lowers the typed body to a `CirModule`, refusal becomes a compile-time error
2. `buildPipeline` materializes the target's pipeline from the table in `gpu_compiler.nim`, one ordered column per target
3. `runPasses` executes the registry in that order, refusal becomes a compile-time error
4. `backends_api.codegen` prints the module with the target's printer, `spirv` encodes binary words instead

```mermaid
flowchart LR
    B["Nim kernel body"] --> F["frontend/nim_to_crucible<br/>lowerCirv2"]
    F --> M["CirModule"]
    M --> P["PassRegistry<br/>normalize - lower - analyze - validate"]
    P --> M2["CirModule, final form"]
    M2 --> PR["printers backends/*_lang<br/>+ spirv encoder"]
    PR --> S["CUDA C++ / OpenCL C / GLSL /<br/>WGSL / MSL / HLSL / SPIR-V words"]
```

### Stages

Every target registers the first three stages in the same order:
statement-expression rewriting, value normalizations, reshaping passes.
Divergence starts at reserved-word rename.

| Stage | Registration | Passes |
| --- | --- | --- |
| Legalization | `registerRewriteStmtsExprs` | `rewriteStmtsExprs`, rewrites statement-expressions into statement position, in front of the statement reading the value or inside the branch computing it |
| Value normalization | `registerValueNormalizations` | `resolveBoolDomain` bool operator domain, `typeLiterals` literal use-site types, `completeConstructors` constructor field order and zero fill |
| Reshaping | `registerReshapingPasses` | `bindCompoundAssignTemps`, binds compound-assignment targets that contain calls into temps |
| Shared lowering | `registerSharedLoweringPasses` | `lowerSpans`, splits `openArray` spans into pointer + length pairs |
| Reserved rename | one table row per text target | `registerRenameReservedIdentifiers` with the target's reserved-word set as data |
| Target lowering | one table row per pass | target's storage-model transforms, table below |
| Analysis | one table row per pass | target's feature scan, struct layouts, call graph, or binding records |
| Validation | `registerValidationPostPasses` | `validateAddressSpaceCasts`, `validateConstantWrites`, check-only, every column runs them last |

### Pass records

`src/codegen/passes/pass_datatypes.nim` defines machinery.

| Record | Contract |
| --- | --- |
| `PassKind` | `pkValidation` refuses on invariant violation, `pkTransform` rewrites IR, `pkAnalysis` computes metadata and changes nothing |
| `CirPass` | Name, kind, description, `run` over module |
| `runPasses` | Executes registry in registration order, refuses a `pkTransform` registered after a `pkAnalysis`, returns first refusal, runs `verifyModule` once at final pass boundary when module sets `verifyIR` |

The table in `gpu_compiler.nim` is the single source of execution order:
one ordered column per target, entry position is execution position, no scheduler.
A pass run takes the module in place and returns its refusal:
empty string when clean, else first refusal.

Refusal channel is pure strings, no exceptions cross pipeline.

### Target lowering and analysis

| Target | Lowering passes | Analysis passes |
| --- | --- | --- |
| CUDA | `decomposeArrayAssign`, reserved-word rename, address-space callee instantiation | `cudaScanModuleFeatures`, warp-reduction kinds the printer templates emit |
| MSL | `decomposeArrayAssign`, `explodeKernelStructs`, const_mem hoist to program scope, device-fn smem hoist to reference parameters, kernel smem locals kept in-body, coordinate builtins threaded to device functions, address-space callee instantiation | none, MSL printer reads no analysis record |
| OpenCL | `decomposeArrayAssign`, `explodeKernelStructs`, const_mem hoist, by-value struct parameters as hidden thread pointers, address-space callee instantiation | `openclScanModuleFeatures` |
| GLSL | `glslQualifyVarParams`, var parameters retype to pointee, pointer-local dissolution, program-scope hoist of smem and const_mem, address-space callee instantiation | ref-block registration, `glslScanModuleFeatures`, `glslComputeStructLayouts` std430 |
| WGSL | struct-argument explosion, pointer-local dissolution, bool kernel-parameter reads rewritten to `!= 0u` comparisons, program-scope hoist, address-space callee instantiation, pointer-param call inlining | struct-reference set, `wgslScanModuleFeatures` `enable f16`, `wgslComputeStructLayouts` launch ABI |
| HLSL | `hlslMaterializeNumWorkgroups`, pointer-local dissolution, reserved-word rename, const_mem hoist, address-space callee instantiation | `hlslClassifyParams` per flavor, struct-reference set, `hlslCallGraphAnalysis` with recursion refusal |
| SPIR-V | `spirvPatchBoolToI32`, bool kernel parameters and bool globals retype to i32 storage | none |

Shared passes notes.

* `explodeKernelStructs` expands kernel parameters of struct type with pointer fields into flat leaves.
  One buffer binds per leaf on flat-resource targets: Metal, WebGPU, OpenCL
* `decomposeArrayAssign` rewrites whole-array assignment into `__builtin_memcpy` calls.
  No C-family target expresses array copy
* Reserved-word rename appends suffix `_nim` at every emitted site.
  WGSL additionally prefixes every `__`-headed name with `wgsl_`
* `instantiateAddressSpaceGenerics` specializes module callees whose pointer arguments name another address space than the formal.
  One variant prints per space, every text target except SPIR-V registers pass

CUDA registers no pipeline pass of its own, storage model lives around table.

* frontend materializes every `var T` call argument as address-of over lvalue.
  Nim sem rejects computed value for `var T` parameter before anything reaches CIRv2
* by-value array parameters decay to `const T name[]` at printer
* printer owns warp-reduce templates, braced init lists, coordinate arithmetic.
  Printer also owns qualifier set, kernel linkage, barrier and atomic names

## Analysis-last invariant

Pass registry has no invalidation: a pass runs once, in registration order.
No transform may run after analysis.

Each target registers analysis passes `pkAnalysis` after last transform and before check-only validation stage.
Printer reads stored records from `CirModule` and never rescans:
`features`, `layouts`, `callGraph`, `structRefs`, `paramClasses`, `refBlocks`.

`runPasses` refuses a transform registered after analysis.
Analysis-last placement is the table's column shape in `gpu_compiler.nim`,
analysis entries close every column that has them.

## Printers

Six text printers live in `src/codegen/backends/`:
`cuda_lang`, `opencl_lang`, `glsl_lang`, `wgsl_lang`, `msl_lang`, `hlsl_lang`.
SPIR-V encoder `spirv_shader_lang` sits beside them.

Printers walk final module and emit text, they do not reason about semantics.
Printer refusal is compile-time error naming construct.

Two shared layers keep printers thin.

* `print_common.nim`: statement and expression walk, C declarator engine, literal tokens, loop text
* `targets_registry.nim` and `targets_rows.nim`: printers' static entries as ordinary per-target constants

`backends_api.nim` dispatches `codegen` on static `Backend` value.
Compiler folds dispatch to direct call.
`Backend` names text printers, `BackendKind` names runtime engines.
Two enums stay separate.

## Frontend

`src/codegen/frontend/nim_to_crucible.nim` lowers typed macro body to CIRv2,
one Nim node in, one IR node out.
`nim_type_resolvers.nim` resolves types and overloads during IR construction.

Procs intern through frontend proc registry: one entry per proc identity.
Emitted name is registered at first registration, second claimant of base name suffix.
Construct outside supported closure refuses through refusal channel.
Macro turns refusal into compile-time `error` naming construct.

## Runtime

Compile-time macro result is source string or SPIR-V words.
Runtime layer turns it into executing kernel.

| Layer | Files | Role |
| --- | --- | --- |
| Engine facades | `src/runtime/engines/` | `newEngine`, `ingest`, device memory, user-facing API per backend |
| Platform sessions | `src/runtime/backends/` | Library loading, device discovery, source to artifact compilation, raw dispatch |
| Launch | `src/runtime/launch/` | `launchKernel` with chevron sugar, `launchDeviceFn` with typed `do:` schedule block, argument packing |
| Bindings | `src/abis/` | Raw C FFI: CUDA driver + NVRTC, OpenCL, Vulkan, Objective-C |
| Errors | runtime-wide | Runtime refusals call `raiseAssert` immediately: stacktrace is location record |

### Batching

BatchCommands provides compile-time staging and runtime replay of kernel launches.
Public API surfaces `recordBatch`, `enqueue`, `submit`, `replay`, `finalize`,
`BatchCommands`, `BatchEntry`, `EnqueueSugar`, `EnqueueProxy`,
`EnqueueProxyCt`, chevrons `<<`/`>>`.

Compile-time state lives in `ctgPendingKernels`, `ctgPendingIndex`,
`ctgGenerationCount`. `ctgCurrentGeneration` reads the generation counter.
`ctgArtifact(kind, gen)` materializes one artifact per backend for generation `gen`.
Staging accumulates distinct procdefs per backend and bridge name.

`batch.enqueue << grid, blk >> kernel(...)` records launch configuration and kernel arguments.
The chevron stage captures grid and block size, validates shape,
and queues an entry in the `BatchCommands` object.

* `finalize` computes `batchGen = ctgCurrentGeneration(kind)`, sets `batch.artifact` and calls `engine.ingest`.
* `submit` expands to `finalize` and `replay`.
* `replay` re-ingests the artifact if needed and launches entries in enqueue order.
* `engine.ingest` is a no-op on identical source. Metal implements the check in `metal_api.nim`.

Vulkan, OpenCL and WebGPU enqueue sites also compute per-entry artifacts
via `spirv`, `opencl` and `webgpu` calls and store them in the entry record.

Batching lifecycle:

```mermaid
flowchart LR
  A[engine.recordBatch()] --> B[batch.enqueue<<grid,blk>> kernel]
  B --> C[staging via ctgPendingKernels and ctgGenerationCount]
  C --> D[finalize computes ctgArtifact for generation]
  D --> E[engine.ingest artifact, no-op on identical source]
  E --> F[replay launches entries in order]
  F --> G[submit = finalize + replay]
```

## Enforcement map

| Invariant | Enforcement |
| --- | --- |
| Registration order is execution order | `runPasses` iterates registry in registration order, no scheduler |
| Transform never runs after analysis | `runPasses` refuses when `pkTransform` follows `pkAnalysis` |
| Pass-boundary scope closure and emitted-name uniqueness | `verifyModule` via `runPasses`, gated on module `verifyIR` field, `-d:CIR_verify` defaults |
| Refusal anywhere is compile-time error naming construct | Macros call `error()` on frontend and pipeline refusals, `codegenModule` calls `error()` on printer refusal |
| Analysis result survives only with no transform after it | Registration sequence in `gpu_compiler.nim`, registry has no invalidation |
| Target static data complete and consistent | `checkScalarRow`/`checkScalarRowsTogether` static block in `targets_rows.nim`, missing entry is compile error at printer lookup site |
| Passes layer exports only `register*` procs | `passes-export` linter rule |

## Refusals and testing

Refusals flow end to end as strings, no exceptions cross pipeline.

| Stage | Refusal path |
| --- | --- |
| Frontend | `lowerCirv2` returns first refusal, macro raises as compile error |
| Passes | `runPasses` returns first pass refusal, macro raises |
| Printer | Walk records first refusal, `codegenModule` raises |

No negative-compile test runs automatically, expected compile failure is `manual_` file run by hand.
Pass-level checks run through `PassRegistry` on module built by same builders frontend uses,
inside kernel test through public API.

Compiler change answers behavioral checks, never byte identity.

* kernels launch and compare output to expected results
* compile time is close to recorded measurements
* runtime performance is unchanged
* maintenance line count goes down

Every test launches through `engine.launchKernel()` or `engine.launchDeviceFn()`,
ingestion alone is not a test.
`AGENTS.md` documents test conventions and run commands.

## Extension points

### Adding a pass

1. Implement transform or check over `CirModule` in file under `src/codegen/passes/`, file-local
2. Give it a `register*` proc with name, kind, description, and `run`. Implementations stay file-local, `register*` is the public surface
3. Add register proc to every target's table column that runs pass, in execution position
4. Verify behavior end to end: kernel test through public API which launches and compares output, plus per-backend test when output changes

### Adding a target

| Step | Action |
| --- | --- |
| Printer | Add printer under `src/codegen/backends/`, import `print_common`, state target rows in `targets_rows.nim` |
| Dispatch | Add `Backend` value in `backends_api.nim` and `codegen<Target>` macro in `gpu_compiler.nim` |
| Pipeline | Add target ordered column to table in `gpu_compiler.nim`: rename, lowering, analysis, validation rows in execution position |
| Runtime | Add platform session `src/runtime/backends/`, engine facade `src/runtime/engines/`, raw bindings `src/abis/`, `BackendKind` value in `ast_datatypes.nim` |
| Tests | Add `tests/codegen/<backend>/` suite, target that cannot auto-run gets `manual_` files |

## Related docs

* `README.md`: capability proof, source layout, run commands, builtin vocabulary and per-backend idiom matrix
* `AGENTS.md`: test conventions, emitted-output policy, benchmarks
* `workspace/ceramic/` and `workspace/positron/`: inputs Crucible consumes

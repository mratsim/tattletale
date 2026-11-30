# Tattletale Agent Guidelines

AI coding tool guidelines for the Tattletale repository.

## Golden rules and key facts

* No speculative code. A feature nobody asked for, an option nobody sets, an abstraction with one implementation dies before it enters.
* No overdefensive code. A covered failure gets no second guard.
* No guard without a failing input. A check states the input that fails it, or it is a deletion candidate.

* Check the preexisting primitives first.
* No paraphrase comments. A comment that translates visible code into English words is deleted.
* No how-narration comments. A comment that paraphrases visible code or narrates obvious steps dies.
  Narration of non-trivial control flow the code cannot show is content.

| Rule |
|------|
| Read the AGENTS.md of the directory before you edit it |
| Read `.agents/skills/engineering-discipline/SKILL.md` before any edit |
| Read `.agents/skills/writing-docs/SKILL.md` for doc comments |
| Never use `std/unittest` in tests that import libtorch. Use `runCppTest` from `libtorch_testutils` |
| Never import `TorchTensor`, `CppVector`, `CppTuple`, `IntArrayRef`, `ArrayRef`, `CppString` past `tensors.nim` / `tensors_nn.nim` |
| Never import `src/raw/abi/` or `src/raw_libtorch` from application code |
| Never use `nim check` in C mode for libtorch code |
| Always run Python via `uv run` |
| Always move tensors to CUDA with `.cuda()` and device constant `kCUDA` (CUDA device enum) for CUDA tests |
| Build tasks come from `config.nims`. Run `nim <task>` from the repository root |

## Project

AI inference library in Nim with C++ backend wrapping libtorch.
It provides tensor operations, safetensors loading, tokenizers, and transformer layers.

Python is used only for test-vector generation.
Use `uv run`.
Develop with PyTorch from `uv` / `.venv` for reference vectors.
Use Python 3.14 per `pyproject.toml`. Do not use the system Python.

## Build / Test / Lint

### Dependencies

From `config.nims`:

```bash
nim install_deps          # runtime: nimpy, jsony, stew, packedjson, iface
nim install_deps_dev      # dev: zip (vendor libtorch), chronos (download test tokenizers)
```

### Tests

All test tasks come from `config.nims`. Run `nim <task>` from this directory.
Each task scans a `tests/` directory recursively for files named `test_*` or `t_*`.
It compiles them with `nim c` or `nim cpp` per `config.nims` into `build/tests/<file>`.
Everything else (`manual_` fixtures, helpers) is skipped.

```bash
nim test_libtorch
nim test_safetensors
nim test_transformers
nim test_toktoktok
nim test_ceramic
nim test_positron_naive    # workspace/positron naive reference tier + ceramic-vs-naive comparisons
nim test_crucible_nvrtc
nim test_crucible_opencl
nim test_crucible_vulkan_via_glsl
nim test_crucible_vulkan_via_hlsl
nim test_crucible_webgpu
```

GPU backed tests require a CUDA GPU with compute capability ≥ 12.0 (`sm_120`).
The test binary fails without one.

Single file:

```bash
nim cpp -r --verbosity:0 --hints:off --warnings:off \
  --outdir:build/tests/test_name --nimcache:nimcache/tests/test_name \
  workspace/path/to/test_file.nim
```

### Vendoring

```bash
nim install_libtorch          # download libtorch (needs zip)
nim download_test_tokenizers  # gpt-2 + llama3 fixtures (needs chronos)
nim make_pytoktoktok          # build pytoktoktok.so for Python import
```

### Python

Always use `uv run`. `.venv` is managed by `uv`:

```bash
uv run --group test-vectors python workspace/module/tests/testgen/generate_vectors.py
```

### CUDA tests

`tattletale/workspace/libtorch/vendor/libtorch.nim` configures rpath.

Build normally. Run with `LD_PRELOAD` to inject `libtorch_cuda.so`:

```bash
# Build normally (no -d:cuda needed)
nim cpp -r --hints:off --warnings:off \
  --outdir:build/wip --nimcache:nimcache/wip \
  workspace/transformers/tests/q_exl3/test_*.nim

# Run with CUDA injected
LD_PRELOAD="$(pwd)/.venv/lib/python3.14/site-packages/torch/lib/libtorch_cuda.so" \
LD_LIBRARY_PATH="$(pwd)/.venv/lib:$(pwd)/.venv/lib/python3.14/site-packages/torch/lib:$(pwd)/.venv/lib/python3.14/site-packages/nvidia/cu13/lib" \
build/wip/test_*.nim
```

Test code must move tensors to CUDA via `.cuda()` and `kCUDA` device.

### Code analysis

Use `nim cpp` only. `nim check` in C mode lies about C++ exceptions.
Hard error on libtorch imports:

```
"You are running 'nim check' in C mode. It will misreport that C++ exceptions can't be caught because they aren't ref objects."
```

## Architecture: Tensor layer

### Tensor: Ref wrapper

`TorchTensor` (raw `importcpp: "torch::Tensor"`) is never public.
It is wrapped in `ref object` `Tensor` (`tensors.nim:29`):

```nim
type Tensor* = ref object
  raw: TorchTensor
```

This avoids Nim C++ FFI issues with value types in containers.
Copy constructor, move-assignment, and default construction of C++ value types cause Nim FFI problems.

Requirement: No C++ types leak past `tensors.nim` / `tensors_nn.nim`.
Allowed types are `TorchTensor`, `CppVector`, `CppTuple`, `IntArrayRef`, `ArrayRef`, `CppString`.
`workspace/libtorch` (`libtorch.nim:1-2`) only re-exports those two.

### wrapLibtorch macro, auto-forwarding

`tensors.nim:177`. Inside a `wrapLibtorch:` block, every `proc`/`func` receives:

1. `{.inline.}` added automatically
2. C++ exceptions → `LibTorchDefect` via `convertLibTorchExceptions` (`tensors.nim:71`)
3. Return wrapped via `wrapTorchTensor` (`tensors.nim:43`), a no-op for non-Tensor returns
4. Inputs unwrapped via `unwrapArg` (`tensors.nim:121`).
`Tensor` → `.raw`, `varargs[int]` → `asTorchView`, `typedesc` → `toScalarKind`

Simple signatures (~95% of procs). `autoForward` (`tensors.nim:138`) generates forwarding body:

```nim
wrapLibtorch:
  func zeros*(size: varargs[int]): Tensor
  func zeros*(size: varargs[int], T: typedesc[SomeTorchType]): Tensor
  func dim*(a: Tensor): int
```

`autoForward` generates this body: `{.inline.} convertLibTorchExceptions: wrapTorchTensor: F.zeros(asTorchView(size))`

Explicit bodies bypass auto-forward. Write wrapping manually (`tensors.nim:505`):

```nim
func `<.`*(a: Tensor, b: Tensor): Tensor {.inline.} =
  convertLibTorchExceptions:
    wrapTorchTensorImpl:
      F.lt(a.raw, b.raw)
```

Templates are always explicit (`tensors.nim:392`):

```nim
template sizes*(a: Tensor): openArray[int] =
  F.sizes(a.raw).asNimView()
```

`wrapTorchTensor` (`tensors.nim:43`): `when typeof(...)` dispatch.
`TorchTensor` → `Tensor`, `CppVector[TorchTensor]` → `seq[Tensor]`, `CppTuple2` → tuple.
No-op otherwise.

### C++ exception handling

`LibTorchDefect` inherits `Defect` (`tensors.nim:69`), which keeps `raises: []` clean.

`convertLibTorchExceptions` (`tensors.nim:71`) catches `TorchError` (`c10::Error`).
It re-raises it as `LibTorchDefect` with the `.what()` message.

`LibTorchDefect` is exported, so test harnesses can `except LibTorchDefect`.

### Module structure (libtorch)

```
workspace/libtorch/libtorch.nim        : re-export tensors + tensors_nn [line 1-2]

PUBLIC (no C++ types leak):
  src/tensors.nim          : Core wrapper (Tensor + ~500 procs)
  src/tensors_nn.nim       : NN functional (activations, losses, SDPA)
  src/tensors_py.nim       : Nim ↔ Python Tensor bridge

INTERNAL (not exported):
  src/raw/abi/torch_tensors.nim   : Pure C++ FFI (~265 procs)
  src/raw/abi/neural_nets.nim     : C++ FFI neural net API
  src/raw/abi/c10.nim             : TorchError, IntArrayRef
  src/raw/abi/std_cpp.nim         : CppStdException, what()
  src/raw/torch_tensors_sugar.nim : asTorchView, indexing macros
  src/raw_libtorch.nim            : Re-exports raw modules
```

## Testing

### Pre-commit linter checks

Activate once per clone. Files are not cloned. The repository ships the scripts.
One command activates them:

    git config core.hooksPath .githooks

or run the `nim hooks_setup` task.

The check routes staged files to the linters and blocks the commit on any counted finding.
Fix the finding, never widen the linter.

Routing:

* doc comments: every staged `.md` file and every file under `.agents/`
* gen scripts, fixtures, and suite Nim files under `workspace/transformers/tests/`

Rule tables live in the linter headers:

* `workspace/transformers/tests/linters/`
* `.agents/skills/writing-docs/tools/lint_docs.py`.

### runCppTest from libtorch_testutils

Use for ALL tests. It catches C++ exceptions and calls `quit(1)` on failure.

```nim
import
  workspace/libtorch/src/tensors,
  workspace/libtorch_testutils

proc runTests*() =
  runCppTest "my test":
    proc(): bool =
      let t = zeros(2, 3, kFloat32)
      doAssert t.dim() == 2
      doAssert t.size(0) == 2
      true

when isMainModule:
  runTests()
```

**NEVER `std/unittest` in libtorch-importing tests.** It cannot catch C++ exceptions.
Happy-path-only tests still need `runCppTest` for error coverage.

### runCppTest API (libtorch_testutils.nim)

| API | Description |
|-----|-------------|
| `runCppTest(name, body)` `:70` | PASS/FAIL print, `quit(1)` on fail |
| `catchExceptions(body)` `:26` | returns `true`/`false`. Catches `TorchError`, `CppStdException`, `LibTorchDefect`, `CatchableError`, `Defect` |
| `assertAllClose(actual, expected, rtol, abstol)` `:90` | Tensor tolerance comparison |
| `assertShape(tensor, expectedShape)` `:119` | Shape check |

| API | Description |
|-----|-------------|
| `printTensor(t, label)` / `printTensorShape(t, label)` `:159/167` | Debug |
| `dataPtrHex(t)` / `shapePtrHex(t)` `:186/190` | Pointer aliasing debug |
| `traceExec(body)` `:146` | Statement execution tracer |

### Test organization

* CI: `tests/test_*.nim` / `tests/t_*.nim`. Manual: `tests/manual_test_*.nim` (multi-GB models)
* Fixtures: `tests/fixtures/` and generator `tests/testgen/`
* `const FIXTURES_DIR = currentSourcePath().parentDir() / "fixtures"`

### Test discipline

* Do not change tests to pass. Provide proof. Use a Python verification script if the test is wrong.
* Comment out code for focus. Re-enable before finish.
* Compile ≠ work. Tests prove work.

## Code style

### General

* Nim 2.2.0+. C++ backend (`nim cpp`).
* Comments scale with need. Short internal procs receive no comment.
Comments carry usage requirements for public procs, background context, and non-trivial control flow.
Doctrine: `.agents/skills/engineering-discipline/SKILL.md`.
* For tensor-heavy code, include expected shapes in comments to ease debugging.

### File organization

* Re-export at root: `workspace/mylib/mylib.nim` exports `src/mylib`
* Tests: `workspace/module/tests/`
* Fixtures: `workspace/module/tests/fixtures/`
* Tasks: `config.nims` only. Never use `.nimble` files.

### Imports

```nim
import std/tables
import std/sequtils  # mapIt

import pkg/jsony

import workspace/libtorch             # Tensor + NN API
import workspace/libtorch as F        # Short alias
import workspace/libtorch/src/tensors # Direct (Tensor, LibTorchDefect)
import workspace/libtorch_testutils   # runCppTest, assertAllClose
import workspace/safetensors
import workspace/toktoktok

import ./internal {.all.}             # Friend modules: test internals
```

**libtorch imports**:

* `workspace/libtorch`: the public API
* `workspace/libtorch as F`: the short alias
* `workspace/libtorch/src/tensors`: the direct import
* **NEVER** `src/raw/abi/` or `src/raw_libtorch` from application code

**Friend modules:** `import ./internal {.all.}` exposes private symbols for testing. Use from sibling test modules only.

### Naming

* Types: PascalCase, `*` public (`BPETokenizer*`)
* Procs: camelCase, `*` public (`compilePcre2*`)
* Consts: PascalCase (`MaxInt`, `MAX_HEADER_SIZE`)
* Vars: camelCase (`errorCode`)

### Type system

* `{.final.}` for sealed types
* Value > ref for performance
* `distinct` for type safety
* `enum` for type-safe constants

### Error handling

* Use exceptions for unrecoverable conditions (logic bug, key dependency missing, precondition/invariant failures, ...)
* Document error model in headers
* Use `Result[T, Err]` pattern for fallible ops (bad user input, network connectivity, ...)
* Use `newException(Type, message)` for raising

### Patterns

**Case**: every branch assigns `result`:

```nim
proc foo(x: int): int =
  case x
  of 1: result = 10
  of 2: result = 20
  else: result = 0
```

**Resources**:

```nim
var mf = memfiles.open(path, mode = fmRead)
defer: mf.close()

proc `=destroy`(code: Pcre2Code) =
  if code.code != nil:
    code_free(code.code)
```

### Tensor equality

| Type | Method | Description |
|------|--------|-------------|
| Referential | `a == b` (Nim `ref`) | Same Nim ref |
| LibTorch same | `is_same(a, b)` | Same internal ptr |
| Value | `equal(a, b)` → `bool` | Same values + shape |
| Tolerance | `allClose(a, b, rtol, abstol)` → `bool` | Float comparison |
| Element-wise | `eq(a, b)` → `Tensor` | Bool Tensor |

No `==` overload. Referential is default `ref` behavior.

### Adding wrappers

Inside an existing `wrapLibtorch:` block.
Two modes:

**Simple** (auto-forward, ~95%):

```nim
wrapLibtorch:
  func myNewOp*(a: Tensor, b: Tensor): Tensor
```

Generated forwarding body: `{.inline.} convertLibTorchExceptions: wrapTorchTensor: F.myNewOp(a.raw, b.raw)`

**Explicit** (custom logic):

```nim
wrapLibtorch:
  func myComplexOp*(a: Tensor): Tensor {.inline.} =
    convertLibTorchExceptions:
      wrapTorchTensor:
        F.myComplexOp(a.raw, someComputedArg)
```

`tensors_nn.nim` uses the same `wrapLibtorch:` block (`:32`).
It imports `./tensors {.all.}` for infra.
`privateAccess(Tensor)` gives direct `.raw` access.

### Common pitfalls

Part 1:

* Missing `import std/sequtils` when `mapIt` is used
* Wrong workspace path (use `workspace/module`)
* Module-level FFI vars → C++ brace init error
* Missing `result =` in case branches

Part 2:

* Shadowing `result` special variable
* `nim check` instead of `nim cpp` → false C++ exception warnings
* System `python` invoked where the task needs `uv run`
* Never `std/unittest` in libtorch tests, use `runCppTest` (`libtorch_testutils`)

Part 3:

* Import `TorchTensor` from app code → always `Tensor`
* Missing `convertLibTorchExceptions:` in explicit `wrapLibtorch:` bodies

### License header

```nim
# Tattletale
# Copyright (c) 2026 Mamy Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.
```

## CUDA: duplicate `{.smem, align(...), align(...).}` local declarations refuse at compile time.
##
## Test that duplicate alignment pragmas on a `{.smem.}` local are rejected by the Crucible frontend.
##
## Run (must FAIL to compile):
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/device/manual_cuda_smem_align_invalid.nim

import workspace/crucible

const code = cuda:
  proc k(output: ptr UncheckedArray[uint32]) {.global.} =
    var x {.smem, align(16), align(32).}: array[4, uint32]
    output[0] = x[0]

proc runTest() =
  echo code
  echo "UNREACHABLE — duplicate align pragmas must be rejected at compile time"

when isMainModule:
  runTest()

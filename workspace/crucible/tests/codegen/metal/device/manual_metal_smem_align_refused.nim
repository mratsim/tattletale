## Metal: `align(N)` on a shared local is refused at compile time.
##
## Test that alignment on threadgroup memory is limited to the CUDA backend.
##
## Run (must FAIL to compile):
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/metal/device/manual_metal_smem_align_refused.nim

import workspace/crucible

const code = metal:
  proc alignedSmemKernel(output: ptr UncheckedArray[uint64]) {.global.} =
    var first {.smem, align(16).}: array[4, uint32]
    if thread_position_in_threadgroup.x == 0:
      output[0] = cast[uint64](addr first[0]) mod 16'u64

proc runTest() =
  echo code
  echo "UNREACHABLE — align on threadgroup memory must be rejected on Metal"

when isMainModule:
  runTest()

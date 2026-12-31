## CUDA: reversed-branch mixed-space implicit `result` assignments refuse at compile time
##
## Test that swapping the branches of a conflicting implicit `result` assignment
## dies in address-space instantiation, naming the conflict:
##
##   Error: clone '...' returns conflicting address-space types: ...
##
## Run:
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/manual_cuda_addr_space_implicit_result_conflict_swapped_refused.nim

import workspace/crucible

proc chooseRes(a, b: ptr UncheckedArray[uint32], c: bool): ptr UncheckedArray[uint32] {.device.} =
  if c:
    result = b
  else:
    result = a

const implicitResultConflictSwappedRefused = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32], c: bool) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = 9'u32
    outp[0] = chooseRes(cast[ptr UncheckedArray[uint32]](addr scratch[0]), inp, c)[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(implicitResultConflictSwappedRefused)
  echo "UNREACHABLE — the conflicting implicit result spaces must be refused at compile time"

when isMainModule:
  runTest()

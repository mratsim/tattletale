## CUDA: a callee whose return paths name different address spaces refuses at compile time.
##
## Test that a pointer-returning device function returning global and thread local
## pointers on different paths dies in address-space instantiation, naming the conflict:
##
##   Error: clone '...' returns conflicting address-space types: ...
##
## Run:
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/manual_cuda_addr_space_conflicting_return_refused.nim

import workspace/crucible

proc choose(p: ptr UncheckedArray[uint32], cond: bool): ptr UncheckedArray[uint32] {.device.} =
  var priv: array[2, uint32]
  priv[0] = 1'u32
  if cond:
    return p
  return cast[ptr UncheckedArray[uint32]](addr priv[0])

const conflictingReturnRefused = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32], c: bool) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = 9'u32
    outp[0] = choose(cast[ptr UncheckedArray[uint32]](addr scratch[0]), c)[0]

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(conflictingReturnRefused)
  echo "UNREACHABLE — the conflicting return spaces must be refused at compile time"

when isMainModule:
  runTest()

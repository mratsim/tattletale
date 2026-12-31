## CUDA: differing-space reassignment inside a nested block refuses at compile time.
##
## Test that assigning a thread-space pointer to an outer local inside an if body
## dies in address-space instantiation before any shader is emitted, naming the local:
##
##   Error: address-space reassignment of 'view' inside a nested block is unsupported
##
## Run:
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/manual_cuda_addr_space_branch_reassign_refused.nim

import workspace/crucible

proc branchReassign(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32]) {.device.} =
  var priv: array[2, uint32]
  priv[0] = 5'u32
  var view: ptr UncheckedArray[uint32] = p
  if p[0] > 10'u32:
    view = cast[ptr UncheckedArray[uint32]](addr priv[0])
  outp[0] = view[0]

const branchRefused = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = 9'u32
    branchReassign(inp, outp)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(branchRefused)
  echo "UNREACHABLE — the nested-block reassignment must be refused at compile time"

when isMainModule:
  runTest()

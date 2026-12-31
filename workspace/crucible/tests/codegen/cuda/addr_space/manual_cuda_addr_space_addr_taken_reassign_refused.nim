## CUDA: differing-space reassignment of an address-taken local refuses at compile time.
##
## Test that assigning a thread-space pointer to a local whose address was taken
## dies in address-space instantiation before any shader is emitted, naming the local:
##
##   Error: address-space reassignment of address-taken local 'tmp' is unsupported
##
## Run:
##   nim c --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/manual_cuda_addr_space_addr_taken_reassign_refused.nim

import workspace/crucible

proc takeAddr(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32]) {.device.} =
  var tmp: ptr UncheckedArray[uint32]
  var priv: array[2, uint32]
  priv[0] = 5'u32
  let pp = addr tmp
  tmp = cast[ptr UncheckedArray[uint32]](addr priv[0])
  outp[0] = pp[][0] + tmp[0] + p[0]

const addrTakenRefused = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = 9'u32
    takeAddr(cast[ptr UncheckedArray[uint32]](addr scratch[0]), outp)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(addrTakenRefused)
  echo "UNREACHABLE — the address-taken reassignment must be refused at compile time"

when isMainModule:
  runTest()

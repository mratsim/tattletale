## CUDA: addr-of vs pointer-cast typing across global and shared storage
##
## Test that a device function taking a pointer local keeps addr-of and pointer-cast semantics on global and shared backing.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/functions/t_cuda_addr_space_addr_of_pointer.nim

import std/macros
import workspace/crucible
import workspace/crucible/src/crucible_internal_compiler

proc addrOfPointerTypes(p: ptr UncheckedArray[uint32], outp: ptr UncheckedArray[uint32]) {.global.} =
  var tmp = p
  let pp = addr tmp
  let raw = cast[ptr uint32](tmp)
  outp[0] = raw[] + pp[][0]

macro checkAddrOfPointerTypes(fn: typed): untyped =
  let impl = if fn.kind == nnkProcDef: fn else: fn.getImpl()
  var fe: CirFrontend
  discard lowerNimAst(fe, impl)
  let m = fe.finish()
  var reg = PassRegistry()
  reg.registerGpuPasses(cgCuda)
  reg.runPasses(m)
  var checked = 0
  for procDef in m.procs:
    var paramSpace = caDevice
    if procDef.params.len > 0 and procDef.params[0].typ != nil and
        procDef.params[0].typ.kind == ctAptr:
      paramSpace = procDef.params[0].typ.addressSpace
    for s in procDef.body:
      if s.kind != sVar:
        continue
      case s.name
      of "pp":
        doAssert s.declType != nil and s.declType.kind == ctPtr
        doAssert s.declType.addressSpace == caThread
        doAssert s.declType.pElem != nil and s.declType.pElem.kind == ctAptr
        doAssert s.declType.pElem.addressSpace == paramSpace
        checked.inc
      of "raw":
        doAssert s.declType != nil and s.declType.kind == ctPtr
        doAssert s.declType.addressSpace == paramSpace
        doAssert s.declType.pElem != nil and s.declType.pElem.kind == ctUint
      else: discard
  doAssert checked >= 1, "no proc carried the addr-of pointer local"
  result = newStmtList()

checkAddrOfPointerTypes(addrOfPointerTypes)

proc readTmpValue(p: ptr UncheckedArray[uint32]): uint32 {.device.} =
  var tmp = p
  let pp = addr tmp
  let raw = cast[ptr uint32](tmp)
  result = raw[] + pp[][0]

const tmpKernel = cuda:
  proc kern(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      outp[0] = readTmpValue(inp)
      outp[1] = readTmpValue(cast[ptr UncheckedArray[uint32]](addr scratch[0]))

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(tmpKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let outpDev = engine.allocDevice(uint32, outp.len)
  let inpDev = engine.allocDevice(uint32, inp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 2'u32, "global tmp read: " & $outp[0]
  doAssert outp[1] == 22'u32, "shared tmp read: " & $outp[1]
  echo "[OK] CUDA: addr-of and pointer-cast keep global and shared formals"

when isMainModule:
  runTest()

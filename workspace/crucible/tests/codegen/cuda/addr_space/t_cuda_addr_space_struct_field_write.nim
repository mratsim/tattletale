## CUDA: address-space reconciliation on aggregate field writes.
##
## Test that field writes retype a local view's pointer field and select the matching sumView clone.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_struct_field_write.nim

import std/[macros, strutils]
import workspace/crucible
import workspace/crucible/src/crucible_internal_compiler

type
  View = object
    data: ptr UncheckedArray[uint32]
    n: int32

proc sumView(v: View): uint32 {.device.} =
  result = v.data[0] + uint32(v.n)

proc fieldSpace(t: CirType, name: string): tuple[found: bool, space: AddressSpace] =
  if t != nil and t.kind == ctStruct:
    for f in t.fields:
      if f.name == name and f.typ != nil and f.typ.kind in {ctPtr, ctAptr}:
        return (true, f.typ.addressSpace)
  (false, caDevice)

proc isSharedView(t: CirType): bool =
  let fs = fieldSpace(t, "data")
  fs.found and fs.space == caThreadgroup

proc sharedSumViewCall(e: CirExpr): bool =
  if e.isNil():
    return false
  if e.kind == eCall and e.callee.kind == eSym and
      e.callee.typ != nil and e.callee.typ.kind == ctProc and e.callee.typ.params.len > 0 and
      isSharedView(e.callee.typ.params[0]) and e.args.len > 0 and isSharedView(e.args[0].getExprType()):
    return true
  for ch in e.getExprChildren():
    if sharedSumViewCall(ch):
      return true
  false

proc walkBody(stmts: seq[CirStmt], predicate: proc(e: CirExpr): bool): bool =
  for s in stmts:
    case s.kind
    of sVar:
      if predicate(s.init):
        return true
    of sAsgn:
      if predicate(s.lhs) or predicate(s.rhs):
        return true
    of sIte:
      if predicate(s.cond) or walkBody(s.thenBody, predicate) or walkBody(s.elseBody, predicate):
        return true
    of sWhile:
      if predicate(s.whileCond) or walkBody(s.whileBody, predicate):
        return true
    of sRet:
      if predicate(s.retVal):
        return true
    of sDiscard:
      if predicate(s.discardVal):
        return true
    of sCall:
      if predicate(s.callCallee):
        return true
      for a in s.callArgs:
        if predicate(a):
          return true
    of sAsm:
      for op in s.asmOperands:
        if predicate(op):
          return true
    of sEmit:
      for op in s.emitOperands:
        if predicate(op):
          return true
  false

macro checkFieldWriteClone(fn: typed): untyped =
  let impl = if fn.kind == nnkProcDef: fn else: fn.getImpl()
  var fe: CirFrontend
  discard lowerNimAst(fe, impl)
  let m = fe.finish()
  var reg = PassRegistry()
  reg.registerGpuPasses(cgCuda)
  reg.runPasses(m)
  var sawClone = false
  var sawCall = false
  for p in m.procs:
    if not p.isGlobalFn and p.params.len > 0 and isSharedView(p.params[0].typ):
      sawClone = true
    if p.isGlobalFn and walkBody(p.body, sharedSumViewCall):
      sawCall = true
  doAssert sawClone, "no sumView clone takes a threadgroup-backed View"
  doAssert sawCall, "the kernel does not call the shared-view sumView clone"

proc viewFieldWriteKernel(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
  var scratch {.smem.}: array[4, uint32]
  scratch[0] = inp[0] + 10'u32
  var v: View
  v.data = cast[ptr UncheckedArray[uint32]](addr scratch[0])
  v.n = 4'i32
  outp[0] = sumView(v)

proc viewFieldReassignKernel(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
  var scratch {.smem.}: array[4, uint32]
  scratch[0] = inp[0] + 10'u32
  var v = View(data: inp, n: 4'i32)
  v.data = cast[ptr UncheckedArray[uint32]](addr scratch[0])
  outp[0] = sumView(v)

checkFieldWriteClone(viewFieldWriteKernel)
checkFieldWriteClone(viewFieldReassignKernel)

const fieldWriteKernel = cuda:
  proc kernWrite(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = inp[0] + 10'u32
    var v: View
    v.data = cast[ptr UncheckedArray[uint32]](addr scratch[0])
    v.n = 4'i32
    outp[0] = sumView(v)
  proc kernReassign(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    scratch[0] = inp[0] + 10'u32
    var v = View(data: inp, n: 4'i32)
    v.data = cast[ptr UncheckedArray[uint32]](addr scratch[0])
    outp[0] = sumView(v)

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(fieldWriteKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 5)
  var outp: array[1, uint32]
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, outp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (1, 1))>>("kernWrite", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 19'u32, "uninitialized view field write: got " & $outp[0] & " want 15 + 4 = 19"
  let zero = [0'u32]
  engine.copyToDeviceFromHost(outpDev, zero)
  engine.launchKernel<<(grid: (1, 1), blk: (1, 1))>>("kernReassign", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 19'u32, "reassigned view field write: got " & $outp[0] & " want 15 + 4 = 19"
  echo "[OK] CUDA: field writes retype aggregate locals and select the shared sumView clone"

when isMainModule:
  runTest()

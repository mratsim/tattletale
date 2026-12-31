## CUDA: address-space specialization of structs with two same-shaped pointer fields.
##
## Test that a struct with two same-shaped pointer fields keeps each field's own address space through callee clones and returns.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/codegen/cuda/addr_space/t_cuda_addr_space_struct_pair.nim

import std/[macros, strutils]
import workspace/crucible
import workspace/crucible/src/crucible_internal_compiler

type
  Pair = object
    a: ptr UncheckedArray[uint32]
    b: ptr UncheckedArray[uint32]

proc copyPair(p: Pair): Pair {.device.} =
  result = p

proc sumPair(p: Pair): uint32 {.device.} =
  result = p.a[0] + p.b[0]

proc readPair(p: ptr UncheckedArray[uint32]): uint32 {.device.} =
  var v: Pair
  v.a = p
  v.b = p
  result = v.a[0] + v.b[0]

proc fieldSpace(t: CirType, name: string): tuple[found: bool, space: AddressSpace] =
  if t != nil and t.kind == ctStruct:
    for f in t.fields:
      if f.name == name and f.typ != nil and f.typ.kind in {ctPtr, ctAptr}:
        return (true, f.typ.addressSpace)
  (false, caDevice)

proc isMixedPair(t: CirType): bool =
  let a = fieldSpace(t, "a")
  let b = fieldSpace(t, "b")
  a.found and b.found and a.space == caDevice and b.space == caThreadgroup

proc pairCall(e: CirExpr): bool =
  if e.isNil():
    return false
  if e.kind == eCall and e.callee.kind == eSym and
      e.callee.typ != nil and e.callee.typ.kind == ctProc and e.callee.typ.params.len > 0 and
      isMixedPair(e.callee.typ.params[0]) and isMixedPair(e.callee.typ.ret):
    return true
  for ch in e.getExprChildren():
    if pairCall(ch):
      return true
  false

proc sumPairCall(e: CirExpr): bool =
  if e.isNil():
    return false
  if e.kind == eCall and e.callee.kind == eSym and
      e.callee.typ != nil and e.callee.typ.kind == ctProc and e.callee.typ.params.len > 0 and
      e.callee.typ.ret != nil and e.callee.typ.ret.kind != ctStruct and
      isMixedPair(e.callee.typ.params[0]) and e.args.len > 0 and isMixedPair(e.args[0].getExprType()):
    return true
  for ch in e.getExprChildren():
    if sumPairCall(ch):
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

macro checkPairCloneTypes(fn: typed): untyped =
  let impl = if fn.kind == nnkProcDef: fn else: fn.getImpl()
  var fe: CirFrontend
  discard lowerNimAst(fe, impl)
  let m = fe.finish()
  var reg = PassRegistry()
  reg.registerGpuPasses(cgCuda)
  reg.runPasses(m)
  var sawPairClone = false
  var sawSumClone = false
  for p in m.procs:
    if p.isGlobalFn:
      if walkBody(p.body, pairCall):
        sawPairClone = true
      if walkBody(p.body, sumPairCall):
        sawSumClone = true
  doAssert sawPairClone, "copyPair clone does not carry the mixed-space Pair fields"
  doAssert sawSumClone, "sumPair clone does not carry the mixed-space Pair fields"

proc copyPairKernel(outp, inp: ptr UncheckedArray[uint32]) {.global.} =
  var scratch {.smem.}: array[4, uint32]
  let t = thread_position_in_threadgroup.x
  if t < 4:
    scratch[t] = inp[t] + 10'u32
  threadgroup_barrier()
  if t == 0:
    let p = Pair(a: inp, b: cast[ptr UncheckedArray[uint32]](addr scratch[0]))
    let q = copyPair(p)
    outp[0] = sumPair(q)
    outp[1] = readPair(cast[ptr UncheckedArray[uint32]](addr scratch[0]))

checkPairCloneTypes(copyPairKernel)

const pairKernel = cuda:
  proc kern(outp: ptr UncheckedArray[uint32], inp: ptr UncheckedArray[uint32]) {.global.} =
    var scratch {.smem.}: array[4, uint32]
    let t = thread_position_in_threadgroup.x
    if t < 4:
      scratch[t] = inp[t] + 10'u32
    threadgroup_barrier()
    if t == 0:
      let p = Pair(a: inp, b: cast[ptr UncheckedArray[uint32]](addr scratch[0]))
      let q = copyPair(p)
      outp[0] = sumPair(q)
      outp[1] = readPair(cast[ptr UncheckedArray[uint32]](addr scratch[0]))

proc runTest() =
  var engine = newEngine(runCuda)
  engine.ingest(pairKernel)
  var inp: array[4, uint32]
  for i in 0 ..< 4:
    inp[i] = uint32(i + 1)
  var outp: array[2, uint32]
  let inpDev = engine.allocDevice(uint32, inp.len)
  let outpDev = engine.allocDevice(uint32, outp.len)
  engine.copyToDeviceFromHost(inpDev, inp)
  engine.launchKernel<<(grid: (1, 1), blk: (4, 1))>>("kern", outpDev, (inpDev,))
  engine.copyToHostFromDevice(outp, outpDev)
  doAssert outp[0] == 12'u32, "mixed Pair copy and sum: got " & $outp[0] & " want 1 + 11 = 12"
  doAssert outp[1] == 22'u32, "mixed Pair field writes: got " & $outp[1] & " want 11 + 11 = 22"
  echo "[OK] CUDA: a struct with two same-shaped pointer fields keeps each field's address space"

when isMainModule:
  runTest()

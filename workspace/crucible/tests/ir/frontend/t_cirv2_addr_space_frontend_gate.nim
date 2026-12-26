## CIRv2 address-space frontend-to-printer consistency
##
## Test that a Ceramic-like kernel lowers through the frontend and CUDA passes with consistent stored types and call arguments.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/ir/frontend/t_cirv2_addr_space_frontend_gate.nim

import std/[macros, strutils]
import workspace/crucible/src/codegen/ir/cirv2_lang
import workspace/crucible/src/codegen/passes/pass_helpers
import workspace/crucible/src/codegen/frontend/nim_to_crucible
import workspace/crucible/src/codegen/passes/pass_datatypes
import workspace/crucible/src/codegen/gpu_compiler
import workspace/crucible/src/crucible_codegen
import workspace/crucible/src/codegen/backends/backends_api

template global() {.pragma.}
template inline() {.pragma.}
template smem() {.pragma.}

type
  Layout*[Sh, St] = object
    shape: Sh
    stride: St

  TensorView*[T; L] = object
    data: ptr UncheckedArray[T]
    offset: int
    layout: L

template make_layout(sh: typed, st: typed): Layout =
  Layout[typeof(sh), typeof(st)](shape: sh, stride: st)

template getLayout(tv: TensorView): untyped =
  tv.layout
template make_view[T, L](pD: ptr UncheckedArray[T] or ptr T, l: L, elementOffset: int = 0): TensorView[T, L] =
  TensorView[T, L](data: cast[ptr UncheckedArray[T]](pD),
    offset: elementOffset, layout: l)

func getOffset(tv: TensorView): int {.inline.} =
  tv.offset
func logical_divide_view(t: TensorView, tiler: Layout): auto {.inline.} =
  make_view(addr t.data[0], t.getLayout(), t.getOffset())
template sliceView(t: TensorView, i: int): untyped =
  make_view(addr t.data[0], t.getLayout(), t.getOffset() + i)
template `[]`(tv: TensorView, i: int): untyped =
  tv.data[tv.offset + i]

func paddedLoad(src: TensorView, crd: int, padWith: uint32): uint32 {.inline.} =
  if crd < 4:
    src[crd]
  else:
    padWith

proc kernel(A: ptr UncheckedArray[uint32], dst: ptr UncheckedArray[float32]) {.global.} =
  var stage {.smem.}: array[48, uint32]
  let aStage = make_view(addr stage[0], make_layout((2, 4), (4, 1)))
  let aSlice = sliceView(aStage, 0)
  let divided = logical_divide_view(aSlice, make_layout((2, 2), (2, 1)))
  dst[0] = float32(divided.offset) + float32(paddedLoad(aSlice, 1, 0'u32))

proc kernelAssign(A: ptr UncheckedArray[uint32], dst: ptr UncheckedArray[float32]) {.global.} =
  var stage {.smem.}: array[48, uint32]
  let aStage = make_view(addr stage[0], make_layout((2, 4), (4, 1)))
  let aSlice = sliceView(aStage, 0)
  var later: TensorView[uint32, Layout[typeof((2, 4)), typeof((4, 1))]]
  later = logical_divide_view(aSlice, make_layout((2, 2), (2, 1)))
  dst[0] = float32(later.offset) + float32(paddedLoad(later, 1, 0'u32))

proc checkCall(callee: CirExpr, args: seq[CirExpr]) =
  if callee.kind != eSym or callee.builtin:
    return
  doAssert callee.typ != nil, "call to " & callee.name & " has no callee type"
  doAssert callee.typ.kind == ctProc, "call to " & callee.name & " callee type is not a proc"
  doAssert args.len == callee.typ.params.len, "call to " & callee.name & " passes " & $args.len & " of " & $callee.typ.params.len & " args"
  for i in 0 ..< args.len:
    doAssert sameType(args[i].getExprType(), callee.typ.params[i]),
      "call to " & callee.name & " arg " & $i & " type diverges from its formal"

proc checkProcConsistency(fn: CirProc) =
  let onExpr = proc(e: CirExpr) =
    if e.kind == eCall:
      checkCall(e.callee, e.args)
  let onStmt = proc(s: CirStmt) =
    case s.kind
    of sVar:
      if s.init != nil:
        let it = s.init.getExprType()
        doAssert it != nil, "var " & s.name & " in " & fn.name & " has an untyped initializer"
        doAssert sameType(s.declType, it), s.name & " in " & fn.name & " declType diverges from initializer"
    of sAsgn:
      doAssert sameType(s.lhs.getExprType(), s.rhs.getExprType()),
        "assignment in " & fn.name & " lhs type diverges from its rhs"
    of sCall:
      checkCall(s.callCallee, s.callArgs)
    else: discard
  fn.body.walkStmts(onStmt, onExpr)

macro checkCudaSource(p: typed): untyped =
  let impl = if p.kind == nnkProcDef: p else: p.getImpl()
  var fe: CirFrontend
  discard lowerNimAst(fe, impl)
  let m = fe.finish()
  var reg = PassRegistry()
  reg.registerGpuPasses(cgCuda)
  reg.runPasses(m)
  for fn in m.procs:
    checkProcConsistency(fn)
  result = newLit(codegenSource(m, cgCuda))

proc runTest() =
  let source = checkCudaSource(kernel)
  let assignSource = checkCudaSource(kernelAssign)
  doAssert source.len > 0 and assignSource.len > 0, "the CUDA printer returns empty source"
  doAssert assignSource.count("logical_divide_view_") >= 2, "printed CUDA source emits the specialized callee"

when isMainModule:
  runTest()

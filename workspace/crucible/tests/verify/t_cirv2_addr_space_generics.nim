## CIRv2 address-space generic instantiation over the concrete call graph
##
## Test that module callees clone per concrete argument address-space leaf and refuse ambiguous or colliding specializations.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/crucible/tests/verify/t_cirv2_addr_space_generics.nim

import std/strutils
import workspace/crucible/src/codegen/ir/cirv2_lang
import workspace/crucible/src/codegen/ir/cirv2_build
import workspace/crucible/src/codegen/passes/pass_datatypes
import workspace/crucible/src/codegen/passes/passes_low_address_spaces

proc runPass(m: CirModule) =
  var reg = PassRegistry()
  registerInstantiateAddressSpaceGenerics(reg)
  reg.runPasses(m)

proc refusal(m: CirModule): string =
  try:
    runPass(m)
  except AssertionDefect as e:
    return e.msg
  ""

proc procType(fn: CirProc): CirType =
  var params: seq[CirType]
  for p in fn.params:
    params.add p.typ
  result = CirType(kind: ctProc, params: params, ret: fn.ret)

proc callee(fn: CirProc): CirExpr =
  sym(fn.name, procType(fn))

proc invokeE(fn: CirProc, args: seq[CirExpr]): CirExpr =
  CirExpr(kind: eCall, callee: callee(fn), args: args)

proc invokeS(fn: CirProc, args: seq[CirExpr]): CirStmt =
  CirStmt(kind: sCall, callCallee: callee(fn), callArgs: args)

proc viewType(name: string, ptrSpace: AddressSpace): CirType =
  tStruct(name, fld("data", tPtr(ptrSpace, tInt(32))), fld("n", tInt(32)))

proc retViewType(name: string, ptrSpace: AddressSpace): CirType =
  tStruct(name, fld("data", tPtr(ptrSpace, tInt(32))), fld("tag", tInt(32)))

func ptrCloneName(base: string, argSpace: AddressSpace): string =
  base & "_" & base58Short(typeIdentityHash(base & "\x1f" & "ctPtr:" & $argSpace & "<ctInt:32>"))

func structVariantName(fields: seq[CirField]): string =
  var key = "struct{"
  for f in fields:
    key.add f.name & ":"
    case f.typ.kind
    of ctPtr: key.add "ctPtr:" & $f.typ.addressSpace & "<ctInt:" & $f.typ.pElem.bits & ">"
    of ctInt: key.add "ctInt:" & $f.typ.bits
    else: raiseAssert("structVariantName: unsupported field kind")
    key.add ","
  key.add "}"
  "AS_" & base58Short(typeIdentityHash(key))

proc wrapModule(name: string, types: seq[CirType], viewD, viewTg, retD: CirType): CirModule =
  let wrap = procD("wrap", @[param("v", viewD)], retD, @[
    varD("w", retD, oconstrE(retD,
      kv("data", dotE(sym("v", viewD), "data")),
      kv("tag", intLit(0, tInt(32))))),
    retS(sym("w", retD))])
  let k = procD("k", @[param("v", viewTg)], tVoid(), @[invokeS(wrap, @[sym("v", viewTg)])])
  moduleD(name, types, @[wrap, k])

proc runTest() =
  let t32 = tInt(32)
  let pD = tPtr(caDevice, t32)
  let pTg = tPtr(caThreadgroup, t32)
  let pTh = tPtr(caThread, t32)

  block structPointer:
    let viewD = viewType("View", caDevice)
    let retD = retViewType("RetView", caDevice)
    let viewTg1 = viewType("ViewTg1", caThreadgroup)
    let viewTg2 = viewType("ViewTg2", caThreadgroup)
    let pD32 = tPtr(caDevice, t32)
    let pRet = tPtr(caDevice, pD32)
    let wrap = procD("wrap", @[param("v", viewD)], retD, @[
      varD("q", pD32, dotE(sym("v", viewD), "data")),
      varD("c", pD32, castE(pD32, sym("q", pD32))),
      varD("a", pRet, addrE(pRet, sym("q", pD32))),
      varD("w", retD, oconstrE(retD,
        kv("data", sym("q", pD32)),
        kv("tag", intLit(1, t32)))),
      retS(sym("w", retD))])
    let k = procD("k", @[param("v1", viewTg1), param("v2", viewTg2)], tVoid(), @[
      invokeS(wrap, @[sym("v1", viewTg1)]),
      invokeS(wrap, @[sym("v2", viewTg2)])])
    let m = moduleD("struct", @[viewD, retD, viewTg1, viewTg2], @[wrap, k])
    runPass(m)
    doAssert m.procs.len == 4, "two nominal variants clone separately"
    let clone1 = m.procs[1]
    let clone2 = m.procs[2]
    doAssert clone1.name.startsWith("wrap_") and clone2.name.startsWith("wrap_")
    doAssert clone1.name != clone2.name
    doAssert clone1.params[0].typ.name == "ViewTg1"
    doAssert clone2.params[0].typ.name == "ViewTg2"
    let asName = clone1.ret.name
    doAssert asName.startsWith("AS_"), "respaced struct variant gets AS_ name"
    doAssert clone2.ret.name == asName, "interning reuses one variant for both clones"
    var minted = 0
    for t in m.types:
      if t.kind == ctStruct and t.name.startsWith("AS_"):
        minted.inc
    doAssert minted == 1, "m.types gains exactly one variant"
    doAssert clone1.ret.fields[0].typ.addressSpace == caThreadgroup
    doAssert clone1.ret.fields[0].typ.pElem.kind == ctInt and clone1.ret.fields[0].typ.pElem.bits == 32
    let b = clone1.body
    doAssert b[0].declType.addressSpace == caThreadgroup
    doAssert b[0].init.kind == eDot and b[0].init.dotBase.typ.name == "ViewTg1"
    doAssert b[1].init.kind == eCast
    doAssert b[1].init.castType.addressSpace == caThreadgroup
    doAssert b[1].init.castType.pElem.kind == ctInt and b[1].init.castType.pElem.bits == 32
    doAssert b[2].init.kind == eAddr
    doAssert b[2].init.addrType.addressSpace == caThreadgroup
    doAssert b[2].init.addrType.pElem.kind == ctPtr
    doAssert b[2].init.addrType.pElem.addressSpace == caDevice
    doAssert b[3].declType.name == asName
    doAssert b[3].init.kind == eOconstr and b[3].init.ocType.name == asName
    doAssert b[3].init.kvFields[0].value.typ.addressSpace == caThreadgroup
    doAssert b[4].retVal.typ.name == asName
    doAssert m.procs[0].params[0].typ.name == "View"
    doAssert m.procs[0].ret.name == "RetView"
    doAssert m.procs[0].body[3].init.ocType.name == "RetView"

  block topLevelPointer:
    let read = procD("read", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let k = procD("k",
      @[param("out", pD), param("s1", pTg), param("s2", pTg), param("s3", pTh)],
      tVoid(), @[
        invokeS(read, @[sym("out", pD)]),
        invokeS(read, @[sym("s1", pTg)]),
        invokeS(read, @[sym("s2", pTg)]),
        invokeS(read, @[sym("s3", pTh)])])
    let m = moduleD("top", @[], @[read, k])
    runPass(m)
    doAssert m.procs.len == 4, "expected original plus two distinct-space clones"
    doAssert m.procs[0].name == "read"
    let cTg = m.procs[1]
    let cTh = m.procs[2]
    doAssert cTg.name.startsWith("read_") and cTg.name != cTh.name
    doAssert cTg.params[0].typ.addressSpace == caThreadgroup
    doAssert cTg.ret.addressSpace == caThreadgroup
    doAssert cTh.params[0].typ.addressSpace == caThread
    doAssert cTh.ret.addressSpace == caThread
    doAssert m.procs[0].params[0].typ.addressSpace == caDevice
    doAssert m.procs[0].ret.addressSpace == caDevice
    doAssert m.procs[0].body[0].retVal.typ.addressSpace == caDevice
    let calls = m.procs[3].body
    doAssert calls[0].callCallee.name == "read"
    doAssert calls[0].callCallee.typ.ret.addressSpace == caDevice
    doAssert calls[1].callCallee.name == cTg.name
    doAssert calls[1].callCallee.typ.ret.addressSpace == caThreadgroup
    doAssert calls[2].callCallee.name == cTg.name
    doAssert calls[3].callCallee.name == cTh.name
    doAssert calls[3].callCallee.typ.ret.addressSpace == caThread

  block positionalMixed:
    let pick = procD("pick", @[param("x", pD)], pD, @[retS(sym("x", pD))])
    let pair = tStruct("Pair", fld("a", pD), fld("b", pD))
    let copyPair = procD("copyPair", @[param("dst", pD), param("src", pD)], tVoid(), @[
      varD("p", pair, oconstrE(pair, kv("a", sym("dst", pD)), kv("b", sym("src", pD)))),
      varD("fromSrc", pD, invokeE(pick, @[sym("src", pD)])),
      varD("fromDst", pD, invokeE(pick, @[sym("dst", pD)])),
      asgnS(derefE(sym("dst", pD)), derefE(sym("src", pD)))])
    let k = procD("k", @[param("d", pTg), param("s", pD)], tVoid(), @[
      invokeS(copyPair, @[sym("d", pTg), sym("s", pD)])])
    let m = moduleD("mixed", @[pair], @[pick, copyPair, k])
    runPass(m)
    doAssert m.procs.len == 5, "copyPair clone and its transitive pick clone"
    doAssert m.procs[0].name == "pick" and m.procs[1].name.startsWith("pick_")
    doAssert m.procs[2].name == "copyPair"
    doAssert m.procs[4].name == "k"
    let cp = m.procs[3]
    doAssert cp.name.startsWith("copyPair_")
    doAssert cp.params[0].typ.addressSpace == caThreadgroup
    doAssert cp.params[1].typ.addressSpace == caDevice
    let body = cp.body
    doAssert body[0].declType.fields[0].typ.addressSpace == caThreadgroup
    doAssert body[0].declType.fields[1].typ.addressSpace == caDevice
    doAssert body[0].init.ocType.fields[0].typ.addressSpace == caThreadgroup
    doAssert body[0].init.ocType.fields[1].typ.addressSpace == caDevice
    doAssert body[1].declType.addressSpace == caDevice
    doAssert body[1].init.kind == eCall and body[1].init.callee.name == "pick"
    doAssert body[1].init.callee.typ.ret.addressSpace == caDevice
    doAssert body[2].declType.addressSpace == caThreadgroup
    doAssert body[3].lhs.derefOperand.typ.addressSpace == caThreadgroup
    doAssert body[3].rhs.derefOperand.typ.addressSpace == caDevice
    let pk = m.procs[1]
    doAssert pk.params[0].typ.addressSpace == caThreadgroup
    doAssert pk.ret.addressSpace == caThreadgroup
    doAssert body[2].init.kind == eCall and body[2].init.callee.name == pk.name,
      "cloned body retargets its call to the specialized callee"
    doAssert body[2].init.callee.typ.ret.addressSpace == caThreadgroup

  block duplicateFormalsSameSpace:
    let samePair = procD("samePair", @[param("a", pD), param("b", pD)], tVoid(), @[
      asgnS(derefE(sym("a", pD)), derefE(sym("b", pD)))])
    let k = procD("k", @[param("x", pTg), param("y", pTg)], tVoid(), @[
      invokeS(samePair, @[sym("x", pTg), sym("y", pTg)])])
    let m = moduleD("dup", @[], @[samePair, k])
    runPass(m)
    doAssert m.procs.len == 3
    let c = m.procs[1]
    doAssert c.name.startsWith("samePair_")
    doAssert c.params[0].typ.addressSpace == caThreadgroup
    doAssert c.params[1].typ.addressSpace == caThreadgroup

  block nestedOuterInnerLeaves:
    let actualView = viewType("ActualView", caConstant)
    let viewD = viewType("ViewD", caDevice)
    let actualPtr = tPtr(caThreadgroup, actualView)
    let formalOuter = tPtr(caDevice, viewD)
    let outer = procD("outer", @[param("v", formalOuter)], formalOuter, @[retS(sym("v", formalOuter))])
    let varView = tStruct("VarView", fld("data", tPtr(caThread, t32)), fld("count", t32))
    let varActual = tStruct("VarActual", fld("data", tPtr(caConstant, t32)), fld("count", t32))
    let varActualPtr = tPtr(caThreadgroup, varActual)
    let varFormal = tPtr(caThread, varView)
    let varOuter = procD("varOuter", @[CirParam(name: "v", typ: varFormal, varParam: true)],
      varFormal, @[retS(sym("v", varFormal))])
    let k = procD("k", @[param("o", actualPtr), param("w", varActualPtr)], tVoid(), @[
      invokeS(outer, @[sym("o", actualPtr)]),
      invokeS(varOuter, @[sym("w", varActualPtr)])])
    let m = moduleD("nested", @[viewD, actualView, varView, varActual], @[outer, varOuter, k])
    runPass(m)
    doAssert m.procs.len == 5, "one clone per pointer-bearing proc"
    let oc = m.procs[1]
    doAssert oc.name.startsWith("outer_")
    doAssert oc.params[0].typ.addressSpace == caThreadgroup
    doAssert oc.params[0].typ.pElem.fields[0].typ.addressSpace == caConstant
    doAssert oc.ret.addressSpace == caThreadgroup
    doAssert oc.ret.pElem.fields[0].typ.addressSpace == caConstant
    let vc = m.procs[3]
    doAssert vc.name.startsWith("varOuter_")
    doAssert vc.params[0].varParam
    doAssert vc.params[0].typ.addressSpace == caThreadgroup
    doAssert vc.params[0].typ.pElem.fields[0].typ.addressSpace == caConstant
    doAssert vc.ret.addressSpace == caThreadgroup
    doAssert vc.ret.pElem.fields[0].typ.addressSpace == caConstant

  block transitiveGraph:
    let c = procD("C", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let b = procD("B", @[param("p", pD)], pD, @[retS(invokeE(c, @[sym("p", pD)]))])
    let a = procD("A", @[param("p", pD)], pD, @[retS(invokeE(b, @[sym("p", pD)]))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(a, @[sym("s", pTg)])])
    let m = moduleD("chain", @[], @[c, b, a, k])
    runPass(m)
    doAssert m.procs.len == 7, "three direct-origin clones, no clone of a clone"
    doAssert m.procs[0].name == "C"
    doAssert m.procs[1].name.startsWith("C_")
    doAssert m.procs[2].name == "B"
    doAssert m.procs[3].name.startsWith("B_")
    doAssert m.procs[4].name == "A"
    doAssert m.procs[5].name.startsWith("A_")
    doAssert m.procs[6].name == "k"
    let cc = m.procs[1]
    let bc = m.procs[3]
    let ac = m.procs[5]
    doAssert cc.ret.addressSpace == caThreadgroup
    doAssert bc.ret.addressSpace == caThreadgroup
    doAssert ac.ret.addressSpace == caThreadgroup
    let bCall = bc.body[0].retVal
    doAssert bCall.kind == eCall and bCall.callee.name == cc.name
    doAssert bCall.callee.typ.ret.addressSpace == caThreadgroup
    let aCall = ac.body[0].retVal
    doAssert aCall.kind == eCall and aCall.callee.name == bc.name
    doAssert aCall.callee.typ.ret.addressSpace == caThreadgroup

  block selfRecursive:
    var r = procD("R", @[param("p", pD)], pD, @[])
    r.body = @[retS(invokeE(r, @[sym("p", pD)]))]
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(r, @[sym("s", pTg)])])
    let m = moduleD("rec", @[], @[r, k])
    runPass(m)
    doAssert m.procs.len == 3, "self recursion terminates on one clone"
    doAssert m.procs[0].name == "R"
    let rc = m.procs[1]
    doAssert rc.name.startsWith("R_")
    doAssert rc.params[0].typ.addressSpace == caThreadgroup
    doAssert rc.ret.addressSpace == caThreadgroup
    let recCall = rc.body[0].retVal
    doAssert recCall.kind == eCall and recCall.callee.name == rc.name
    doAssert recCall.callee.typ.ret.addressSpace == caThreadgroup
    doAssert m.procs[2].name == "k" and m.procs[2].body[0].callCallee.name == rc.name

  block nominalMismatch:
    let viewA = viewType("ViewA", caDevice)
    let viewB = viewType("ViewB", caDevice)
    let nom = procD("nom", @[param("v", viewA)], viewA, @[retS(sym("v", viewA))])
    let k = procD("k", @[param("b", viewB)], tVoid(), @[invokeS(nom, @[sym("b", viewB)])])
    let err = refusal(moduleD("nominal", @[viewA, viewB], @[nom, k]))
    doAssert "nom" in err and "ViewA" in err and "ViewB" in err,
      "same-space nominal mismatch refuses with proc and both names, got: " & err

  block nominalVariantsSeparate:
    let viewA = viewType("ViewA", caDevice)
    let aTg = viewType("ViewATg", caThreadgroup)
    let bTg = viewType("ViewBTg", caThreadgroup)
    let touch = procD("touch", @[param("v", viewA)], tVoid(), @[
      asgnS(derefE(dotE(sym("v", viewA), "data")), intLit(0, t32))])
    let k = procD("k", @[param("a", aTg), param("b", bTg)], tVoid(), @[
      invokeS(touch, @[sym("a", aTg)]),
      invokeS(touch, @[sym("b", bTg)])])
    let m = moduleD("sep", @[viewA, aTg, bTg], @[touch, k])
    runPass(m)
    doAssert m.procs.len == 4, "nominal names separate clone keys"
    doAssert m.procs[1].name.startsWith("touch_") and m.procs[2].name.startsWith("touch_")
    doAssert m.procs[1].name != m.procs[2].name
    doAssert m.procs[1].params[0].typ.name == "ViewATg"
    doAssert m.procs[2].params[0].typ.name == "ViewBTg"

  block cloneNameCollision:
    let f = procD("f", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(f, @[sym("s", pTg)])])
    let m1 = moduleD("learnClone", @[], @[f, k])
    runPass(m1)
    let cloneName = m1.procs[1].name
    doAssert cloneName.startsWith("f_")
    let f2 = procD("f", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let dummy = procD(cloneName, @[], tVoid(), @[])
    let k2 = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(f2, @[sym("s", pTg)])])
    let err = refusal(moduleD("collideClone", @[], @[f2, dummy, k2]))
    doAssert cloneName in err, "clone-name collision refuses naming the name, got: " & err

  block structNameCollision:
    let viewF = viewType("ViewF", caDevice)
    let viewTgF = viewType("ViewTgF", caThreadgroup)
    let retF = retViewType("RetF", caDevice)
    let wrap = procD("wrap", @[param("v", viewF)], tVoid(), @[
      varD("w", retF, oconstrE(retF,
        kv("data", dotE(sym("v", viewF), "data")),
        kv("tag", intLit(0, t32))))])
    let k = procD("k", @[param("v", viewTgF)], tVoid(), @[invokeS(wrap, @[sym("v", viewTgF)])])
    let m1 = moduleD("learnStruct", @[viewF, viewTgF, retF], @[wrap, k])
    runPass(m1)
    var mintedName = ""
    for t in m1.types:
      if t.kind == ctStruct and t.name.startsWith("AS_"):
        mintedName = t.name
    doAssert mintedName.len > 0, "respaced struct variant present"
    let colliding = tStruct(mintedName, fld("x", tInt(64)))
    let wrap2 = procD("wrap", @[param("v", viewF)], tVoid(), @[
      varD("w", retF, oconstrE(retF,
        kv("data", dotE(sym("v", viewF), "data")),
        kv("tag", intLit(0, t32))))])
    let k2 = procD("k", @[param("v", viewTgF)], tVoid(), @[invokeS(wrap2, @[sym("v", viewTgF)])])
    let err = refusal(moduleD("collideStruct", @[colliding, viewF, viewTgF, retF], @[wrap2, k2]))
    doAssert mintedName in err, "struct-name collision refuses naming the name, got: " & err

  block ambiguousReturnLeaf:
    let amb = procD("amb", @[param("a", pD), param("b", pD)], pD, @[retS(sym("a", pD))])
    let k = procD("k", @[param("s1", pTg), param("s2", pTh)], tVoid(), @[
      invokeS(amb, @[sym("s1", pTg), sym("s2", pTh)])])
    let err = refusal(moduleD("ambiguous", @[], @[amb, k]))
    doAssert "amb" in err and "ambiguous" in err, "ambiguous return leaf refuses, got: " & err

  block shapeAndArityMismatch:
    let p64 = tPtr(caDevice, tInt(64))
    let f = procD("f", @[param("p", pD)], tVoid(), @[])
    let k = procD("k", @[param("s", p64)], tVoid(), @[invokeS(f, @[sym("s", p64)])])
    let shapeErr = refusal(moduleD("shape", @[], @[f, k]))
    doAssert "f" in shapeErr and "formal 0" in shapeErr and "shape" in shapeErr,
      "shape mismatch refuses naming proc and formal: " & shapeErr
    let g = procD("g", @[param("a", pD), param("b", pD)], tVoid(), @[])
    let k2 = procD("k2", @[param("s", pD)], tVoid(), @[invokeS(g, @[sym("s", pD)])])
    let arityErr = refusal(moduleD("arity", @[], @[g, k2]))
    doAssert "g" in arityErr and "expects 2" in arityErr,
      "arity mismatch refuses naming proc and expected count: " & arityErr
    doAssert "formal 1" in arityErr and "shapes ctPtr<ctInt:32> / none" in arityErr,
      "arity mismatch names the failing formal index and shape key: " & arityErr
    let h = procD("h", @[param("a", pD)], tVoid(), @[])
    let k3 = procD("k3", @[param("s", pD), param("t", pD)], tVoid(), @[
      invokeS(h, @[sym("s", pD), sym("t", pD)])])
    let extraErr = refusal(moduleD("arityExtra", @[], @[h, k3]))
    doAssert "expects 1" in extraErr and "formal 1" in extraErr and
      "shapes none / ctPtr<ctInt:32>" in extraErr,
      "an excess argument names the failing argument index and shape key: " & extraErr

  block deterministicPointerCloneName:
    let read = procD("read", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(read, @[sym("s", pTg)])])
    let m = moduleD("cloneName", @[], @[read, k])
    runPass(m)
    doAssert m.procs.len == 3
    doAssert m.procs[1].name == ptrCloneName("read", caThreadgroup),
      "clone name follows callee and argument type key, got: " & m.procs[1].name

  block noCloneCases:
    let scalar = procD("scalar", @[param("x", t32)], t32, @[retS(sym("x", t32))])
    let eq = procD("eq", @[param("p", pD)], tVoid(), @[])
    let k = procD("k", @[param("s", pD)], tVoid(), @[
      invokeS(scalar, @[intLit(1, t32)]),
      invokeS(eq, @[sym("s", pD)])])
    let m = moduleD("none", @[], @[scalar, eq, k])
    runPass(m)
    doAssert m.procs.len == 3, "pointer-free and equal-space calls leave no clone"
    doAssert m.procs[0].name == "scalar" and m.procs[1].name == "eq"
    doAssert m.procs[2].body[0].callCallee.name == "scalar"
    doAssert m.procs[2].body[1].callCallee.name == "eq"

  block uninitializedDeviceLocal:
    let u = procD("u", @[param("p", pD)], tVoid(), @[
      varD("q", pD),
      asgnS(derefE(sym("q", pD)), intLit(0, t32))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(u, @[sym("s", pTg)])])
    let m = moduleD("uninit", @[], @[u, k])
    runPass(m)
    doAssert m.procs.len == 3
    let uc = m.procs[1]
    doAssert uc.name.startsWith("u_")
    doAssert uc.params[0].typ.addressSpace == caThreadgroup
    doAssert uc.body[0].declType.addressSpace == caDevice
    doAssert uc.body[1].lhs.derefOperand.typ.addressSpace == caDevice

  block sentinelBranches:
    let rawD = tAptr(caDevice, t32)
    let s = procD("s", @[param("p", pD), param("raw", rawD), param("o", t32)], tVoid(), @[
      varD("a", pD, addrE(pD, patE(sym("raw", rawD), intLit(0, t32)))),
      varD("b", pD, castE(pD, sym("o", t32)))])
    let k = procD("k", @[param("sP", pTg), param("sRaw", rawD), param("o", t32)], tVoid(), @[
      invokeS(s, @[sym("sP", pTg), sym("sRaw", rawD), sym("o", t32)])])
    let m = moduleD("sentinel", @[], @[s, k])
    runPass(m)
    doAssert m.procs.len == 3
    let sc = m.procs[1]
    doAssert sc.name.startsWith("s_")
    let a = sc.body[0]
    doAssert a.init.kind == eAddr and a.init.addrType.addressSpace == caDevice
    doAssert a.declType.addressSpace == caDevice
    doAssert a.init.addrOperand.kind == ePat
    doAssert a.init.addrOperand.patBase.typ.addressSpace == caDevice
    let b = sc.body[1]
    doAssert b.init.kind == eCast and b.init.castType.addressSpace == caDevice
    doAssert b.declType.addressSpace == caDevice

  block placementOrder:
    let b = procD("b", @[param("p", pD)], tVoid(), @[])
    let a = procD("a", @[param("p", pD)], tVoid(), @[])
    let k = procD("k", @[param("s", pTg), param("r", pTh)], tVoid(), @[
      invokeS(b, @[sym("s", pTg)]),
      invokeS(b, @[sym("r", pTh)]),
      invokeS(a, @[sym("s", pTg)])])
    let m = moduleD("place", @[], @[b, a, k])
    runPass(m)
    doAssert m.procs.len == 6
    doAssert m.procs[0].name == "b"
    doAssert m.procs[1].name.startsWith("b_")
    doAssert m.procs[2].name.startsWith("b_") and m.procs[1].name != m.procs[2].name
    doAssert m.procs[3].name == "a"
    doAssert m.procs[4].name.startsWith("a_")
    doAssert m.procs[5].name == "k"

  block storedExpressionTypes:
    let ad = addE(pD, sym("p", pD), intLit(1, pD))
    let neg = negE(pD, sym("p", pD))
    let cmp = eqE(sym("p", pD), sym("p", pD))
    let tern = ternaryE(pD, trueE(), sym("p", pD), sym("p", pD))
    let sz = sizeofE(pD)
    let arrTy = tArray(2, pD)
    let ac = aconstrE(arrTy, sym("p", pD), sym("p", pD))
    let nilP = nilE(pD)
    let expr = procD("expr", @[param("p", pD)], tVoid(), @[
      varD("ad", pD, ad),
      varD("neg", pD, neg),
      varD("cmp", tBool(), cmp),
      varD("tern", pD, tern),
      varD("sz", tUint(64), sz),
      varD("arr", arrTy, ac),
      varD("n", pD, nilP)])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(expr, @[sym("s", pTg)])])
    let m = moduleD("exprTypes", @[], @[expr, k])
    runPass(m)
    doAssert m.procs.len == 3
    let c = m.procs[1]
    doAssert c.name.startsWith("expr_")
    doAssert c.body[0].init.opType.addressSpace == caThreadgroup
    doAssert c.body[1].init.unType.addressSpace == caThreadgroup
    doAssert c.body[2].init.cmpType.addressSpace == caThreadgroup
    doAssert c.body[3].init.ternType.addressSpace == caThreadgroup
    doAssert c.body[4].init.ofType.addressSpace == caThreadgroup
    doAssert c.body[5].init.acType.kind == ctArray and c.body[5].init.acType.aElem.addressSpace == caThreadgroup
    doAssert c.body[6].init.nilType.addressSpace == caThreadgroup and c.body[6].declType.addressSpace == caThreadgroup


  block originalCallerStructReturn:
    let viewD = viewType("View", caDevice)
    let viewTg = viewType("ViewTg", caThreadgroup)
    let make = procD("make", @[param("v", viewD)], viewD, @[
      varD("r", viewD, oconstrE(viewD,
        kv("data", dotE(sym("v", viewD), "data")),
        kv("n", dotE(sym("v", viewD), "n")))),
      retS(sym("r", viewD))])
    let consume = procD("consume", @[param("w", viewD), param("dst", pD)], tVoid(), @[
      asgnS(derefE(sym("dst", pD)), derefE(dotE(sym("w", viewD), "data")))])
    let caller = procD("caller", @[param("s", viewTg), param("dst", pTg)], tVoid(), @[
      varD("w", viewD, invokeE(make, @[sym("s", viewTg)])),
      asgnS(derefE(sym("dst", pTg)), derefE(dotE(sym("w", viewD), "data"))),
      invokeS(consume, @[sym("w", viewD), sym("dst", pTg)])])
    let m = moduleD("origCaller", @[viewD, viewTg], @[make, consume, caller])
    runPass(m)
    doAssert m.procs.len == 5, "originals plus clones of both pointer-bearing callees"
    let mk = m.procs[1]
    let ck = m.procs[3]
    doAssert m.procs[0].name == "make" and mk.name.startsWith("make_")
    doAssert m.procs[2].name == "consume" and ck.name.startsWith("consume_")
    doAssert m.procs[4].name == "caller"
    doAssert mk.ret.name == "ViewTg", "clone return reuses the registered respaced struct variant"
    doAssert mk.ret.fields[0].typ.addressSpace == caThreadgroup
    doAssert mk.ret.fields[1].typ.kind == ctInt
    let stored = m.procs[4].body[0]
    doAssert stored.init.kind == eCall and stored.init.callee.name == mk.name
    doAssert stored.declType.name == mk.ret.name and stored.declType.name != "View",
      "original local follows the clone return type"
    let read = m.procs[4].body[1].rhs
    doAssert read.kind == eDeref and read.derefOperand.kind == eDot
    doAssert read.derefOperand.dotBase.typ.name == mk.ret.name
    doAssert read.derefOperand.getExprType().addressSpace == caThreadgroup
    let forward = m.procs[4].body[2]
    doAssert forward.kind == sCall and forward.callCallee.name == ck.name,
      "original caller forwards the clone-typed local to the specialized callee"
    doAssert forward.callCallee.typ.params[0].name == mk.ret.name
    doAssert forward.callCallee.typ.params[0].fields[0].typ.addressSpace == caThreadgroup
    doAssert ck.params[0].typ.name == mk.ret.name
    doAssert ck.params[0].typ.fields[0].typ.addressSpace == caThreadgroup
    doAssert ck.params[1].typ.addressSpace == caThreadgroup
    doAssert ck.body[0].rhs.derefOperand.getExprType().addressSpace == caThreadgroup
    doAssert m.procs[0].ret.name == "View"
    doAssert m.procs[0].body[0].init.ocType.name == "View"

  block mixedFormalsVoidBody:
    let f = procD("f", @[param("a", pD), param("b", pD)], tVoid(), @[
      varD("q", pD, nilE(pD)),
      varD("cmp", tBool(), eqE(sym("b", pD), sym("a", pD))),
      varD("sz", tUint(64), sizeofE(pD))])
    let k = procD("k", @[param("s1", pTg), param("s2", pTh)], tVoid(), @[
      invokeS(f, @[sym("s1", pTg), sym("s2", pTh)])])
    let m = moduleD("mixedVoid", @[], @[f, k])
    runPass(m)
    doAssert m.procs.len == 3, "mixed same-shape formals do not refuse a void body"
    let fc = m.procs[1]
    doAssert fc.name.startsWith("f_")
    doAssert fc.params[0].typ.addressSpace == caThreadgroup
    doAssert fc.params[1].typ.addressSpace == caThread
    doAssert fc.body[0].declType.addressSpace == caDevice
    doAssert fc.body[0].init.nilType.addressSpace == caDevice
    doAssert fc.body[1].init.cmpType.addressSpace == caThread,
      "comparison type follows its rewritten operand"
    doAssert fc.body[2].init.ofType.addressSpace == caDevice
    doAssert fc.body[2].declType.kind == ctUint and fc.body[2].declType.bits == 64

  block internOrderWithCollidingName:
    let viewD = viewType("View", caDevice)
    let viewTg = viewType("ViewTg", caThreadgroup)
    let retD = retViewType("RetView", caDevice)
    let retEq = retViewType("RetTgEq", caThreadgroup)
    let colliding = tStruct(structVariantName(@[fld("data", pTg), fld("tag", t32)]), fld("x", tInt(64)))
    let m1 = wrapModule("orderEqualFirst", @[retEq, viewD, viewTg, retD, colliding], viewD, viewTg, retD)
    let m2 = wrapModule("orderCollidingFirst", @[colliding, viewD, viewTg, retD, retEq], viewD, viewTg, retD)
    runPass(m1)
    runPass(m2)
    doAssert m1.procs[1].ret.name == "RetTgEq" and m2.procs[1].ret.name == "RetTgEq",
      "an existing equal struct variant is reused independent of m.types order"
    doAssert m1.procs[1].name == m2.procs[1].name,
      "clone naming ignores m.types order"

  block deterministicVariantNames:
    let viewD = viewType("View", caDevice)
    let viewTg = viewType("ViewTg", caThreadgroup)
    let retD = retViewType("RetView", caDevice)
    let expectedStruct = structVariantName(@[fld("data", pTg), fld("tag", t32)])
    let m1 = wrapModule("namesA", @[retD, viewD, viewTg], viewD, viewTg, retD)
    let m2 = wrapModule("namesB", @[viewTg, retD, viewD], viewD, viewTg, retD)
    runPass(m1)
    runPass(m2)
    doAssert m1.procs[1].ret.name == expectedStruct,
      "minted struct variant name follows the field key, got: " & m1.procs[1].ret.name
    doAssert m2.procs[1].ret.name == expectedStruct,
      "minted struct variant name ignores m.types order"
    doAssert m1.procs[1].name == m2.procs[1].name, "clone naming ignores m.types order"

  block structFieldFallback:
    let tri = tStruct("Tri", fld("a", pD), fld("b", pD), fld("c", pD))
    let makeTri = procD("makeTri", @[param("p", pD)], tri, @[
      varD("r", tri, oconstrE(tri,
        kv("a", sym("p", pD)),
        kv("b", intLit(0, t32)))),
      retS(sym("r", tri))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(makeTri, @[sym("s", pTg)])])
    let m = moduleD("oconstrFallback", @[tri], @[makeTri, k])
    runPass(m)
    doAssert m.procs.len == 3
    let c = m.procs[1]
    doAssert c.name.startsWith("makeTri_")
    let r = c.body[0]
    doAssert r.init.kind == eOconstr
    doAssert r.init.ocType.name == c.ret.name, "constructor type reuses the clone return variant"
    doAssert r.init.ocType.fields[0].typ.addressSpace == caThreadgroup
    doAssert r.init.ocType.fields[1].typ.kind == ctPtr and
      r.init.ocType.fields[1].typ.addressSpace == caThreadgroup,
      "a mismatched field value falls back to the respaced formal field"
    doAssert r.init.ocType.fields[2].typ.kind == ctPtr and
      r.init.ocType.fields[2].typ.addressSpace == caThreadgroup,
      "a missing field value falls back to the respaced formal field"
    doAssert r.declType.name == c.ret.name

  block emptyArrayConstruct:
    let arrTy = tArray(2, pD)
    let fill = procD("fill", @[param("p", pD)], tVoid(), @[
      varD("arr", arrTy, aconstrE(arrTy))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(fill, @[sym("s", pTg)])])
    let m = moduleD("emptyAconstr", @[], @[fill, k])
    runPass(m)
    doAssert m.procs.len == 3
    let c = m.procs[1]
    doAssert c.name.startsWith("fill_")
    let d = c.body[0]
    doAssert d.init.kind == eAconstr and d.init.elems.len == 0
    doAssert d.init.acType.kind == ctArray and d.init.acType.aN == 2
    doAssert d.init.acType.aElem.addressSpace == caThreadgroup
    doAssert d.declType.kind == ctArray and d.declType.aN == 2
    doAssert d.declType.aElem.addressSpace == caThreadgroup

  block ambiguousStructReturnLeaf:
    let retStruct = tStruct("RetS", fld("data", pD), fld("tag", t32))
    let amb = procD("retAmb", @[param("a", pD), param("b", pD)], retStruct, @[
      retS(sym("a", pD))])
    let k = procD("k", @[param("s1", pTg), param("s2", pTh)], tVoid(), @[
      invokeS(amb, @[sym("s1", pTg), sym("s2", pTh)])])
    let err = refusal(moduleD("ambStruct", @[retStruct], @[amb, k]))
    doAssert "retAmb" in err and "ambiguous" in err and "ctPtr<ctInt:32>" in err,
      "an ambiguous leaf inside a returned struct refuses naming the callee and shape, got: " & err

  block castOverPointerExpressions:
    let id = procD("id", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let castFn = procD("castFn", @[param("p", pD)], pD, @[
      varD("q", pD, castE(pD, invokeE(id, @[sym("p", pD)]))),
      varD("n", pD, castE(pD, nilE(pD))),
      varD("c", pD, castE(pD, ternaryE(pD, trueE(), sym("p", pD), sym("p", pD)))),
      retS(sym("q", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(castFn, @[sym("s", pTg)])])
    let m = moduleD("castExprs", @[], @[id, castFn, k])
    runPass(m)
    doAssert m.procs.len == 5, "one clone for the nested callee and one for the cast driver"
    let idClone = m.procs[1]
    let fc = m.procs[3]
    doAssert idClone.name == ptrCloneName("id", caThreadgroup)
    doAssert fc.name.startsWith("castFn_")
    doAssert fc.ret.addressSpace == caThreadgroup
    let q = fc.body[0]
    doAssert q.init.kind == eCast and q.init.castType.addressSpace == caThreadgroup
    doAssert q.init.castOperand.kind == eCall and q.init.castOperand.callee.name == idClone.name
    doAssert q.init.castOperand.callee.typ.ret.addressSpace == caThreadgroup
    doAssert q.declType.addressSpace == caThreadgroup
    let n = fc.body[1]
    doAssert n.init.kind == eCast and n.init.castType.addressSpace == caThreadgroup
    doAssert n.init.castOperand.kind == eNil and n.init.castOperand.nilType.addressSpace == caThreadgroup
    doAssert n.declType.addressSpace == caThreadgroup
    let c = fc.body[2]
    doAssert c.init.kind == eCast and c.init.castType.addressSpace == caThreadgroup
    doAssert c.init.castOperand.kind == eTernary and c.init.castOperand.ternType.addressSpace == caThreadgroup
    doAssert c.declType.addressSpace == caThreadgroup

  block exprSpaceBranches:
    let boxD = tStruct("Box", fld("data", pD), fld("n", t32))
    let boxTg = tStruct("BoxTg", fld("data", pTg), fld("n", t32))
    let read = procD("read", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let expr = procD("expr", @[param("v", boxD), param("p", pD)], tVoid(), @[
      varD("d", pD, castE(pD, dotE(sym("v", boxD), "data"))),
      varD("dr", pD, castE(pD, derefE(sym("p", pD)))),
      varD("atp", pD, castE(pD, atE(sym("p", pD), intLit(0, t32)))),
      varD("ar", pD, addrE(pD, addE(pD, sym("p", pD), sym("p", pD)))),
      varD("cv", pD, castE(pD, convE(t32, sym("p", pD)))),
      iteS(ltE(intLit(0, t32), intLit(1, t32)),
        @[varD("fromThen", pD, invokeE(read, @[sym("p", pD)]))],
        @[varD("fromElse", pD, invokeE(read, @[sym("p", pD)]))]),
      whileS(ltE(intLit(0, t32), intLit(1, t32)),
        @[varD("fromWhile", pD, invokeE(read, @[sym("p", pD)]))]),
      discardS(invokeE(read, @[sym("p", pD)]))])
    let k = procD("k", @[param("b", boxTg), param("s", pTg)], tVoid(), @[
      invokeS(expr, @[sym("b", boxTg), sym("s", pTg)])])
    let m = moduleD("exprBranches", @[boxD, boxTg], @[read, expr, k])
    runPass(m)
    doAssert m.procs.len == 5, "one clone for the callee and one for the branch driver"
    let rc = m.procs[1]
    let ec = m.procs[3]
    doAssert rc.name == ptrCloneName("read", caThreadgroup)
    doAssert ec.name.startsWith("expr_")
    doAssert ec.params[0].typ.name == "BoxTg"
    doAssert ec.params[1].typ.addressSpace == caThreadgroup
    let d = ec.body[0]
    doAssert d.init.kind == eCast and d.init.castType.addressSpace == caThreadgroup
    doAssert d.init.castOperand.kind == eDot and d.init.castOperand.dotBase.typ.name == "BoxTg"
    doAssert d.init.castOperand.getExprType().addressSpace == caThreadgroup
    doAssert d.declType.addressSpace == caThreadgroup
    let dr = ec.body[1]
    doAssert dr.init.kind == eCast and dr.init.castType.addressSpace == caThreadgroup
    doAssert dr.init.castOperand.kind == eDeref and dr.init.castOperand.derefOperand.typ.addressSpace == caThreadgroup
    doAssert dr.declType.addressSpace == caThreadgroup
    let atp = ec.body[2]
    doAssert atp.init.kind == eCast and atp.init.castType.addressSpace == caThreadgroup
    doAssert atp.init.castOperand.kind == eAt and atp.init.castOperand.atBase.typ.addressSpace == caThreadgroup
    doAssert atp.declType.addressSpace == caThreadgroup
    let ar = ec.body[3]
    doAssert ar.init.kind == eAddr and ar.init.addrType.addressSpace == caThreadgroup
    doAssert ar.init.addrOperand.kind == eAdd and ar.init.addrOperand.opType.addressSpace == caThreadgroup
    doAssert ar.init.addrOperand.left.typ.addressSpace == caThreadgroup
    doAssert ar.declType.addressSpace == caThreadgroup
    let cv = ec.body[4]
    doAssert cv.init.kind == eCast and cv.init.castType.addressSpace == caThreadgroup
    doAssert cv.init.castOperand.kind == eConv and cv.init.castOperand.castType.kind == ctInt
    doAssert cv.declType.addressSpace == caThreadgroup
    let branch = ec.body[5]
    doAssert branch.kind == sIte
    for body in [branch.thenBody, branch.elseBody]:
      let v = body[0]
      doAssert v.init.kind == eCall and v.init.callee.name == rc.name
      doAssert v.init.callee.typ.ret.addressSpace == caThreadgroup
      doAssert v.declType.addressSpace == caThreadgroup
    let loop = ec.body[6]
    doAssert loop.kind == sWhile and loop.whileBody[0].init.callee.name == rc.name
    doAssert loop.whileBody[0].declType.addressSpace == caThreadgroup
    let discarded = ec.body[7]
    doAssert discarded.kind == sDiscard and discarded.discardVal.kind == eCall
    doAssert discarded.discardVal.callee.name == rc.name
    doAssert discarded.discardVal.callee.typ.ret.addressSpace == caThreadgroup
    doAssert m.procs[2].body[0].init.castType.addressSpace == caDevice
    doAssert m.procs[2].body[5].thenBody[0].init.callee.name == "read"

  block nonModuleCallees:
    let helper = procD("helper", @[param("x", pD)], tVoid(), @[])
    let extTyp = tProcT(pD, tVoid())
    let extCall = sym("external", extTyp)
    let builtinCall = sym("barrier", extTyp, builtin = true)
    let work = procD("work", @[param("p", pD)], tVoid(), @[
      varD("g", pD, sym("g", pTh)),
      varD("keep", pTh),
      callS(extCall, @[sym("p", pD)]),
      callS(builtinCall, @[sym("p", pD)]),
      invokeS(helper, @[sym("p", pD)]),
      varD("gd", pD, sym("gd", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(work, @[sym("s", pTg)])])
    let m = moduleD("nonModule", @[], @[helper, work, k])
    m.globals = @[varD("g", pTh), varD("gd", pD)]
    m.verifyIR = false
    runPass(m)
    doAssert m.procs.len == 5, "module callees clone while non-module and builtin callees stay single"
    let hc = m.procs[1]
    let wc = m.procs[3]
    doAssert hc.name == ptrCloneName("helper", caThreadgroup)
    doAssert wc.name == ptrCloneName("work", caThreadgroup)
    doAssert m.procs[0].name == "helper" and m.procs[2].name == "work" and m.procs[4].name == "k"
    let g = wc.body[0]
    doAssert g.init.kind == eSym and g.init.name == "g"
    doAssert g.init.typ.addressSpace == caThread, "non-env global symbol keeps its emitted space"
    doAssert g.declType.addressSpace == caThread
    let keep = wc.body[1]
    doAssert keep.init == nil and keep.declType.addressSpace == caThread,
      "uninitialized non-result local keeps its emitted space"
    let ext = wc.body[2]
    doAssert ext.kind == sCall and ext.callCallee.kind == eSym
    doAssert ext.callCallee.name == "external" and not ext.callCallee.builtin
    doAssert ext.callCallee.typ.params.len == 1 and ext.callCallee.typ.params[0].addressSpace == caDevice
    doAssert ext.callCallee.typ.ret.kind == ctVoid
    doAssert ext.callArgs[0].getExprType().addressSpace == caThreadgroup
    let builtinStmt = wc.body[3]
    doAssert builtinStmt.callCallee.name == "barrier" and builtinStmt.callCallee.builtin
    doAssert builtinStmt.callCallee.typ.params[0].addressSpace == caDevice
    doAssert builtinStmt.callArgs[0].getExprType().addressSpace == caThreadgroup
    let hcall = wc.body[4]
    doAssert hcall.kind == sCall and hcall.callCallee.name == hc.name
    doAssert hcall.callCallee.typ.params[0].addressSpace == caThreadgroup
    doAssert hc.params[0].typ.addressSpace == caThreadgroup
    let gd = wc.body[5]
    doAssert gd.init.kind == eSym and gd.init.name == "gd" and
      gd.init.typ.addressSpace == caDevice,
      "a device global symbol is not respaced by the clone binds"
    doAssert gd.declType.addressSpace == caDevice

  block builtinSkipped:
    let barrier = procD("barrier", @[param("p", pD)], tVoid(), @[])
    let builtinSym = sym("barrier", tProcT(ret = tVoid()), builtin = true)
    let k = procD("k", @[param("p", pD)], tVoid(), @[callS(builtinSym, @[])])
    let m = moduleD("builtinSkip", @[], @[barrier, k])
    runPass(m)
    doAssert m.procs.len == 2, "a builtin callee sharing a module proc name is skipped"
    doAssert m.procs[1].body[0].callCallee.name == "barrier"
    doAssert m.procs[1].body[0].callCallee.builtin
    doAssert m.procs[1].body[0].callCallee.typ.params.len == 0

  block cloneReturnRefusal:
    let castFn = procD("castFn", @[param("p", pD)], pD, @[
      varD("q", pD, castE(pD, intLit(0, t32))),
      retS(sym("q", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(castFn, @[sym("s", pTg)])])
    let err = refusal(moduleD("retRefusal", @[], @[castFn, k]))
    doAssert "clone 'castFn_" in err and "from 'castFn'" in err,
      "clone return refusal names the clone and source proc, got: " & err
    doAssert "returns" in err and "expected" in err,
      "clone return refusal names the value and expected types, got: " & err
    doAssert "ctPtr:caDevice" in err and "ctPtr:caThreadgroup" in err,
      "clone return refusal reports both address spaces, got: " & err

  block bareReturnValidation:
    let f = procD("f", @[param("p", pD)], pD, @[retS()])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(f, @[sym("s", pTg)])])
    let err = refusal(moduleD("bareReturn", @[], @[f, k]))
    doAssert "from 'f'" in err and "returns nil" in err and "expected" in err,
      "a non-void clone refuses a bare return, got: " & err
    let v = procD("v", @[param("p", pD)], tVoid(), @[retS()])
    let kv = procD("kv", @[param("s", pTg)], tVoid(), @[invokeS(v, @[sym("s", pTg)])])
    let mv = moduleD("bareVoid", @[], @[v, kv])
    runPass(mv)
    doAssert mv.procs.len == 3, "a void clone accepts a bare return"
    doAssert mv.procs[1].name.startsWith("v_")
    doAssert mv.procs[1].body[0].kind == sRet and mv.procs[1].body[0].retVal == nil

  block constantSentinelPreservation:
    let pConst = tPtr(caConstant, t32)
    let u = procD("u", @[param("p", pD), param("o", t32)], tVoid(), @[
      varD("q", pConst),
      varD("c", pConst, castE(pConst, sym("o", t32)))])
    let k = procD("k", @[param("s", pTg), param("o", t32)], tVoid(), @[
      invokeS(u, @[sym("s", pTg), sym("o", t32)])])
    let m = moduleD("constSentinel", @[], @[u, k])
    runPass(m)
    doAssert m.procs.len == 3
    let uc = m.procs[1]
    doAssert uc.name.startsWith("u_")
    doAssert uc.body[0].declType.addressSpace == caConstant,
      "uninitialized non-result local keeps its non-device space"
    doAssert uc.body[1].init.kind == eCast and uc.body[1].init.castType.addressSpace == caConstant,
      "an integer-operand cast keeps its non-device target space"
    doAssert uc.body[1].declType.addressSpace == caConstant

  block uninitializedResultClone:
    let f = procD("f", @[param("p", pD)], pD, @[
      varD("result", pD),
      asgnS(sym("result", pD), sym("p", pD)),
      retS(sym("result", pD))])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(f, @[sym("s", pTg)])])
    let m = moduleD("resultClone", @[], @[f, k])
    runPass(m)
    doAssert m.procs.len == 3
    let fc = m.procs[1]
    doAssert fc.name.startsWith("f_")
    doAssert fc.ret.addressSpace == caThreadgroup
    doAssert fc.body[0].kind == sVar and fc.body[0].name == "result"
    doAssert fc.body[0].init == nil and fc.body[0].declType.addressSpace == caThreadgroup,
      "an uninitialized result local takes the clone return space"
    doAssert fc.body[1].lhs.typ.addressSpace == caThreadgroup
    doAssert fc.body[2].retVal.typ.addressSpace == caThreadgroup

  block arrayPointerLeaves:
    let arrD = tArray(2, pD)
    let arrTg = tArray(2, pTg)
    let f = procD("dup", @[param("a", arrD)], arrD, @[retS(sym("a", arrD))])
    let k = procD("k", @[param("s", arrTg)], tVoid(), @[invokeS(f, @[sym("s", arrTg)])])
    let m = moduleD("arrayLeaves", @[], @[f, k])
    runPass(m)
    doAssert m.procs.len == 3
    let fc = m.procs[1]
    doAssert fc.name.startsWith("dup_")
    doAssert fc.params[0].typ.kind == ctArray and fc.params[0].typ.aN == 2
    doAssert fc.params[0].typ.aElem.addressSpace == caThreadgroup
    doAssert fc.ret.kind == ctArray and fc.ret.aN == 2
    doAssert fc.ret.aElem.addressSpace == caThreadgroup
    doAssert fc.body[0].retVal.typ.kind == ctArray and fc.body[0].retVal.typ.aN == 2
    doAssert fc.body[0].retVal.typ.aElem.addressSpace == caThreadgroup

  block holderSpanVectorProc:
    let spTy = tSpan(caConstant, pD)
    let vecTy = tVec(4, pD)
    let cbTy = tProcT(pD, t32)
    let holderD = tStruct("HolderD", fld("ptrf", pD), fld("sp", spTy), fld("vec", vecTy), fld("cb", cbTy))
    let holderTg = tStruct("HolderTg", fld("ptrf", pTg), fld("sp", spTy), fld("vec", vecTy), fld("cb", cbTy))
    let hold = procD("hold", @[param("v", holderD)], holderD, @[
      varD("r", holderD, oconstrE(holderD,
        kv("ptrf", dotE(sym("v", holderD), "ptrf")),
        kv("sp", dotE(sym("v", holderD), "sp")),
        kv("vec", dotE(sym("v", holderD), "vec")),
        kv("cb", dotE(sym("v", holderD), "cb")))),
      retS(sym("r", holderD))])
    let k = procD("k", @[param("h", holderTg)], tVoid(), @[invokeS(hold, @[sym("h", holderTg)])])
    let m = moduleD("holder", @[holderD, holderTg], @[hold, k])
    runPass(m)
    doAssert m.procs.len == 3
    let hc = m.procs[1]
    doAssert hc.name.startsWith("hold_")
    doAssert hc.params[0].typ.name == "HolderTg"
    doAssert hc.ret.name == "HolderTg", "respaced struct variant reuses the registered holder variant"
    doAssert hc.ret.fields.len == 4
    doAssert hc.ret.fields[0].typ.kind == ctPtr and hc.ret.fields[0].typ.addressSpace == caThreadgroup
    let sp = hc.ret.fields[1].typ
    doAssert sp.kind == ctSpan and sp.sSpace == caConstant
    doAssert sp.sElem.kind == ctPtr and sp.sElem.addressSpace == caDevice,
      "a span field keeps its own space and element pointer space"
    let vec = hc.ret.fields[2].typ
    doAssert vec.kind == ctVector and vec.vN == 4 and vec.vElem.addressSpace == caDevice,
      "a vector field is copied unchanged"
    let cb = hc.ret.fields[3].typ
    doAssert cb.kind == ctProc and cb.params.len == 1 and cb.params[0].addressSpace == caDevice
    doAssert cb.ret.kind == ctInt and cb.ret.bits == 32,
      "a proc field is copied unchanged"
    doAssert hc.body[0].init.kind == eOconstr and hc.body[0].init.ocType.name == hc.ret.name


  block originalBodyAssignment:
    let viewD = viewType("View", caDevice)
    let viewTg = viewType("ViewTg", caThreadgroup)
    let make = procD("make", @[param("v", viewD)], viewD, @[
      varD("r", viewD, oconstrE(viewD,
        kv("data", dotE(sym("v", viewD), "data")),
        kv("n", dotE(sym("v", viewD), "n")))),
      retS(sym("r", viewD))])
    let consume = procD("consume", @[param("w", viewD), param("dst", pD)], tVoid(), @[
      asgnS(derefE(sym("dst", pD)), derefE(dotE(sym("w", viewD), "data")))])
    let pick = procD("pick", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let useP = procD("useP", @[param("q", pD)], tVoid(), @[
      asgnS(derefE(sym("q", pD)), intLit(0, t32))])
    let caller = procD("caller", @[param("s", viewTg), param("dst", pTg), param("src", pTg)], tVoid(), @[
      varD("w", viewD),
      asgnS(sym("w", viewD), invokeE(make, @[sym("s", viewTg)])),
      asgnS(derefE(sym("dst", pTg)), derefE(dotE(sym("w", viewD), "data"))),
      invokeS(consume, @[sym("w", viewD), sym("dst", pTg)]),
      varD("q", pD),
      asgnS(sym("q", pD), invokeE(pick, @[sym("src", pTg)])),
      invokeS(useP, @[sym("q", pD)])])
    let m = moduleD("origAssign", @[viewD, viewTg], @[make, consume, pick, useP, caller])
    runPass(m)
    doAssert m.procs.len == 9
    let mk = m.procs[1]
    let ck = m.procs[3]
    let pk = m.procs[5]
    let uk = m.procs[7]
    let orig = m.procs[8]
    doAssert orig.name == "caller"
    doAssert mk.name.startsWith("make_") and ck.name.startsWith("consume_")
    doAssert pk.name.startsWith("pick_") and uk.name.startsWith("useP_")
    let wDecl = orig.body[0]
    doAssert wDecl.init == nil and wDecl.declType.name == mk.ret.name,
      "an uninitialized original local assigned a clone result follows the clone type"
    doAssert wDecl.declType.name != "View"
    let wAsg = orig.body[1]
    doAssert wAsg.lhs.kind == eSym and wAsg.lhs.name == "w" and
      wAsg.rhs.kind == eCall and wAsg.rhs.callee.name == mk.name
    doAssert sameType(wAsg.lhs.typ, wAsg.rhs.getExprType()) and wAsg.lhs.typ.name == mk.ret.name
    let read = orig.body[2].rhs
    doAssert read.kind == eDeref and read.derefOperand.kind == eDot
    doAssert read.derefOperand.dotBase.typ.name == mk.ret.name,
      "later reads follow the assignment-updated local type"
    doAssert read.derefOperand.getExprType().addressSpace == caThreadgroup
    let forward = orig.body[3]
    doAssert forward.kind == sCall and forward.callCallee.name == ck.name
    doAssert forward.callArgs[0].typ.name == mk.ret.name and
      forward.callCallee.typ.params[0].name == mk.ret.name and ck.params[0].typ.name == mk.ret.name
    doAssert ck.params[0].typ.fields[0].typ.addressSpace == caThreadgroup and
      ck.params[1].typ.addressSpace == caThreadgroup
    let qDecl = orig.body[4]
    doAssert qDecl.init == nil and qDecl.declType.addressSpace == caThreadgroup,
      "an uninitialized original pointer local assigned a clone result follows the clone type"
    let qAsg = orig.body[5]
    doAssert qAsg.lhs.kind == eSym and qAsg.lhs.name == "q" and
      qAsg.rhs.kind == eCall and qAsg.rhs.callee.name == pk.name
    doAssert sameType(qAsg.lhs.typ, qAsg.rhs.getExprType()) and
      qAsg.lhs.typ.addressSpace == caThreadgroup
    let pforward = orig.body[6]
    doAssert pforward.kind == sCall and pforward.callCallee.name == uk.name and
      pforward.callArgs[0].typ.addressSpace == caThreadgroup
    doAssert uk.params[0].typ.addressSpace == caThreadgroup and pk.ret.addressSpace == caThreadgroup

  block originalBodyStoredExpressions:
    let viewD = viewType("View", caDevice)
    let viewTg = viewType("ViewTg", caThreadgroup)
    let make = procD("make", @[param("v", viewD)], viewD, @[
      varD("r", viewD, oconstrE(viewD,
        kv("data", dotE(sym("v", viewD), "data")),
        kv("n", dotE(sym("v", viewD), "n")))),
      retS(sym("r", viewD))])
    let slot = tStruct("Slot", fld("w", viewD), fld("tag", tInt(32)))
    let slotTg = tStruct("SlotTg", fld("w", viewTg), fld("tag", tInt(32)))
    let arrD = tArray(2, pD)
    let pick = procD("pick", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let caller = procD("caller", @[param("s", viewTg), param("p", pTg)], tVoid(), @[
      varD("w", viewD, invokeE(make, @[sym("s", viewTg)])),
      varD("q", pD, invokeE(pick, @[sym("p", pTg)])),
      varD("slot", slot, oconstrE(slot, kv("w", sym("w", viewD)), kv("tag", intLit(0, t32)))),
      varD("ad", pD, addE(pD, sym("q", pD), intLit(1, pD))),
      varD("neg", pD, negE(pD, sym("q", pD))),
      varD("cmp", tBool(), eqE(sym("q", pD), sym("q", pD))),
      varD("tern", pD, ternaryE(pD, trueE(), sym("q", pD), sym("q", pD))),
      varD("arr", arrD, aconstrE(arrD, sym("q", pD), sym("q", pD))),
      varD("empty", arrD, aconstrE(arrD)),
      varD("n", pD, nilE(pD))])
    let m = moduleD("origExpr", @[viewD, viewTg, slot, slotTg, arrD], @[pick, make, caller])
    runPass(m)
    let pk = m.procs[1]
    let orig = m.procs[4]
    doAssert orig.name == "caller"
    let w = orig.body[0]
    doAssert w.init.kind == eCall and w.init.callee.name.startsWith("make_")
    doAssert w.declType.name == m.procs[3].ret.name and w.declType.name == "ViewTg"
    let q = orig.body[1]
    doAssert q.init.kind == eCall and q.init.callee.name == pk.name
    doAssert q.declType.addressSpace == caThreadgroup
    let slotInit = orig.body[2].init
    doAssert slotInit.kind == eOconstr and slotInit.ocType.name == "SlotTg",
      "original oconstr follows clone-returned field, got: " & slotInit.ocType.name
    doAssert slotInit.ocType.fields[0].typ.name == "ViewTg"
    doAssert slotInit.ocType.fields[1].typ.kind == ctInt
    doAssert slotInit.kvFields[0].value.typ.name == w.declType.name
    doAssert orig.body[2].declType.name == "SlotTg"
    let ad = orig.body[3]
    doAssert ad.init.kind == eAdd and ad.init.opType.addressSpace == caThreadgroup
    doAssert ad.init.left.typ.addressSpace == caThreadgroup and ad.declType.addressSpace == caThreadgroup
    let neg = orig.body[4]
    doAssert neg.init.kind == eNeg and neg.init.unType.addressSpace == caThreadgroup
    doAssert neg.init.unOperand.typ.addressSpace == caThreadgroup and neg.declType.addressSpace == caThreadgroup
    let cmp = orig.body[5]
    doAssert cmp.init.kind == eEq and cmp.init.cmpType.addressSpace == caThreadgroup
    doAssert cmp.init.a.typ.addressSpace == caThreadgroup and cmp.declType.kind == ctBool
    let tern = orig.body[6]
    doAssert tern.init.kind == eTernary and tern.init.ternType.addressSpace == caThreadgroup
    doAssert tern.init.thenE.typ.addressSpace == caThreadgroup and tern.declType.addressSpace == caThreadgroup
    let arr = orig.body[7]
    doAssert arr.init.kind == eAconstr and arr.init.acType.kind == ctArray and arr.init.acType.aN == 2
    doAssert arr.init.acType.aElem.addressSpace == caThreadgroup and
      arr.init.elems[0].typ.addressSpace == caThreadgroup
    doAssert arr.declType.kind == ctArray and arr.declType.aElem.addressSpace == caThreadgroup
    let empty = orig.body[8]
    doAssert empty.init.kind == eAconstr and empty.init.elems.len == 0
    doAssert empty.init.acType.kind == ctArray and empty.init.acType.aN == 2
    doAssert empty.init.acType.aElem.addressSpace == caDevice and
      empty.declType.kind == ctArray and empty.declType.aElem.addressSpace == caDevice
    let nilVar = orig.body[9]
    doAssert nilVar.init.kind == eNil and nilVar.init.nilType.addressSpace == caDevice and
      nilVar.declType.addressSpace == caDevice
    doAssert m.procs[0].ret.addressSpace == caDevice
    doAssert m.procs[2].ret.name == "View" and m.procs[2].body[0].init.ocType.name == "View"

  block unchangedNominalStructOriginal:
    let alpha = tStruct("Alpha", fld("p", pD), fld("n", t32))
    let beta = tStruct("Beta", fld("p", pD), fld("n", t32))
    let build = proc(types: seq[CirType]): CirModule =
      let make = procD("makeBeta", @[param("v", beta)], beta, @[
        varD("r", beta, oconstrE(beta,
          kv("p", dotE(sym("v", beta), "p")),
          kv("n", dotE(sym("v", beta), "n")))),
        retS(sym("r", beta))])
      moduleD("unchangedNominal", types, @[make])
    for types in [@[alpha, beta], @[beta, alpha]]:
      let m = build(types)
      let orig = m.procs[0]
      doAssert m.procs.len == 1 and orig.name == "makeBeta"
      doAssert m.types.len == types.len, "unchanged original struct does not grow m.types"
      for t in m.types:
        doAssert not t.name.startsWith("AS_")
      doAssert orig.ret.name == "Beta" and orig.ret == beta
      doAssert orig.body[0].declType.name == "Beta"
      doAssert orig.body[0].init.kind == eOconstr and orig.body[0].init.ocType.name == "Beta"
      doAssert orig.body[0].init.ocType == beta
      doAssert orig.body[1].retVal.kind == eSym and orig.body[1].retVal.typ.name == "Beta"
      doAssert sameType(orig.body[1].retVal.getExprType(), orig.ret)
    let betaTg = tStruct("BetaTg", fld("p", pTg), fld("n", t32))
    let makeC = procD("makeBeta", @[param("v", beta)], beta, @[
      varD("r", beta, oconstrE(beta,
        kv("p", dotE(sym("v", beta), "p")),
        kv("n", dotE(sym("v", beta), "n")))),
      retS(sym("r", beta))])
    let call = procD("call", @[param("b", betaTg)], tVoid(), @[invokeS(makeC, @[sym("b", betaTg)])])
    let mc = moduleD("cloneNominal", @[alpha, beta], @[makeC, call])
    runPass(mc)
    doAssert mc.procs.len == 3
    let mcClone = mc.procs[1]
    doAssert mcClone.name.startsWith("makeBeta_")
    doAssert mcClone.ret.name.startsWith("AS_")
    doAssert mcClone.body[0].init.kind == eOconstr and
      mcClone.body[0].init.ocType.name == mcClone.ret.name
    doAssert mcClone.ret.fields[0].typ.addressSpace == caThreadgroup
    doAssert mc.procs[0].ret.name == "Beta"
    doAssert mc.procs[0].body[0].init.ocType.name == "Beta"
    var minted = 0
    for t in mc.types:
      if t.kind == ctStruct and t.name.startsWith("AS_"):
        minted.inc
    doAssert minted == 1, "clone still mints one respaced struct variant"

  block originalCastTargets:
    let pRetD = tPtr(caDevice, pTg)
    let castProc = procD("castD", @[param("s", pTg)], pD, @[retS(castE(pD, sym("s", pTg)))])
    let addrProc = procD("addrD", @[param("s", pTg)], pRetD, @[retS(addrE(pRetD, sym("s", pTg)))])
    let idProc = procD("id", @[param("p", pD)], pD, @[retS(sym("p", pD))])
    let followProc = procD("follow", @[param("s", pTg)], tVoid(), @[
      varD("c", pD, castE(pD, invokeE(idProc, @[sym("s", pTg)]))),
      discardS(sym("c", pD))])
    let m = moduleD("origCast", @[], @[castProc, addrProc, idProc, followProc])
    runPass(m)
    doAssert m.procs.len == 5
    let castD = m.procs[0]
    let addrD = m.procs[1]
    let id = m.procs[2]
    let idClone = m.procs[3]
    let follow = m.procs[4]
    doAssert castD.name == "castD" and addrD.name == "addrD" and follow.name == "follow"
    doAssert id.name == "id" and idClone.name.startsWith("id_")
    doAssert castD.ret.addressSpace == caDevice
    let castVal = castD.body[0].retVal
    doAssert castVal.kind == eCast and castVal.castType.addressSpace == caDevice,
      "an unchanged original cross-space cast keeps its declared target"
    doAssert castVal.castOperand.getExprType().addressSpace == caThreadgroup
    doAssert sameType(castVal.getExprType(), castD.ret)
    doAssert addrD.ret.addressSpace == caDevice and addrD.ret.pElem.addressSpace == caThreadgroup
    let addrVal = addrD.body[0].retVal
    doAssert addrVal.kind == eAddr and addrVal.addrType.addressSpace == caDevice,
      "an unchanged original cross-space addr keeps its declared target"
    doAssert addrVal.addrType.pElem.addressSpace == caThreadgroup
    doAssert addrVal.addrOperand.getExprType().addressSpace == caThreadgroup
    doAssert sameType(addrVal.getExprType(), addrD.ret)
    doAssert id.ret.addressSpace == caDevice and idClone.params[0].typ.addressSpace == caThreadgroup
    let followCast = follow.body[0]
    doAssert followCast.init.kind == eCast and followCast.init.castType.addressSpace == caThreadgroup,
      "a cast over a clone-retyped operand follows the operand"
    doAssert followCast.init.castOperand.kind == eCall and
      followCast.init.castOperand.callee.name == idClone.name
    doAssert followCast.init.castOperand.callee.typ.ret.addressSpace == caThreadgroup
    doAssert followCast.declType.addressSpace == caThreadgroup
    doAssert follow.body[1].discardVal.typ.addressSpace == caThreadgroup

  block branchConditionTypes:
    let f = procD("f", @[param("p", pD)], tVoid(), @[
      whileS(neqE(sym("p", pD), nilE(pD)), @[]),
      iteS(neqE(sym("p", pD), nilE(pD)), @[], @[])])
    let k = procD("k", @[param("s", pTg)], tVoid(), @[invokeS(f, @[sym("s", pTg)])])
    let m = moduleD("cond", @[], @[f, k])
    runPass(m)
    let fc = m.procs[1]
    doAssert fc.body[0].whileCond.a.typ.addressSpace == caThreadgroup
    doAssert fc.body[0].whileCond.b.nilType.addressSpace == caThreadgroup
    doAssert fc.body[1].cond.a.typ.addressSpace == caThreadgroup

when isMainModule:
  runTest()

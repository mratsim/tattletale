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
    doAssert asName.startsWith("AS_"), "respawned struct variant gets AS_ name"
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
    doAssert body[2].declType.addressSpace == caThreadgroup
    doAssert body[3].lhs.derefOperand.typ.addressSpace == caThreadgroup
    doAssert body[3].rhs.derefOperand.typ.addressSpace == caDevice
    let pk = m.procs[1]
    doAssert pk.params[0].typ.addressSpace == caThreadgroup
    doAssert pk.ret.addressSpace == caThreadgroup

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
    doAssert mintedName.len > 0, "respawned struct variant present"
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
    doAssert "g" in arityErr and "expects" in arityErr,
      "arity mismatch refuses naming proc and expected count: " & arityErr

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

when isMainModule:
  runTest()

# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

{.experimental: "codeReordering".}
import std/[tables, sequtils, strutils]
import ../ir/cirv2_lang
import ../ir/cirv2_build
import ./pass_datatypes
import ./pass_helpers
func registerInstantiateAddressSpaceGenerics*(reg: var PassRegistry) =
  ## Registers after the target's lowering transforms, whose rewrites append call arguments by callee name.
  reg.register("instantiateAddressSpaceGenerics", pkTransform,
    "Instantiates module callees whose pointer leaves bind another address space",
    run = instantiateAddressSpaceGenericsPass)

type
  LeafBind = object
    kind: CirTypeKind
    formalSpace, actualSpace: AddressSpace
    shape: string
  InstantiateCtx = ref object
    types: seq[CirType]
    procsByName: Table[string, CirProc]
    templates: Table[string, seq[CirStmt]]
    clonesByKey, clonesByName: Table[string, CirProc]
    clonesByOrigin: Table[string, seq[CirProc]]
  BodyRewrite = object
    env: Table[string, CirType]
    binds: seq[LeafBind]
    ctx: InstantiateCtx
    fn: CirProc
    sourceName: string
    clone: bool

func typeKey(t: CirType, withSpaces, withNames: bool): string =
  if t.isNil():
    return "nil"
  case t.kind
  of ctVoid, ctBool, ctString: result = $t.kind
  of ctInt, ctUint, ctFloat, ctBf16: result = $t.kind & ":" & $t.bits
  of ctVector: result = "v" & $t.vN & "(" & typeKey(t.vElem, withSpaces, withNames) & ")"
  of ctPtr, ctAptr: result = $t.kind & (if withSpaces: ":" & $t.addressSpace else: "") & "<" & typeKey(t.pElem, withSpaces, withNames) & ">"
  of ctStruct:
    result = "struct" & (if withNames: ":" & t.name else: "") & "{" &
      t.fields.mapIt(it.name & ":" & typeKey(it.typ, withSpaces, withNames) & ",").join("") & "}"
  of ctArray: result = "arr" & $t.aN & "<" & typeKey(t.aElem, withSpaces, withNames) & ">"
  of ctSpan: result = "span" & (if withSpaces: ":" & $t.sSpace else: "") & "<" & typeKey(t.sElem, withSpaces, withNames) & ">"
  of ctProc: result = "proc(" & t.params.mapIt(typeKey(it, withSpaces, withNames)).join(",") & ")->" & typeKey(t.ret, withSpaces, withNames)
proc collectBinds(f, a: CirType, binds: var seq[LeafBind], changed: var bool) =
  case f.kind
  of ctPtr, ctAptr:
    binds.add LeafBind(kind: f.kind, formalSpace: f.addressSpace, actualSpace: a.addressSpace, shape: typeKey(f, false, false))
    changed = changed or f.addressSpace != a.addressSpace
    collectBinds(f.pElem, a.pElem, binds, changed)
  of ctStruct:
    for i in 0 ..< f.fields.len:
      collectBinds(f.fields[i].typ, a.fields[i].typ, binds, changed)
  of ctArray: collectBinds(f.aElem, a.aElem, binds, changed)
  else: discard
proc bindLeaves(formal, actual: CirType, binds: var seq[LeafBind], changed: var bool): bool =
  if typeKey(formal, false, false) != typeKey(actual, false, false):
    return false
  collectBinds(formal, actual, binds, changed)
  true
proc internStruct(ctx: InstantiateCtx, fields: seq[CirField]): CirType =
  let cand = CirType(kind: ctStruct, fields: fields)
  cand.name = "AS_" & base58Short(typeIdentityHash(typeKey(cand, true, false)))
  for registered in ctx.types:
    if structuralEqual(registered, cand):
      return registered
    if registered.kind == ctStruct and registered.name == cand.name:
      raiseAssert("struct name '" & cand.name & "' collides with another structure")
  ctx.types.add cand
  cand
proc respaceType(t: CirType, binds: seq[LeafBind], ctx: InstantiateCtx, owner: string): CirType =
  case t.kind
  of ctVoid, ctBool, ctString, ctInt, ctUint, ctFloat, ctBf16, ctVector, ctSpan, ctProc: return t
  of ctPtr, ctAptr:
    var space = t.addressSpace
    var seen = false
    let shape = typeKey(t, false, false)
    for b in binds:
      if b.kind == t.kind and b.formalSpace == t.addressSpace and b.shape == shape:
        if seen and b.actualSpace != space:
          raiseAssert("ambiguous address-space leaf for '" & owner & "' shape " & shape)
        seen = true
        space = b.actualSpace
    let elem = respaceType(t.pElem, binds, ctx, owner)
    result = if t.kind == ctPtr: tPtr(space, elem) else: tAptr(space, elem)
  of ctArray: result = tArray(t.aN, respaceType(t.aElem, binds, ctx, owner))
  of ctStruct: result = internStruct(ctx, t.fields.mapIt(fld(it.name, respaceType(it.typ, binds, ctx, owner))))
proc typeSpace(t: CirType): tuple[found: bool, space: AddressSpace] =
  if t != nil and t.kind in {ctPtr, ctAptr}:
    return (true, t.addressSpace)
  (false, caDevice)

proc exprSpace(e: CirExpr): tuple[found: bool, space: AddressSpace] =
  if e.isNil():
    return (false, caDevice)
  case e.kind
  of eSym: return typeSpace(e.typ)
  of eDeref: return exprSpace(e.derefOperand)
  of eAt, ePat: return exprSpace(if e.kind == eAt: e.atBase else: e.patBase)
  of eDot:
    let ts = typeSpace(e.getExprType())
    return (if ts.found: ts else: exprSpace(e.dotBase))
  of eCast, eConv:
    let ts = typeSpace(e.castType)
    return (if ts.found: ts else: exprSpace(e.castOperand))
  of eAddr: return typeSpace(e.addrType)
  of eAdd, eSub, eMul, eDiv, eMod, eShl, eShr, eBitAnd, eBitOr, eBitXor:
    let ls = exprSpace(e.left)
    return (if ls.found: ls else: exprSpace(e.right))
  of eStmts: return exprSpace(e.valueExpr)
  else: discard
  (false, caDevice)
proc resp(r: var BodyRewrite, t: CirType): CirType =
  if not r.clone or t.isNil():
    return t
  respaceType(t, r.binds, r.ctx, r.fn.name)
proc respaceTarget(t: CirType, operand: CirExpr, r: var BodyRewrite): CirType =
  if r.clone and t != nil and t.kind in {ctPtr, ctAptr}:
    let sp = exprSpace(operand)
    return (if sp.found: t.withAddressSpace(sp.space) else: t)
  t
proc pickFieldType(e: CirExpr, f: CirField, r: var BodyRewrite): CirType =
  for kvf in e.kvFields:
    let vt = kvf.value.getExprType()
    if kvf.name == f.name and vt != nil and typeKey(vt, false, false) == typeKey(f.typ, false, false):
      return vt
  r.resp(f.typ)
proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool)
proc rewriteCall(callee: CirExpr, args: seq[CirExpr], ctx: InstantiateCtx, validate: bool, owner: string, sourceName: string) =
  if callee.kind != eSym:
    return
  let calleeProc = ctx.procsByName.getOrDefault(callee.name)
  if calleeProc.isNil():
    return
  if args.len != calleeProc.params.len:
    raiseAssert("call '" & callee.name & "' passes " & $args.len & " arguments, expects " & $calleeProc.params.len)
  var binds: seq[LeafBind]
  var changed = false
  var allSame = true
  for i in 0 ..< calleeProc.params.len:
    let formal = calleeProc.params[i].typ
    let argT = args[i].getExprType()
    if not bindLeaves(formal, argT, binds, changed):
      raiseAssert("call '" & callee.name & "' formal " & $i & " shape " & typeKey(formal, false, false) & " mismatch " & typeKey(argT, false, false))
    allSame = allSame and sameType(formal, argT)
  if not changed and allSame:
    return
  let key = callee.name & (if args.len > 0: "\x1f" & args.mapIt(typeKey(it.getExprType(), true, true)).join("\x1f") else: "")
  var target = ctx.clonesByKey.getOrDefault(key)
  if target.isNil():
    # TODO: We instantiate a new address-space qualified function here,
    # it may be that the original base function is actually never referenced in the codebase,
    # yet is still generated while it could be dead code eliminated.
    let name = callee.name & "_" & base58Short(typeIdentityHash(key))
    if ctx.procsByName.hasKey(name) or ctx.clonesByName.hasKey(name):
      raiseAssert("clone name '" & name & "' collides with an existing proc")
    var params = calleeProc.params
    for i in 0 ..< params.len:
      params[i].typ = args[i].getExprType()
    let ret = respaceType(calleeProc.ret, binds, ctx, calleeProc.name)
    target = CirProc(name: name, params: params, ret: ret, isGlobalFn: calleeProc.isGlobalFn, inline: calleeProc.inline, exportName: calleeProc.exportName, workgroup: calleeProc.workgroup)
    ctx.clonesByKey[key] = target
    ctx.clonesByName[name] = target
    ctx.clonesByOrigin.mgetOrPut(calleeProc.name, @[]).add target
    var body = cloneStmts(ctx.templates[calleeProc.name])
    rewriteStmts(body, target, binds, ctx, calleeProc.name, true)
    target.body = body
  callee.name = target.name
  callee.typ = freshProcType(target.params.mapIt(it.typ), target.ret)
  if validate:
    for i in 0 ..< args.len:
      if not sameType(args[i].getExprType(), target.params[i].typ):
        raiseAssert("call to clone '" & target.name & "' from '" & sourceName & "' arg " & $i & " mismatches formal")

proc rewriteExpr(e: CirExpr, r: var BodyRewrite) =
  if e.isNil():
    return
  case e.kind
  of eSym: e.typ = (if r.clone and r.env.hasKey(e.name): r.env[e.name] else: e.typ)
  of eAdd, eSub, eMul, eDiv, eMod, eShl, eShr, eBitAnd, eBitOr, eBitXor:
    rewriteExpr(e.left, r)
    rewriteExpr(e.right, r)
    e.opType = (if r.clone and e.left.getExprType() != nil: e.left.getExprType() else: e.opType)
  of eEq, eNeq, eLt, eLe:
    rewriteExpr(e.a, r)
    rewriteExpr(e.b, r)
    e.cmpType = r.resp(e.cmpType)
  of eNeg:
    rewriteExpr(e.unOperand, r)
    e.unType = r.resp(e.unType)
  of eTernary:
    rewriteExpr(e.cond, r)
    rewriteExpr(e.thenE, r)
    rewriteExpr(e.elseE, r)
    e.ternType = r.resp(e.ternType)
  of eCast, eConv:
    rewriteExpr(e.castOperand, r)
    e.castType = respaceTarget(e.castType, e.castOperand, r)
  of eAddr:
    rewriteExpr(e.addrOperand, r)
    e.addrType = respaceTarget(e.addrType, e.addrOperand, r)
  of eSizeof: e.ofType = r.resp(e.ofType)
  of eOconstr:
    for i in 0 ..< e.kvFields.len:
      rewriteExpr(e.kvFields[i].value, r)
    if r.clone and e.ocType.kind == ctStruct:
      e.ocType = internStruct(r.ctx, e.ocType.fields.mapIt(fld(it.name, pickFieldType(e, it, r))))
  of eAconstr:
    for i in 0 ..< e.elems.len:
      rewriteExpr(e.elems[i], r)
    let firstT = if e.elems.len > 0: e.elems[0].getExprType() else: nil
    if r.clone:
      e.acType = (if firstT != nil and e.acType.kind == ctArray and typeKey(firstT, false, false) == typeKey(e.acType.aElem, false, false): tArray(e.acType.aN, firstT) else: r.resp(e.acType))
  of eNil: e.nilType = r.resp(e.nilType)
  of eCall:
    for i in 0 ..< e.args.len:
      rewriteExpr(e.args[i], r)
    rewriteCall(e.callee, e.args, r.ctx, r.clone, r.fn.name, r.sourceName)
  else:
    for ch in e.getExprChildren():
      rewriteExpr(ch, r)
proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool) =
  var r = BodyRewrite(binds: binds, ctx: ctx, fn: fn, sourceName: sourceName, clone: isClone)
  if isClone:
    for p in fn.params:
      r.env[p.name] = p.typ
  body.walkStmts(proc(s: CirStmt) =
    case s.kind
    of sVar:
      rewriteExpr(s.init, r)
      if isClone:
        if s.init != nil:
          let it = s.init.getExprType()
          s.declType = (if it != nil and typeKey(it, false, false) == typeKey(s.declType, false, false): it else: r.resp(s.declType))
        elif s.name == "result":
          s.declType = fn.ret
        r.env[s.name] = s.declType
    of sAsgn:
      rewriteExpr(s.lhs, r)
      rewriteExpr(s.rhs, r)
    of sIte: rewriteExpr(s.cond, r)
    of sWhile: rewriteExpr(s.whileCond, r)
    of sRet:
      rewriteExpr(s.retVal, r)
      if isClone and s.retVal != nil and not sameType(s.retVal.getExprType(), fn.ret):
        raiseAssert("clone '" & fn.name & "' from '" & sourceName & "' returns " & typeKey(s.retVal.getExprType(), true, true) & " expected " & typeKey(fn.ret, true, true))
    of sDiscard: rewriteExpr(s.discardVal, r)
    of sCall:
      for i in 0 ..< s.callArgs.len:
        rewriteExpr(s.callArgs[i], r)
      rewriteCall(s.callCallee, s.callArgs, ctx, isClone, fn.name, sourceName)
    of sAsm:
      for i in 0 ..< s.asmOperands.len:
        rewriteExpr(s.asmOperands[i], r)
    of sEmit:
      for i in 0 ..< s.emitOperands.len:
        rewriteExpr(s.emitOperands[i], r)
  , nil)
proc instantiateAddressSpaceGenericsPass(m: CirModule) =
  var ctx = InstantiateCtx(types: m.types)
  let originals = m.procs
  for fn in originals:
    ctx.procsByName[fn.name] = fn
    ctx.templates[fn.name] = cloneStmts(fn.body)
  for fn in originals:
    rewriteStmts(fn.body, fn, @[], ctx, fn.name, false)
  var placed: seq[CirProc]
  for fn in originals:
    placed.add fn
    placed.add ctx.clonesByOrigin.getOrDefault(fn.name)
  m.procs = placed
  m.types = ctx.types

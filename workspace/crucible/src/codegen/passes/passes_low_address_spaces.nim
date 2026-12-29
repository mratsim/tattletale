# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

{.experimental: "codeReordering".}
import std/[sets, tables, sequtils, strutils]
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
    ## Per-pass clone state.
    ## - `templates` contains pristine pre-rewrite bodies
    ## - `clonesByKey` maps callee and arg types to clones
    ## - `clonesByName` checks collisions and `clonesByOrigin` groups clones for placement
    ## - `globalSpaces` maps program-scope declarations to their address space
    types: seq[CirType]
    procsByName: Table[string, CirProc]
    templates: Table[string, seq[CirStmt]]
    clonesByKey, clonesByName: Table[string, CirProc]
    clonesByOrigin: Table[string, seq[CirProc]]
    globalSpaces: Table[string, AddressSpace]
  BodyRewrite = object
    env: Table[string, CirType]
    vars: Table[string, CirStmt]
    renames: Table[string, string]
    declBlock: Table[string, int]
    touched: HashSet[string]
    binder: TempBinder
    nextBlock: int
    binds: seq[LeafBind]
    ctx: InstantiateCtx
    fn: CirProc
    sourceName: string
    clone: bool

func typeKey(t: CirType, withSpaces, withNames: bool): string =
  ## Serializes types. Struct fields always appear, spaces appear under `withSpaces`, and struct names appear under `withNames`.
  ## Shape equality compares `typeKey(a, false, false)` with `typeKey(b, false, false)`.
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
  for registered in ctx.types:
    if registered.kind == ctStruct and registered.name == cand.name:
      raiseAssert("struct name '" & cand.name & "' collides with another structure")
  ctx.types.add cand
  cand

proc keepOrIntern(ctx: InstantiateCtx, orig: CirType, fields: seq[CirField]): CirType =
  result = if fields.zip(orig.fields).allIt(sameType(it[0].typ, it[1].typ)): orig else: internStruct(ctx, fields)

proc respaceType(t: CirType, binds: seq[LeafBind], ctx: InstantiateCtx, owner: string, strict: bool): CirType =
  case t.kind
  of ctVoid, ctBool, ctString, ctInt, ctUint, ctFloat, ctBf16, ctVector, ctSpan, ctProc: return t
  of ctPtr, ctAptr:
    var space = t.addressSpace
    var seen = false
    let shape = typeKey(t, false, false)
    for b in binds:
      if b.kind == t.kind and b.formalSpace == t.addressSpace and b.shape == shape:
        if seen and b.actualSpace != space:
          if strict:
            raiseAssert("ambiguous address-space leaf for '" & owner & "' shape " & shape)
          return t
        seen = true
        space = b.actualSpace
    let elem = respaceType(t.pElem, binds, ctx, owner, strict)
    result = if t.kind == ctPtr: tPtr(space, elem) else: tAptr(space, elem)
  of ctArray: result = tArray(t.aN, respaceType(t.aElem, binds, ctx, owner, strict))
  of ctStruct: result = keepOrIntern(ctx, t, t.fields.mapIt(fld(it.name, respaceType(it.typ, binds, ctx, owner, strict))))

proc typeSpace(t: CirType): tuple[found: bool, space: AddressSpace] =
  ## Returns the pointer leaf's address space. `space` is a `caDevice` placeholder when `found` is false.
  if t != nil and t.kind in {ctPtr, ctAptr}:
    return (true, t.addressSpace)
  (false, caDevice)

proc exprSpace(e: CirExpr): tuple[found: bool, space: AddressSpace] =
  ## Returns the pointer-leaf space in the access chain. `space` is a `caDevice` placeholder when `found` is false.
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
    let ts = typeSpace(e.getExprType())
    return (if ts.found: ts else: exprSpace(e.castOperand))
  of eAddr: return typeSpace(e.addrType)
  of eAdd, eSub, eMul, eDiv, eMod, eShl, eShr, eBitAnd, eBitOr, eBitXor:
    let ls = exprSpace(e.left)
    return (if ls.found: ls else: exprSpace(e.right))
  of eCall, eNil, eTernary: return typeSpace(e.getExprType())
  of eStmts: return exprSpace(e.valueExpr)
  else: discard
  (false, caDevice)

proc storageSpace(r: var BodyRewrite, e: CirExpr): tuple[found: bool, space: AddressSpace] =
  ## Returns the address space of the storage an lvalue operand references.
  ## A local or parameter references its declaration storage.
  ## A dereference or element read references the memory its pointer base addresses.
  if e.isNil():
    return (false, caDevice)
  case e.kind
  of eSym:
    if r.vars.hasKey(e.name):
      return (true, r.vars[e.name].addressSpace)
    if r.ctx.globalSpaces.hasKey(e.name):
      return (true, r.ctx.globalSpaces[e.name])
    return (true, caThread)
  of eDot: return storageSpace(r, e.dotBase)
  of eDeref:
    let ts = typeSpace(e.derefOperand.getExprType())
    return (if ts.found: ts else: exprSpace(e.derefOperand))
  of eAt, ePat:
    let base = if e.kind == eAt: e.atBase else: e.patBase
    let bt = base.getExprType()
    if bt != nil and bt.kind in {ctPtr, ctAptr}:
      return (true, bt.addressSpace)
    return storageSpace(r, base)
  else: return exprSpace(e)

proc respace(r: var BodyRewrite, t: CirType): CirType =
  if t.isNil():
    return t
  respaceType(t, r.binds, r.ctx, r.fn.name, false)

proc reconcileStored(r: var BodyRewrite, current, derived: CirType): CirType =
  if derived != nil and typeKey(derived, false, false) == typeKey(current, false, false):
    return derived
  r.respace(current)

proc rewriteExpr(e: CirExpr, r: var BodyRewrite)

proc rewriteChildren(e: CirExpr, r: var BodyRewrite) =
  for ch in e.getExprChildren():
    rewriteExpr(ch, r)

proc rewriteStmtsList(body: var seq[CirStmt], r: var BodyRewrite, blockId: int)

proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool)

proc respaceTarget(r: var BodyRewrite, t: CirType, operand: CirExpr, isAddr: bool): CirType =
  let before = operand.getExprType()
  rewriteExpr(operand, r)
  let after = operand.getExprType()
  if t != nil and t.kind in {ctPtr, ctAptr} and (r.clone or (before != nil and after != nil and not sameType(before, after))):
    if isAddr:
      var result = t
      if after != nil:
        result = if t.kind == ctPtr: tPtr(t.addressSpace, after) else: tAptr(t.addressSpace, after)
      let outer = storageSpace(r, operand)
      if outer.found:
        result = result.withAddressSpace(outer.space)
      return result
    let sp = exprSpace(operand)
    return (if sp.found: t.withAddressSpace(sp.space) else: t)
  t

proc pickFieldType(e: CirExpr, f: CirField, r: var BodyRewrite): CirType =
  let matched = e.kvFields.filterIt(it.name == f.name).mapIt(it.value.getExprType()).filterIt(it != nil and typeKey(it, false, false) == typeKey(f.typ, false, false))
  result = if matched.len > 0: matched[0] else: r.respace(f.typ)

proc rewriteCall(callee: CirExpr, args: seq[CirExpr], ctx: InstantiateCtx, validate: bool, sourceName: string) =
  if callee.kind != eSym or callee.builtin:
    return
  let calleeProc = ctx.procsByName.getOrDefault(callee.name)
  if calleeProc.isNil():
    return
  if args.len != calleeProc.params.len:
    let idx = min(args.len, calleeProc.params.len)
    raiseAssert("call '" & callee.name & "' passes " & $args.len & " arguments, expects " & $calleeProc.params.len & " at formal " & $idx & " shapes " & (if idx < calleeProc.params.len: typeKey(calleeProc.params[idx].typ, false, false) else: "none") & " / " & (if idx < args.len: typeKey(args[idx].getExprType(), false, false) else: "none"))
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
    var params: seq[CirParam] = @[]
    for p in calleeProc.params:
      params.add CirParam(name: p.name, typ: p.typ, varParam: p.varParam, passByRef: p.passByRef)
    for i in 0 ..< params.len:
      params[i].typ = args[i].getExprType()
    let ret = respaceType(calleeProc.ret, binds, ctx, calleeProc.name, true)
    target = CirProc(name: name, params: params, ret: ret, isGlobalFn: calleeProc.isGlobalFn, inline: calleeProc.inline, exportName: calleeProc.exportName, workgroup: calleeProc.workgroup)
    ctx.clonesByKey[key] = target
    ctx.clonesByName[name] = target
    ctx.clonesByOrigin.mgetOrPut(calleeProc.name, @[]).add target
    var body = cloneStmts(ctx.templates[calleeProc.name])
    target.body = body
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
  of eSym:
    if r.renames.hasKey(e.name):
      let orig = e.name
      let active = r.renames[orig]
      e.name = active
      r.touched.incl(orig)
      e.typ = (if r.env.hasKey(active): r.env[active] else: e.typ)
    else:
      r.touched.incl(e.name)
      e.typ = (if r.env.hasKey(e.name): r.env[e.name] else: e.typ)
  of eAdd, eSub, eMul, eDiv, eMod, eShl, eShr, eBitAnd, eBitOr, eBitXor:
    rewriteChildren(e, r)
    e.opType = reconcileStored(r, e.opType, e.left.getExprType())
  of eEq, eNeq, eLt, eLe:
    rewriteChildren(e, r)
    e.cmpType = reconcileStored(r, e.cmpType, e.a.getExprType())
  of eNeg:
    rewriteChildren(e, r)
    e.unType = reconcileStored(r, e.unType, e.unOperand.getExprType())
  of eTernary:
    rewriteChildren(e, r)
    e.ternType = reconcileStored(r, e.ternType, e.thenE.getExprType())
  of eCast, eConv: e.castType = respaceTarget(r, e.castType, e.castOperand, false)
  of eAddr: e.addrType = respaceTarget(r, e.addrType, e.addrOperand, true)
  of eSizeof: e.ofType = r.respace(e.ofType)
  of eOconstr:
    rewriteChildren(e, r)
    if e.ocType.kind == ctStruct:
      e.ocType = keepOrIntern(r.ctx, e.ocType, e.ocType.fields.mapIt(fld(it.name, pickFieldType(e, it, r))))
  of eAconstr:
    rewriteChildren(e, r)
    let firstT = if e.elems.len > 0: e.elems[0].getExprType() else: nil
    e.acType = (if firstT != nil and e.acType.kind == ctArray and typeKey(firstT, false, false) == typeKey(e.acType.aElem, false, false): tArray(e.acType.aN, firstT) else: r.respace(e.acType))
  of eNil: e.nilType = r.respace(e.nilType)
  of eCall:
    for i in 0 ..< e.args.len:
      rewriteExpr(e.args[i], r)
    rewriteCall(e.callee, e.args, r.ctx, r.clone, r.sourceName)
  of eStmts:
    r.nextBlock.inc
    rewriteStmtsList(e.stmts, r, r.nextBlock)
    rewriteExpr(e.valueExpr, r)
  else: rewriteChildren(e, r)

proc rewriteAsgn(s: CirStmt, r: var BodyRewrite, blockId: int, outSeq: var seq[CirStmt]) =
  if s.lhs.kind != eSym:
    rewriteExpr(s.lhs, r)
    rewriteExpr(s.rhs, r)
    outSeq.add s
    return
  let origName = s.lhs.name
  rewriteExpr(s.rhs, r)
  let rhsT = s.rhs.getExprType()
  let active = r.renames.getOrDefault(origName, origName)
  let curT = if r.env.hasKey(active): r.env[active] else: nil
  if rhsT != nil and curT != nil and r.vars.hasKey(active) and
      typeKey(rhsT, false, false) == typeKey(curT, false, false):
    if sameType(rhsT, curT):
      rewriteExpr(s.lhs, r)
      s.lhs.typ = rhsT
      r.touched.incl(origName)
      outSeq.add s
      return
    let decl = r.vars.getOrDefault(active)
    let canRetype = active == origName and decl != nil and decl.init == nil and
      r.declBlock.getOrDefault(active, -1) == blockId and origName notin r.touched
    if canRetype:
      r.env[active] = rhsT
      decl.declType = rhsT
      rewriteExpr(s.lhs, r)
      s.lhs.typ = rhsT
      r.touched.incl(origName)
      outSeq.add s
      return
    let fresh = r.binder.claimTempName(origName)
    let space = if decl != nil: decl.addressSpace else: caThread
    let newVar = varD(fresh, rhsT, s.rhs, space)
    r.env[fresh] = rhsT
    r.vars[fresh] = newVar
    r.declBlock[fresh] = blockId
    r.touched.incl(fresh)
    r.touched.incl(origName)
    r.renames[origName] = fresh
    outSeq.add newVar
    return
  rewriteExpr(s.lhs, r)
  outSeq.add s

proc rewriteStmtsList(body: var seq[CirStmt], r: var BodyRewrite, blockId: int) =
  let outerRenames = r.renames
  r.renames = initTable[string, string]()
  for k, v in outerRenames:
    r.renames[k] = v
  var outSeq: seq[CirStmt]
  for s in body:
    case s.kind
    of sVar:
      rewriteExpr(s.init, r)
      if s.init != nil:
        s.declType = reconcileStored(r, s.declType, s.init.getExprType())
        r.touched.incl(s.name)
      elif s.name == "result":
        s.declType = r.fn.ret
        r.touched.incl(s.name)
      r.env[s.name] = s.declType
      r.vars[s.name] = s
      r.declBlock[s.name] = blockId
      outSeq.add s
    of sAsgn:
      rewriteAsgn(s, r, blockId, outSeq)
    of sIte:
      rewriteExpr(s.cond, r)
      r.nextBlock.inc
      rewriteStmtsList(s.thenBody, r, r.nextBlock)
      r.nextBlock.inc
      rewriteStmtsList(s.elseBody, r, r.nextBlock)
      outSeq.add s
    of sWhile:
      rewriteExpr(s.whileCond, r)
      r.nextBlock.inc
      rewriteStmtsList(s.whileBody, r, r.nextBlock)
      outSeq.add s
    of sRet:
      rewriteExpr(s.retVal, r)
      let rt = if s.retVal != nil: s.retVal.getExprType() else: nil
      if r.clone and (s.retVal != nil or r.fn.ret.kind != ctVoid) and not sameType(rt, r.fn.ret):
        raiseAssert("clone '" & r.fn.name & "' from '" & r.sourceName & "' returns " & typeKey(rt, true, true) & " expected " & typeKey(r.fn.ret, true, true))
      outSeq.add s
    of sDiscard:
      rewriteExpr(s.discardVal, r)
      outSeq.add s
    of sCall:
      for i in 0 ..< s.callArgs.len:
        rewriteExpr(s.callArgs[i], r)
      rewriteCall(s.callCallee, s.callArgs, r.ctx, r.clone, r.sourceName)
      outSeq.add s
    of sAsm:
      for i in 0 ..< s.asmOperands.len:
        rewriteExpr(s.asmOperands[i], r)
      outSeq.add s
    of sEmit:
      for i in 0 ..< s.emitOperands.len:
        rewriteExpr(s.emitOperands[i], r)
      outSeq.add s
  body = outSeq
  r.renames = outerRenames

proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool) =
  var r = BodyRewrite(binds: binds, ctx: ctx, fn: fn, sourceName: sourceName, clone: isClone, binder: tempBinderFor(fn))
  for p in fn.params:
    r.env[p.name] = p.typ
  rewriteStmtsList(body, r, 1)

proc instantiateAddressSpaceGenericsPass(m: CirModule) =
  ## Specializes module callees whose pointer leaves bind another address space. Emits originals in input order, clones after their origin.
  var ctx = InstantiateCtx(types: m.types)
  let originals = m.procs
  for g in m.globals:
    if g.kind == sVar:
      ctx.globalSpaces[g.name] = g.addressSpace
  for fn in originals:
    ctx.procsByName[fn.name] = fn
    ctx.templates[fn.name] = cloneStmts(fn.body)
  for fn in originals:
    var body = cloneStmts(fn.body)
    rewriteStmts(body, fn, @[], ctx, fn.name, false)
    fn.body = body
  var placed: seq[CirProc]
  # Each clone is emitted directly after its origin. Input order is preserved.
  for fn in originals:
    placed.add fn
    placed.add ctx.clonesByOrigin.getOrDefault(fn.name)
  m.procs = placed
  m.types = ctx.types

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
    ## One formal pointer leaf bound to the actual space at a call site.
    ## `rootShape` and `path` locate the leaf occurrence in the formal type.
    path: string
    kind: CirTypeKind
    formalSpace, actualSpace: AddressSpace
    shape: string
    rootShape: string
  AggStepKind = enum
    asField
    asArrayElem
  AggStep = object
    kind: AggStepKind
    fieldName: string
  InstantiateCtx = ref object
    ## Per-pass clone state.
    ## - `templates` contains pristine pre-rewrite bodies
    ## - `clonesByKey` maps callee and arg types to clones
    ## - `clonesByName` checks collisions and `clonesByOrigin` groups clones for placement
    ## - `inProgress` names clones whose first body rewrite is inferring the return type
    types: seq[CirType]
    procsByName: Table[string, CirProc]
    templates: Table[string, seq[CirStmt]]
    clonesByKey, clonesByName: Table[string, CirProc]
    clonesByOrigin: Table[string, seq[CirProc]]
    inProgress: HashSet[string]
  BodyRewrite = object
    env: Table[string, CirType]
    vars: Table[string, CirStmt]
    renames: Table[string, string]
    declBlock: Table[string, int]
    touched: HashSet[string]
    addressTaken: HashSet[string]
    binder: TempBinder
    nextBlock: int
    binds: seq[LeafBind]
    ctx: InstantiateCtx
    fn: CirProc
    sourceName: string
    clone: bool
    inferRet: bool
    observedReturns: seq[CirType]
    provisionalVars: HashSet[string]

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

proc collectBinds(f, a: CirType, path, rootShape: string, binds: var seq[LeafBind], changed: var bool) =
  case f.kind
  of ctPtr, ctAptr:
    binds.add LeafBind(path: path, kind: f.kind,
      formalSpace: f.addressSpace, actualSpace: a.addressSpace,
      shape: typeKey(f, false, false), rootShape: rootShape)
    changed = changed or f.addressSpace != a.addressSpace
    collectBinds(f.pElem, a.pElem, path & "*", rootShape, binds, changed)
  of ctStruct:
    for i in 0 ..< f.fields.len:
      collectBinds(f.fields[i].typ, a.fields[i].typ, path & "." & f.fields[i].name, rootShape, binds, changed)
  of ctArray: collectBinds(f.aElem, a.aElem, path & "[]", rootShape, binds, changed)
  else: discard

proc bindLeaves(formal, actual: CirType, binds: var seq[LeafBind], changed: var bool): bool =
  if typeKey(formal, false, false) != typeKey(actual, false, false):
    return false
  collectBinds(formal, actual, "", typeKey(formal, false, false), binds, changed)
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

proc matchSpace(t: CirType, path, rootShape: string, binds: seq[LeafBind]): tuple[found, conflict: bool, space: AddressSpace] =
  var found = false
  var conflict = false
  var space = t.addressSpace
  for b in binds:
    if b.rootShape == rootShape and b.path == path and
        b.kind == t.kind and b.formalSpace == t.addressSpace:
      if found and b.actualSpace != space:
        conflict = true
      found = true
      space = b.actualSpace
  if found:
    return (true, conflict, space)
  let shape = typeKey(t, false, false)
  for b in binds:
    if b.kind == t.kind and b.formalSpace == t.addressSpace and b.shape == shape:
      if found and b.actualSpace != space:
        conflict = true
      found = true
      space = b.actualSpace
  (found, conflict, space)

proc respaceType(t: CirType, binds: seq[LeafBind], ctx: InstantiateCtx, path, rootShape: string): CirType =
  case t.kind
  of ctVoid, ctBool, ctString, ctInt, ctUint, ctFloat, ctBf16, ctVector, ctSpan, ctProc: return t
  of ctPtr, ctAptr:
    var space = t.addressSpace
    let m = matchSpace(t, path, rootShape, binds)
    if m.found and not m.conflict:
      space = m.space
    let elem = respaceType(t.pElem, binds, ctx, path & "*", rootShape)
    result = if t.kind == ctPtr: tPtr(space, elem) else: tAptr(space, elem)
  of ctArray: result = tArray(t.aN, respaceType(t.aElem, binds, ctx, path & "[]", rootShape))
  of ctStruct:
    result = keepOrIntern(ctx, t, t.fields.mapIt(fld(it.name, respaceType(it.typ, binds, ctx, path & "." & it.name, rootShape))))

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
    let ts = typeSpace(e.castType)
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
  ## Locals and parameters reference thread-local storage.
  ## A dereference or element read references the memory its pointer base addresses.
  if e.isNil():
    return (false, caDevice)
  case e.kind
  of eSym:
    if r.vars.hasKey(e.name):
      return (true, r.vars[e.name].addressSpace)
    if r.env.hasKey(e.name):
      return (true, caThread)
    return (false, caDevice)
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
  respaceType(t, r.binds, r.ctx, "", typeKey(t, false, false))

proc reconcileStored(r: var BodyRewrite, current, derived: CirType): CirType =
  if derived != nil and typeKey(derived, false, false) == typeKey(current, false, false):
    return derived
  r.respace(current)

proc rewriteExpr(e: CirExpr, r: var BodyRewrite)

proc rewriteChildren(e: CirExpr, r: var BodyRewrite) =
  for ch in e.getExprChildren():
    rewriteExpr(ch, r)

proc rewriteStmtsList(body: var seq[CirStmt], r: var BodyRewrite, blockId: int)

proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool, inferRet: bool): seq[CirType]

proc physicalParamType(body: seq[CirStmt], p: CirParam): CirType =
  # lowerByrefParams renames an OpenCL passByRef struct formal to a pointer symbol in the body while CirParam.typ contains the value struct.
  # Seed the rewrite environment with the body symbol type.
  if not p.passByRef:
    return p.typ
  var physical: CirType = nil
  body.walkStmts(nil, proc(e: CirExpr) =
    if physical.isNil() and e.kind == eSym and e.name == p.name and
        e.typ != nil and e.typ.kind in {ctPtr, ctAptr}:
      physical = e.typ
  )
  result = if physical.isNil(): p.typ else: physical

proc addressTakenTarget(r: var BodyRewrite, operand: CirExpr): string =
  ## Returns the active name of the local whose storage slot `operand` addresses.
  ## A pointer base reaches its pointee, not the local's slot.
  if operand.isNil():
    return ""
  case operand.kind
  of eSym:
    let active = r.renames.getOrDefault(operand.name, operand.name)
    if r.vars.hasKey(active):
      return active
    ""
  of eDot:
    addressTakenTarget(r, operand.dotBase)
  of eAt, ePat:
    let base = if operand.kind == eAt: operand.atBase else: operand.patBase
    let bt = if base != nil: base.getExprType() else: nil
    if bt != nil and bt.kind == ctArray:
      addressTakenTarget(r, base)
    else:
      ""
  else: ""

proc respaceTarget(r: var BodyRewrite, t: CirType, operand: CirExpr, isAddr: bool): CirType =
  let before = operand.getExprType()
  rewriteExpr(operand, r)
  let after = operand.getExprType()
  if isAddr:
    let taken = addressTakenTarget(r, operand)
    if taken.len > 0:
      r.addressTaken.incl(taken)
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

proc retypeAtPath(ctx: InstantiateCtx, t: CirType, steps: seq[AggStep], idx: int, newLeaf: CirType): CirType =
  if idx == steps.len:
    return newLeaf
  if t.isNil():
    return t
  let step = steps[idx]
  case t.kind
  of ctStruct:
    if step.kind != asField:
      return t
    var fields: seq[CirField] = @[]
    var hit = false
    for f in t.fields:
      if f.name == step.fieldName:
        fields.add fld(f.name, retypeAtPath(ctx, f.typ, steps, idx + 1, newLeaf))
        hit = true
      else:
        fields.add fld(f.name, f.typ)
    if not hit:
      return t
    result = keepOrIntern(ctx, t, fields)
  of ctArray:
    if step.kind != asArrayElem:
      return t
    result = tArray(t.aN, retypeAtPath(ctx, t.aElem, steps, idx + 1, newLeaf))
  else: result = t

proc emitAggregateCopies(outSeq: var seq[CirStmt], oldBase, newBase: CirExpr, oldT, newT: CirType, steps: seq[AggStep], idx: int) =
  if oldT.kind != ctStruct or newT.kind != ctStruct:
    return
  for i in 0 ..< oldT.fields.len:
    let fOld = oldT.fields[i]
    let fNew = newT.fields[i]
    let onPath = idx < steps.len and steps[idx].kind == asField and steps[idx].fieldName == fOld.name
    if onPath:
      if idx + 1 == steps.len:
        continue
      if fOld.typ.kind == ctStruct and fNew.typ.kind == ctStruct:
        emitAggregateCopies(outSeq, dotE(oldBase, fOld.name), dotE(newBase, fNew.name), fOld.typ, fNew.typ, steps, idx + 1)
    else:
      outSeq.add asgnS(dotE(newBase, fOld.name), dotE(oldBase, fOld.name))

proc aggregatePath(r: var BodyRewrite, e: CirExpr, steps: var seq[AggStep], leafType: var CirType): bool =
  ## Resolves a storage access chain rooted at a local aggregate variable.
  ## A struct field or array element keeps the path inside the local.
  ## A pointer base leaves it.
  case e.kind
  of eSym:
    let active = r.renames.getOrDefault(e.name, e.name)
    let t = if r.env.hasKey(active): r.env[active] else: e.typ
    if not r.vars.hasKey(active):
      return false
    leafType = t
    true
  of eDot:
    if not aggregatePath(r, e.dotBase, steps, leafType):
      return false
    if leafType == nil or leafType.kind != ctStruct:
      return false
    var found: CirType = nil
    for f in leafType.fields:
      if f.name == e.fieldName:
        found = f.typ
        break
    if found == nil:
      return false
    steps.add AggStep(kind: asField, fieldName: e.fieldName)
    leafType = found
    true
  of eAt, ePat:
    let base = if e.kind == eAt: e.atBase else: e.patBase
    if not aggregatePath(r, base, steps, leafType):
      return false
    if leafType != nil and leafType.kind == ctArray:
      steps.add AggStep(kind: asArrayElem)
      leafType = leafType.aElem
      return true
    false
  else: false

proc cloneParams(calleeProc: CirProc, args: seq[CirExpr], skipped: seq[bool]): seq[CirParam] =
  result = @[]
  for i, p in calleeProc.params:
    var tp = p.typ
    if not skipped[i]:
      tp = args[i].getExprType()
    result.add CirParam(name: p.name, typ: tp, varParam: p.varParam, passByRef: p.passByRef)

proc isProvisional(e: CirExpr, r: BodyRewrite): bool =
  ## Returns true when `e` is a call to an in-progress clone, a local bound by one, or a cast of either.
  if e.isNil():
    return false
  case e.kind
  of eCall:
    e.callee != nil and e.callee.kind == eSym and e.callee.name in r.ctx.inProgress
  of eSym:
    e.name in r.provisionalVars
  of eCast, eConv:
    isProvisional(e.castOperand, r)
  else:
    false

proc finalizeCloneReturn(target, calleeProc: CirProc, observed: seq[CirType]): CirType =
  let formalShape = typeKey(calleeProc.ret, false, false)
  var unique: seq[CirType] = @[]
  for t in observed:
    if t.isNil():
      continue
    if typeKey(t, false, false) != formalShape:
      raiseAssert("clone '" & target.name & "' returns shape " & typeKey(t, false, false) & " expected " & formalShape)
    var seen = false
    for u in unique:
      if sameType(u, t):
        seen = true
        break
    if not seen:
      unique.add t
  if unique.len > 1:
    raiseAssert("clone '" & target.name & "' returns conflicting address-space types: " &
      unique.mapIt(typeKey(it, true, true)).join(" and "))
  if unique.len == 1:
    return unique[0]
  calleeProc.ret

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
  var skipped = newSeq[bool](calleeProc.params.len)
  for i in 0 ..< calleeProc.params.len:
    let formal = calleeProc.params[i].typ
    let argT = args[i].getExprType()
    if calleeProc.params[i].passByRef and
        (formal.isNil() or argT.isNil() or typeKey(formal, false, false) != typeKey(argT, false, false)):
      # OpenCL's by-ref lowering passes a pointer in place of the value formal.
      skipped[i] = true
      continue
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
    let params = cloneParams(calleeProc, args, skipped)
    target = CirProc(name: name, params: params, ret: calleeProc.ret, isGlobalFn: calleeProc.isGlobalFn, inline: calleeProc.inline, exportName: calleeProc.exportName, workgroup: calleeProc.workgroup)
    ctx.clonesByKey[key] = target
    ctx.clonesByName[name] = target
    ctx.clonesByOrigin.mgetOrPut(calleeProc.name, @[]).add target
    ctx.inProgress.incl(name)
    var body = cloneStmts(ctx.templates[calleeProc.name])
    target.body = body
    let observed = rewriteStmts(body, target, binds, ctx, calleeProc.name, true, true)
    ctx.inProgress.excl(name)
    let finalRet = finalizeCloneReturn(target, calleeProc, observed)
    target.ret = finalRet
    if not sameType(finalRet, calleeProc.ret):
      var body2 = cloneStmts(ctx.templates[calleeProc.name])
      target.body = body2
      discard rewriteStmts(body2, target, binds, ctx, calleeProc.name, true, false)
      body = body2
    target.body = body
  callee.name = target.name
  callee.typ = freshProcType(target.params.mapIt(it.typ), target.ret)
  if validate:
    for i in 0 ..< args.len:
      if skipped[i]:
        continue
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
    let rootE = exprRootSym(s.lhs)
    let rootSource = if rootE != nil: rootE.name else: ""
    let rootTouchedBefore = rootSource.len > 0 and rootSource in r.touched
    rewriteExpr(s.rhs, r)
    rewriteExpr(s.lhs, r)
    let rhsT = s.rhs.getExprType()
    var steps: seq[AggStep] = @[]
    var leafT: CirType = nil
    if rootSource.len > 0 and aggregatePath(r, s.lhs, steps, leafT):
      if leafT != nil and rhsT != nil and
          leafT.kind in {ctPtr, ctAptr} and rhsT.kind in {ctPtr, ctAptr} and
          typeKey(leafT, false, false) == typeKey(rhsT, false, false) and
          not sameType(leafT, rhsT):
        let rootActive = r.renames.getOrDefault(rootSource, rootSource)
        let curRootT = if r.env.hasKey(rootActive): r.env[rootActive] else: nil
        if curRootT != nil:
          let newRootT = retypeAtPath(r.ctx, curRootT, steps, 0, rhsT)
          if not sameType(newRootT, curRootT):
            let decl = r.vars.getOrDefault(rootActive)
            let isResultInfer = rootSource == "result" and r.inferRet
            if rootActive in r.addressTaken:
              raiseAssert("address-space reassignment of address-taken local '" & rootSource & "' is unsupported")
            let canRetype = decl != nil and rootActive == rootSource and decl.init == nil and
              (isResultInfer or not rootTouchedBefore)
            if canRetype:
              r.env[rootActive] = newRootT
              decl.declType = newRootT
              rewriteExpr(s.lhs, r)
              r.touched.incl(rootSource)
              outSeq.add s
              return
            if r.declBlock.getOrDefault(rootActive, -1) != blockId:
              if decl != nil and decl.init == nil:
                raiseAssert("conflicting address-space reassignment of '" & rootSource & "' in a nested block; assign one address space in the declaration block")
              raiseAssert("address-space reassignment of '" & rootSource & "' inside a nested block is unsupported; assign in the declaration block")
            for st in steps:
              if st.kind == asArrayElem:
                raiseAssert("address-space reassignment of an array element in '" & rootSource & "' is unsupported; an array holds one element address space")
            let fresh = r.binder.claimTempName(rootSource)
            let newVar = varD(fresh, newRootT, nil, decl.addressSpace, decl.alignment)
            outSeq.add newVar
            emitAggregateCopies(outSeq, sym(rootActive, curRootT), sym(fresh, newRootT), curRootT, newRootT, steps, 0)
            let lhsRoot = exprRootSym(s.lhs)
            lhsRoot.name = fresh
            lhsRoot.typ = newRootT
            r.env[fresh] = newRootT
            r.vars[fresh] = newVar
            r.declBlock[fresh] = blockId
            r.renames[rootSource] = fresh
            r.touched.incl(rootSource)
            outSeq.add s
            return
    outSeq.add s
    return
  let origName = s.lhs.name
  rewriteExpr(s.rhs, r)
  let rhsT = s.rhs.getExprType()
  let active = r.renames.getOrDefault(origName, origName)
  let curT = if r.env.hasKey(active): r.env[active] else: nil
  if r.inferRet and isProvisional(s.rhs, r) and r.vars.hasKey(active):
    r.provisionalVars.incl(active)
    rewriteExpr(s.lhs, r)
    r.touched.incl(origName)
    outSeq.add s
    return
  r.provisionalVars.excl(active)
  if rhsT != nil and curT != nil and r.vars.hasKey(active) and
      typeKey(rhsT, false, false) == typeKey(curT, false, false):
    if r.inferRet and origName == "result":
      r.observedReturns.add rhsT
    if sameType(rhsT, curT):
      rewriteExpr(s.lhs, r)
      s.lhs.typ = rhsT
      r.touched.incl(origName)
      outSeq.add s
      return
    let decl = r.vars[active]
    let isResultInfer = origName == "result" and r.inferRet
    if active in r.addressTaken:
      raiseAssert("address-space reassignment of address-taken local '" & origName & "' is unsupported")
    let canRetype = active == origName and decl.init == nil and
      (isResultInfer or origName notin r.touched)
    if canRetype:
      r.env[active] = rhsT
      decl.declType = rhsT
      rewriteExpr(s.lhs, r)
      s.lhs.typ = rhsT
      r.touched.incl(origName)
      outSeq.add s
      return
    if r.declBlock.getOrDefault(active, -1) != blockId:
      if decl.init == nil:
        raiseAssert("conflicting address-space reassignment of '" & origName & "' in a nested block; assign one address space in the declaration block")
      raiseAssert("address-space reassignment of '" & origName & "' inside a nested block is unsupported; assign in the declaration block")
    let fresh = r.binder.claimTempName(origName)
    let newVar = varD(fresh, rhsT, s.rhs, decl.addressSpace, decl.alignment)
    r.env[fresh] = rhsT
    r.vars[fresh] = newVar
    r.declBlock[fresh] = blockId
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
        if r.inferRet and isProvisional(s.init, r):
          r.provisionalVars.incl(s.name)
        r.touched.incl(s.name)
      elif s.name == "result":
        s.declType = r.fn.ret
        r.touched.incl(s.name)
      else:
        s.declType = r.respace(s.declType)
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
      if r.inferRet:
        if rt != nil and not isProvisional(s.retVal, r):
          r.observedReturns.add rt
      elif r.clone and (s.retVal != nil or r.fn.ret.kind != ctVoid) and not sameType(rt, r.fn.ret):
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

proc rewriteStmts(body: var seq[CirStmt], fn: CirProc, binds: seq[LeafBind], ctx: InstantiateCtx, sourceName: string, isClone: bool, inferRet: bool): seq[CirType] =
  var r = BodyRewrite(binds: binds, ctx: ctx, fn: fn, sourceName: sourceName, clone: isClone, inferRet: inferRet, binder: tempBinderFor(fn), nextBlock: 1)
  for p in fn.params:
    r.env[p.name] = physicalParamType(body, p)
  rewriteStmtsList(body, r, 1)
  r.observedReturns

proc instantiateAddressSpaceGenericsPass(m: CirModule) =
  ## Specializes module callees whose pointer leaves bind another address space. Emits originals in input order, clones after their origin.
  var ctx = InstantiateCtx(types: m.types)
  let originals = m.procs
  for fn in originals:
    ctx.procsByName[fn.name] = fn
    ctx.templates[fn.name] = cloneStmts(fn.body)
  for fn in originals:
    var body = cloneStmts(fn.body)
    discard rewriteStmts(body, fn, @[], ctx, fn.name, false, false)
    fn.body = body
  var placed: seq[CirProc]
  # Each clone is emitted directly after its origin. Input order is preserved.
  for fn in originals:
    placed.add fn
    placed.add ctx.clonesByOrigin.getOrDefault(fn.name)
  m.procs = placed
  m.types = ctx.types

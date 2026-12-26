# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipelined header and section parsing.

import std/[macros, strutils, sets]
import workspace/macroutils

const PipelineExample = """
pipelined(slot, k in lo ..< hi, stages = S):
  prologue:
    # once per task, slot and k are not in scope
  fetch:
    # slot = write stage, k = iteration being fetched
  loop:
    # slot = read stage, k = iteration being consumed
  epilogue:
    # once per task, slot and k are not in scope

  # optional per-section bindings:
  #   fetch(slot = s, k = i):
  #   loop(k = j):
"""

proc failPipeline*(msg: string, node: NimNode) {.compileTime.} =
  echo PipelineExample
  error("pipelined: " & msg, node)

type
  ParsedHeader* = object
    slotName*, kName*: string
    slotNode*, kNode*, lo*, hi*: NimNode

  ParsedSections* = object
    prologue*, fetch*, loop*, epilogue*: NimNode
    fetchSlot*, fetchK*, loopSlot*, loopK*: string

proc identName(n: NimNode, what: string): string =
  if n.kind notin {nnkIdent, nnkSym}:
    failPipeline(what & " must be an identifier, got " & n.repr, n)
  $n

proc parseHeader*(slotArg, rangeArg: NimNode): ParsedHeader {.compileTime.} =
  let slotName = identName(slotArg, "slot")
  let normalized = rebuildUntypedAst(rangeArg, dropRootStmtList = true)
  if normalized.kind != nnkInfix or normalized.len != 3 or
      not normalized[0].eqIdent("in"):
    failPipeline("expected `k in lo ..< hi`, got " & rangeArg.repr, rangeArg)
  let kNode = normalized[1]
  let kName = identName(kNode, "k")
  if slotName == kName:
    failPipeline("`slot` and `k` must be distinct identifiers, got `" &
      slotName & "` for both", slotArg)
  let rangeNode = normalized[2]
  if rangeNode.kind != nnkInfix or rangeNode.len != 3 or
      not rangeNode[0].eqIdent("..<"):
    failPipeline("the range must be half-open `lo ..< hi`, got " & rangeNode.repr, rangeNode)
  if rangeNode[1].kind == nnkEmpty or rangeNode[2].kind == nnkEmpty:
    failPipeline("the range bounds must be expressions, got " & rangeNode.repr, rangeNode)
  result = ParsedHeader(slotName: slotName, kName: kName,
                        slotNode: slotArg, kNode: kNode,
                        lo: rangeNode[1], hi: rangeNode[2])

proc sectionBody(node: NimNode): NimNode =
  if node.kind == nnkEmpty:
    return newStmtList()
  if node.kind != nnkStmtList:
    failPipeline("a section body must be a statement block, got " & node.repr, node)
  node

proc bindingName(n: NimNode, section: string): string =
  if n.kind notin {nnkIdent, nnkSym}:
    failPipeline("`" & section & "` bindings must map to an identifier, got " & n.repr, n)
  $n

proc parseSectionBindings(args: openArray[NimNode], section: string, slotName, kName: string): tuple[slot, k: string] {.compileTime.} =
  var slot = slotName
  var k = kName
  var seenSlot, seenK = false
  for arg in args:
    if arg.kind != nnkExprEqExpr or arg.len != 2:
      failPipeline("`" & section & "` bindings use `slot = s` or `k = i`, got " & arg.repr, arg)
    let key = identName(arg[0], "binding name")
    let val = bindingName(arg[1], section)
    if key == slotName:
      if seenSlot:
        failPipeline("duplicate binding for `" & slotName & "` in `" & section & "`", arg)
      slot = val
      seenSlot = true
    elif key == kName:
      if seenK:
        failPipeline("duplicate binding for `" & kName & "` in `" & section & "`", arg)
      k = val
      seenK = true
    else:
      failPipeline("unknown binding `" & key & "` in `" & section & "`; available names are `" &
        slotName & "` and `" & kName & "`", arg)
  if slot == k:
    failPipeline("`" & section & "` bindings must keep slot and k distinct, got `" &
      slot & "` for both", args[0])
  (slot, k)

proc builtinCall*(name: string, a, b: NimNode): NimNode {.compileTime.} =
  nnkCall.newTree(ident(name), a, b)

proc copySet(s: HashSet[string]): HashSet[string] {.compileTime.} =
  result = initHashSet[string]()
  for x in s:
    result.incl x

proc collectNameLeaves(n: NimNode, names: var HashSet[string]) {.compileTime.} =
  case n.kind
  of nnkIdent, nnkSym:
    names.incl $n
  of nnkPragmaExpr, nnkExprColonExpr, nnkExprEqExpr:
    collectNameLeaves(n[0], names)
  of nnkTupleConstr, nnkPar, nnkVarTuple:
    for ch in n:
      collectNameLeaves(ch, names)
  else:
    discard

proc declNames(n: NimNode): HashSet[string] {.compileTime.} =
  result = initHashSet[string]()
  case n.kind
  of nnkLetSection, nnkVarSection, nnkConstSection:
    for def in n:
      if def.kind == nnkIdentDefs and def.len >= 3:
        for i in 0 ..< def.len - 2:
          collectNameLeaves(def[i], result)
  of nnkTypeSection:
    for def in n:
      if def.kind == nnkTypeDef and def.len >= 1:
        collectNameLeaves(def[0], result)
  of nnkProcDef, nnkFuncDef, nnkMethodDef, nnkIteratorDef, nnkTemplateDef,
      nnkMacroDef, nnkConverterDef:
    if n.len >= 1:
      collectNameLeaves(n[0], result)
  else:
    discard

proc paramNames(formals: NimNode): HashSet[string] {.compileTime.} =
  result = initHashSet[string]()
  if formals.kind != nnkFormalParams:
    return
  for i in 1 ..< formals.len:
    let p = formals[i]
    if p.kind == nnkIdentDefs:
      for j in 0 ..< p.len - 2:
        collectNameLeaves(p[j], result)

proc walkDecl(node: NimNode, map: seq[(string, string)], shadow: HashSet[string]): NimNode {.compileTime.}
proc walkRename(node: NimNode, map: seq[(string, string)], shadow: HashSet[string]): NimNode {.compileTime.}

proc walkDecl(node: NimNode, map: seq[(string, string)], shadow: HashSet[string]): NimNode {.compileTime.} =
  result = node.kind.newTree()
  case node.kind
  of nnkLetSection, nnkVarSection, nnkConstSection:
    for def in node:
      if def.kind == nnkIdentDefs and def.len >= 3:
        var newDef = nnkIdentDefs.newTree()
        for i in 0 ..< def.len - 2:
          newDef.add def[i].copyNimTree()
        newDef.add walkRename(def[def.len - 2], map, shadow)
        newDef.add walkRename(def[def.len - 1], map, shadow)
        result.add newDef
      else:
        result.add def.copyNimTree()
  of nnkTypeSection:
    for def in node:
      if def.kind == nnkTypeDef:
        var newDef = nnkTypeDef.newTree(def[0].copyNimTree())
        for i in 1 ..< def.len:
          newDef.add walkRename(def[i], map, shadow)
        result.add newDef
      else:
        result.add def.copyNimTree()
  else:
    for ch in node:
      result.add walkRename(ch, map, shadow)

proc walkRename(node: NimNode, map: seq[(string, string)], shadow: HashSet[string]): NimNode {.compileTime.} =
  case node.kind
  of nnkIdent, nnkSym:
    let name = $node
    if name notin shadow:
      for (oldName, newName) in map:
        if name == oldName:
          return ident(newName)
    return node
  of nnkEmpty, nnkLiterals, nnkCommentStmt:
    return node
  of nnkDotExpr:
    if node.len == 2:
      return nnkDotExpr.newTree(walkRename(node[0], map, shadow), node[1].copyNimTree())
    return node.copyNimTree()
  of nnkExprEqExpr, nnkExprColonExpr:
    if node.len == 2:
      return node.kind.newTree(node[0].copyNimTree(),
        walkRename(node[1], map, shadow))
    return node.copyNimTree()
  of nnkPragmaExpr:
    if node.len == 2:
      return nnkPragmaExpr.newTree(walkRename(node[0], map, shadow),
        node[1].copyNimTree())
    return node.copyNimTree()
  of nnkPragma:
    return node.copyNimTree()
  of nnkLetSection, nnkVarSection, nnkConstSection, nnkTypeSection:
    return walkDecl(node, map, shadow)
  of nnkStmtList:
    result = nnkStmtList.newTree()
    var local = copySet(shadow)
    for ch in node:
      if ch.kind in {nnkLetSection, nnkVarSection, nnkConstSection, nnkTypeSection}:
        result.add walkDecl(ch, map, local)
        for n in declNames(ch):
          local.incl n
      elif ch.kind in {nnkProcDef, nnkFuncDef, nnkMethodDef, nnkIteratorDef,
                       nnkTemplateDef, nnkMacroDef, nnkConverterDef}:
        result.add walkRename(ch, map, local)
        for n in declNames(ch):
          local.incl n
      else:
        result.add walkRename(ch, map, local)
    return result
  of nnkBlockStmt:
    result = nnkBlockStmt.newTree()
    var inner = copySet(shadow)
    for i, ch in node:
      if i == node.len - 1 and ch.kind == nnkStmtList:
        result.add walkRename(ch, map, inner)
      else:
        result.add ch.copyNimTree()
    return result
  of nnkIfStmt:
    result = nnkIfStmt.newTree()
    for branch in node:
      if branch.kind == nnkElifBranch and branch.len == 2:
        result.add nnkElifBranch.newTree(
          walkRename(branch[0], map, shadow),
          walkRename(branch[1], map, copySet(shadow)))
      elif branch.kind == nnkElse and branch.len == 1:
        result.add nnkElse.newTree(walkRename(branch[0], map, copySet(shadow)))
      else:
        result.add branch.copyNimTree()
    return result
  of nnkCaseStmt:
    result = nnkCaseStmt.newTree(walkRename(node[0], map, shadow))
    for i in 1 ..< node.len:
      let branch = node[i]
      if branch.kind == nnkOfBranch and branch.len >= 2:
        var nb = nnkOfBranch.newTree()
        for j in 0 ..< branch.len - 1:
          nb.add walkRename(branch[j], map, shadow)
        nb.add walkRename(branch[^1], map, copySet(shadow))
        result.add nb
      elif branch.kind == nnkElse and branch.len >= 1:
        result.add nnkElse.newTree(walkRename(branch[0], map, copySet(shadow)))
      else:
        result.add branch.copyNimTree()
    return result
  of nnkWhileStmt:
    if node.len == 2:
      return nnkWhileStmt.newTree(walkRename(node[0], map, shadow),
        walkRename(node[1], map, copySet(shadow)))
    return node.copyNimTree()
  of nnkForStmt:
    result = nnkForStmt.newTree()
    for i in 0 ..< node.len - 2:
      result.add node[i].copyNimTree()
    result.add walkRename(node[node.len - 2], map, shadow)
    var inner = copySet(shadow)
    for i in 0 ..< node.len - 2:
      collectNameLeaves(node[i], inner)
    result.add walkRename(node[^1], map, inner)
    return result
  of nnkProcDef, nnkFuncDef, nnkMethodDef, nnkIteratorDef, nnkTemplateDef,
      nnkMacroDef, nnkConverterDef:
    result = node.kind.newTree()
    for i, ch in node:
      if i == 0:
        result.add ch.copyNimTree()
      elif i == 3 and ch.kind == nnkFormalParams:
        result.add ch.copyNimTree()
      elif i == node.len - 1 and ch.kind in {nnkStmtList, nnkEmpty}:
        var inner = copySet(shadow)
        for n in paramNames(node[3]):
          inner.incl n
        if ch.kind == nnkStmtList:
          result.add walkRename(ch, map, inner)
        else:
          result.add ch.copyNimTree()
      else:
        result.add ch.copyNimTree()
    return result
  of nnkCall, nnkCommand, nnkInfix, nnkPrefix, nnkPostfix, nnkPar, nnkTupleConstr,
      nnkCurly, nnkBracket, nnkBracketExpr, nnkDiscardStmt, nnkAsgn, nnkHiddenStdConv,
      nnkStmtListExpr:
    result = node.kind.newTree()
    for ch in node:
      result.add walkRename(ch, map, shadow)
    return result
  else:
    result = node.copyNimTree()
    return result

proc renameFree(body: NimNode, oldSlot, newSlot, oldK, newK: string): NimNode {.compileTime.} =
  var map: seq[(string, string)]
  if oldSlot != newSlot:
    map.add (oldSlot, newSlot)
  if oldK != newK:
    map.add (oldK, newK)
  if map.len == 0:
    return body
  var shadow = initHashSet[string]()
  walkRename(body, map, shadow)

proc scanForbidden(body: NimNode, section: string) {.compileTime.} =
  proc check(node: NimNode) =
    case node.kind
    of nnkReturnStmt:
      failPipeline("`return` is not allowed inside `" & section & "`", node)
    of nnkBreakStmt:
      failPipeline("`break` is not allowed inside `" & section & "`", node)
    of nnkContinueStmt:
      failPipeline("`continue` is not allowed inside `" & section & "`", node)
    of nnkDefer:
      failPipeline("`defer` is not allowed inside `" & section & "`", node)
    of nnkDotExpr:
      if node.len == 2 and node[1].kind in {nnkIdent, nnkSym} and
          node[1].eqIdent("copyBy"):
        failPipeline("`copyBy` is reserved for P3", node)
      check(node[0])
    of nnkCall, nnkCommand:
      if node.len >= 1:
        let callee = node[0]
        var name = ""
        if callee.kind in {nnkIdent, nnkSym}:
          name = $callee
        elif callee.kind == nnkDotExpr and callee.len == 2 and
            callee[1].kind in {nnkIdent, nnkSym}:
          name = $callee[1]
        if name in ["commit_group", "wait_group", "threadgroup_barrier", "threadgroup_barrier_device"]:
          failPipeline("explicit synchronization `" & name & "` is not allowed inside `" &
            section & "`; the pipeline emits it", node)
        if name == "copyBy":
          failPipeline("`copyBy` is reserved for P3", node)
      for ch in node:
        check(ch)
    else:
      for ch in node:
        check(ch)
  check(body)

proc parseSections*(body: NimNode, slotName, kName: string): ParsedSections {.compileTime.} =
  if body.kind != nnkStmtList:
    failPipeline("expected a section block, got " & body.repr, body)
  type Entry = object
    name: string
    body: NimNode
    args: seq[NimNode]
  var entries: seq[Entry]
  var names: seq[string]
  for child in body:
    if child.kind in {nnkCommentStmt, nnkEmpty}:
      continue
    if child.kind notin {nnkCall, nnkCommand} or child.len < 2:
      failPipeline("expected a section `prologue:`, `fetch:`, `loop:` or `epilogue:`, got " &
        child.repr, child)
    let callee = child[0]
    let name = identName(callee, "section name")
    if name == "merge":
      failPipeline("`merge(remote)` is reserved for P3; P1 sections are prologue, fetch, loop, epilogue", child)
    if name == "copyBy":
      failPipeline("`copyBy` is reserved for P3", child)
    if name notin ["prologue", "fetch", "loop", "epilogue"]:
      failPipeline("unknown section `" & name &
        "`; expected prologue, fetch, loop, epilogue in that order", child)
    let secBody = sectionBody(child[^1])
    var args: seq[NimNode] = @[]
    for i in 1 ..< child.len - 1:
      args.add child[i]
    entries.add Entry(name: name, body: secBody, args: args)
    names.add name

  if "fetch" notin names and "loop" in names:
    failPipeline("fetch-less mode is reserved for P3; add a `fetch:` section", body)

  var seen: seq[string]
  for name in names:
    if name in seen:
      failPipeline("duplicate section `" & name & "`", body)
    seen.add name

  let expected = ["prologue", "fetch", "loop", "epilogue"]
  var missing: seq[string]
  for e in expected:
    if e notin names:
      missing.add e
  if missing.len > 0:
    failPipeline("missing section(s): " & missing.join(", ") &
      "; expected prologue, fetch, loop, epilogue in that order", body)
  if names != expected:
    failPipeline("sections must appear in the order prologue, fetch, loop, epilogue; got " &
      names.join(", "), body)

  var prologue, fetch, loop, epilogue: NimNode
  var fetchSlot = slotName
  var fetchK = kName
  var loopSlot = slotName
  var loopK = kName
  for i, entry in entries:
    case entry.name
    of "prologue":
      if entry.args.len > 0:
        failPipeline("`prologue` takes no bindings; slot and k are not in scope there", body)
      prologue = entry.body
    of "fetch":
      (fetchSlot, fetchK) = parseSectionBindings(entry.args, "fetch", slotName, kName)
      fetch = entry.body
    of "loop":
      (loopSlot, loopK) = parseSectionBindings(entry.args, "loop", slotName, kName)
      loop = entry.body
    else:
      if entry.args.len > 0:
        failPipeline("`epilogue` takes no bindings; slot and k are not in scope there", body)
      epilogue = entry.body
    scanForbidden(entry.body, entry.name)

  result = ParsedSections(
    prologue: prologue,
    fetch: renameFree(fetch, slotName, fetchSlot, kName, fetchK),
    loop: renameFree(loop, slotName, loopSlot, kName, loopK),
    epilogue: epilogue,
    fetchSlot: fetchSlot, fetchK: fetchK,
    loopSlot: loopSlot, loopK: loopK)

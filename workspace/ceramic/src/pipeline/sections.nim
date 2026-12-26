# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipelined header and section parsing.

import std/[macros, strutils]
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
"""

proc failPipeline*(msg: string, node: NimNode) {.compileTime.} =
  echo PipelineExample
  error("pipelined: " & msg, node)

type
  ParsedHeader* = object
    slotName*, kName*: string
    lo*, hi*: NimNode

  ParsedSections* = object
    prologue*, fetch*, loop*, epilogue*: NimNode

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
  let kName = identName(normalized[1], "k")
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
    lo: rangeNode[1], hi: rangeNode[2])

proc sectionBody(node: NimNode): NimNode =
  if node.kind == nnkEmpty:
    return newStmtList()
  if node.kind != nnkStmtList:
    failPipeline("a section body must be a statement block, got " & node.repr, node)
  node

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

proc parseSections*(body: NimNode): ParsedSections {.compileTime.} =
  if body.kind != nnkStmtList:
    failPipeline("expected a section block, got " & body.repr, body)
  const expected = ["prologue", "fetch", "loop", "epilogue"]
  var entries: array[4, NimNode]
  var seen: seq[string]
  for child in body:
    if child.kind in {nnkCommentStmt, nnkEmpty}:
      continue
    if child.kind notin {nnkCall, nnkCommand} or child.len < 2:
      failPipeline("expected a section `prologue:`, `fetch:`, `loop:` or `epilogue:`, got " &
        child.repr, child)
    let name = identName(child[0], "section name")
    if name == "merge":
      failPipeline("`merge(remote)` is reserved for P3; P1 sections are prologue, fetch, loop, epilogue", child)
    if name == "copyBy":
      failPipeline("`copyBy` is reserved for P3", child)
    let idx = case name
      of "prologue": 0
      of "fetch": 1
      of "loop": 2
      of "epilogue": 3
      else: -1
    if idx < 0:
      failPipeline("unknown section `" & name &
        "`; expected prologue, fetch, loop, epilogue in that order", child)
    if child.len > 2:
      failPipeline("`" & name & "` takes no arguments; slot and k come from the header", child)
    if name in seen:
      failPipeline("duplicate section `" & name & "`", body)
    seen.add name
    entries[idx] = sectionBody(child[^1])
    scanForbidden(entries[idx], name)

  if "fetch" notin seen and "loop" in seen:
    failPipeline("fetch-less mode is reserved for P3; add a `fetch:` section", body)

  var missing: seq[string]
  for name in expected:
    if name notin seen:
      missing.add name
  if missing.len > 0:
    failPipeline("missing section(s): " & missing.join(", ") &
      "; expected prologue, fetch, loop, epilogue in that order", body)
  if seen != expected:
    failPipeline("sections must appear in the order prologue, fetch, loop, epilogue; got " &
      seen.join(", "), body)

  result = ParsedSections(prologue: entries[0], fetch: entries[1],
    loop: entries[2], epilogue: entries[3])

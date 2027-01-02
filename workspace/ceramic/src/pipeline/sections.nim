# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Header and section grammar for the `pipelined` macro.
##
## The macro parses `slot, k in lo ..< hi` and the sections `prologue`,
## `fetch`, `loop`, `epilogue` in that order.

import std/macros

type
  ParsedHeader* = object
    slotName*: string
    kName*: string
    lo*, hi*: NimNode

  ParsedSections* = object
    prologue*, fetch*, loop*, epilogue*: NimNode

func resolveIdentifier(node: NimNode, role: string): string {.compileTime.} =
  if node.kind notin {nnkIdent, nnkSym}:
    raiseAssert "pipelined: " & role & " must be an identifier, got " & node.repr
  $node

func parseHeader*(slotArg, rangeArg: NimNode): ParsedHeader {.compileTime.} =
  let slotName = resolveIdentifier(slotArg, "slot")
  if rangeArg.kind != nnkInfix or rangeArg.len != 3 or not rangeArg[0].eqIdent("in"):
    raiseAssert "pipelined: expected `k in lo ..< hi`, got " & rangeArg.repr
  let kName = resolveIdentifier(rangeArg[1], "k")
  if slotName == kName:
    raiseAssert "pipelined: slot and k must be distinct identifiers, got `" & slotName & "`"
  let bounds = rangeArg[2]
  if bounds.kind != nnkInfix or bounds.len != 3 or not bounds[0].eqIdent("..<"):
    raiseAssert "pipelined: range must be half-open `lo ..< hi`, got " & bounds.repr
  if bounds[1].kind == nnkEmpty or bounds[2].kind == nnkEmpty:
    raiseAssert "pipelined: range bounds must be expressions, got " & bounds.repr
  result = ParsedHeader(slotName: slotName, kName: kName, lo: bounds[1], hi: bounds[2])

func parseSectionBody(node: NimNode): NimNode {.compileTime.} =
  if node.kind == nnkEmpty:
    return newStmtList()
  if node.kind != nnkStmtList:
    raiseAssert "pipelined: a section body must be a statement block, got " & node.repr
  node

func resolveCalleeName(call: NimNode): string {.compileTime.} =
  result = ""
  if call.kind notin {nnkCall, nnkCommand} or call.len == 0:
    return
  var callee = call[0]
  if callee.kind == nnkDotExpr and callee.len == 2:
    callee = callee[1]
  if callee.kind in {nnkIdent, nnkSym}:
    result = $callee

func rejectForbidden(node: NimNode, section: string) {.compileTime.} =
  case node.kind
  of nnkReturnStmt:
    raiseAssert "pipelined: `return` is not allowed inside `" & section & "`"
  of nnkBreakStmt:
    raiseAssert "pipelined: `break` is not allowed inside `" & section & "`"
  of nnkContinueStmt:
    raiseAssert "pipelined: `continue` is not allowed inside `" & section & "`"
  of nnkDefer:
    raiseAssert "pipelined: `defer` is not allowed inside `" & section & "`"
  else:
    discard
  if node.kind in {nnkCall, nnkCommand}:
    let name = resolveCalleeName(node)
    case name
    of "loadAsyncCommit", "loadAsyncWait", "threadgroup_barrier",
       "threadgroup_barrier_device", "syncthreads", "commit_group", "wait_group":
      raiseAssert "pipelined: explicit synchronization `" & name &
        "` is not allowed inside `" & section & "`"
    else:
      discard
  for child in node:
    rejectForbidden(child, section)

func parseSections*(body: NimNode): ParsedSections {.compileTime.} =
  if body.kind != nnkStmtList:
    raiseAssert "pipelined: expected a section block, got " & body.repr
  var entries: array[4, NimNode]
  var nextSection = 0
  for child in body:
    if child.kind in {nnkCommentStmt, nnkEmpty}:
      continue
    if child.kind notin {nnkCall, nnkCommand} or child.len < 2:
      raiseAssert "pipelined: expected a section, got " & child.repr
    let name = resolveIdentifier(child[0], "section name")
    let idx = case name
      of "prologue": 0
      of "fetch": 1
      of "loop": 2
      of "epilogue": 3
      else: -1
    if idx < 0:
      raiseAssert "pipelined: unknown section `" & name &
        "`; expected prologue, fetch, loop, epilogue"
    if child.len > 2:
      raiseAssert "pipelined: `" & name & "` takes no arguments, got " & child.repr
    if idx < nextSection:
      raiseAssert "pipelined: section `" & name &
        "` is duplicate or out of order; expected prologue, fetch, loop, epilogue"
    if idx > nextSection:
      raiseAssert "pipelined: section `" & name &
        "` skips an earlier section; expected prologue, fetch, loop, epilogue"
    let parsed = parseSectionBody(child[^1])
    rejectForbidden(parsed, name)
    entries[idx] = parsed
    nextSection = idx + 1
  if nextSection != 4:
    raiseAssert "pipelined: missing section; expected prologue, fetch, loop, epilogue in order"
  result = ParsedSections(prologue: entries[0], fetch: entries[1],
    loop: entries[2], epilogue: entries[3])

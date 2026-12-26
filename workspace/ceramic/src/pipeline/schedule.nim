# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipeline schedule macro: fill, steady state and static drain ladder.

import std/macros
import workspace/crucible
import workspace/ceramic/src/hardware/h_copy_dispatch
import workspace/ceramic/src/hardware/h_copy_registry
import ./sections
import ./copy

proc infix(op: string, a, b: NimNode): NimNode {.compileTime.} =
  nnkInfix.newTree(ident(op), a, b)

proc prefix(op: string, a: NimNode): NimNode {.compileTime.} =
  nnkPrefix.newTree(ident(op), a)

proc copyReceiver(node: NimNode): NimNode {.compileTime.} =
  if node.kind notin {nnkCall, nnkCommand} or node.len < 2:
    return nil
  let callee = node[0]
  if callee.kind == nnkDotExpr and callee.len == 2 and
      callee[1].kind in {nnkIdent, nnkSym} and callee[1].eqIdent("copy"):
    return callee[0]
  if callee.kind in {nnkIdent, nnkSym} and callee.eqIdent("copy"):
    return node[1]
  nil

proc collectCopyReceivers(node: NimNode, outRecvs: var seq[NimNode]) {.compileTime.} =
  if node.kind == nnkStmtList:
    return
  let recv = copyReceiver(node)
  if recv != nil:
    outRecvs.add recv
  for ch in node:
    collectCopyReceivers(ch, outRecvs)

proc transformNestedStmtLists(node: NimNode, stages: int): NimNode {.compileTime.}
proc injectStageChecks(stmts: NimNode, stages: int): NimNode {.compileTime.}

proc transformNestedStmtLists(node: NimNode, stages: int): NimNode {.compileTime.} =
  if node.kind == nnkStmtList:
    return injectStageChecks(node, stages)
  if node.len == 0:
    return node
  result = node.kind.newTree()
  for ch in node:
    if ch.kind == nnkStmtList:
      result.add injectStageChecks(ch, stages)
    else:
      result.add transformNestedStmtLists(ch, stages)

proc injectStageChecks(stmts: NimNode, stages: int): NimNode {.compileTime.} =
  result = nnkStmtList.newTree()
  for stmt in stmts:
    if stmt.kind == nnkStmtList:
      result.add injectStageChecks(stmt, stages)
      continue
    var recvs: seq[NimNode] = @[]
    collectCopyReceivers(stmt, recvs)
    for recv in recvs:
      result.add bindSym"validateStageCount".newCall(recv.copyNimTree(), newLit(stages))
    result.add transformNestedStmtLists(stmt, stages)

macro pipelined*(slot: untyped, range: untyped, stages: static int, body: untyped): untyped =
  ## Runs `prologue`, `fetch`, `loop` and `epilogue` over a staged ring.
  ##
  ## Args:
  ##   - slot: author identifier for the stage slot in `fetch` and `loop`
  ##   - range: `k in lo ..< hi` with `lo` and `hi` evaluated once
  ##   - stages: static stage count at least 2
  ##   - body: sections `prologue`, `fetch`, `loop`, `epilogue` in that order
  ##
  ## Invariant:
  ##   - `n = max(hi - lo, 0)` and `u = min(stages - 1, n)`
  ##   - `prologue` and `epilogue` run once without `slot` or `k`
  ##   - `fetch` runs for fill and steady iterations while `loop` consumes
  ##     each completed stage after its copy group wait
  ##   - `stages >= 2` rejects `return`, `break`, `continue`, `defer` and sync
  ##
  ##   fill → steady fetch/loop → drain
  if stages < 2:
    failPipeline("stages = S must be at least 2, got " & $stages, body)
  if crucibleCompileTarget == ctCuda and stages - 2 > SM80_CP_ASYNC_WAIT_waitDepth:
    failPipeline("stages = " & $stages & " needs wait depth " & $(stages - 2) &
      " above the backend limit " & $SM80_CP_ASYNC_WAIT_waitDepth, body)

  let hdr = parseHeader(slot, range)
  let secs = parseSections(body, hdr.slotName, hdr.kName)
  let fetchBody = injectStageChecks(secs.fetch, stages)

  let lo = genSym(nskLet, "lo")
  let hi = genSym(nskLet, "hi")
  let n = genSym(nskLet, "n")
  let u = genSym(nskLet, "u")
  let p = genSym(nskForVar, "p")
  let kk = genSym(nskForVar, "kk")
  let atomExpr = bindSym"getCopyAsyncAtom".newCall(ident"uint32")
  let barrierCall = bindSym"threadgroup_barrier".newCall()

  proc commitStmt(): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      bindSym"commit_group".newCall(bindSym"getCopyAsyncAtom".newCall(ident"uint32"))
    else:
      newStmtList()

  proc waitStmt(depth: int): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      bindSym"wait_group".newCall(bindSym"getCopyAsyncAtom".newCall(ident"uint32"), newLit(depth))
    else:
      newStmtList()

  proc bindLetStmt(name: string, value: NimNode): NimNode {.compileTime.} =
    let stmt = newLetStmt(ident(name), value)
    # include the binding in a block with body wrapped in an inner block
    stmt

  proc fetchScope(slotExpr, kExpr: NimNode): NimNode {.compileTime.} =
    let scope = nnkBlockStmt.newTree(newEmptyNode(),
      newStmtList(
        newLetStmt(ident(secs.fetchSlot), slotExpr),
        newLetStmt(ident(secs.fetchK), kExpr),
        newBlockStmt(fetchBody)))
    scope

  proc loopScope(slotExpr, kExpr: NimNode): NimNode {.compileTime.} = nnkBlockStmt.newTree(newEmptyNode(), newStmtList(newLetStmt(ident(secs.loopSlot), slotExpr), newLetStmt(ident(secs.loopK), kExpr), newBlockStmt(secs.loop)))

  let fillBody = newStmtList(
    fetchScope(p, infix("+", lo, p)),
    commitStmt())
  let fillLoop = nnkForStmt.newTree(p, infix("..<", newLit(0), u), fillBody)

  let steadySlotWrite = infix("mod", infix("-", kk, lo), newLit(stages))
  let steadySlotRead = infix("mod",
    infix("-", infix("-", kk, lo), newLit(stages - 1)), newLit(stages))
  let steadyBody = newStmtList()
  steadyBody.add waitStmt(stages - 2)
  steadyBody.add barrierCall
  steadyBody.add fetchScope(steadySlotWrite, kk)
  steadyBody.add commitStmt()
  steadyBody.add loopScope(steadySlotRead, infix("-", kk, newLit(stages - 1)))
  let steadyLoop = nnkForStmt.newTree(kk,
    infix("..<", infix("+", lo, newLit(stages - 1)), hi), steadyBody)

  let ifNBody = newStmtList(barrierCall, fillLoop, steadyLoop)
  for d in countdown(stages - 2, 0):
    let drainSlot = infix("mod",
      infix("-", infix("-", n, newLit(1)), newLit(d)), newLit(stages))
    let drainK = infix("-",
      infix("-", infix("+", lo, n), newLit(1)), newLit(d))
    let drainBody = newStmtList(
      waitStmt(d),
      barrierCall,
      loopScope(drainSlot, drainK))
    ifNBody.add nnkIfStmt.newTree(
      nnkElifBranch.newTree(infix("<", newLit(d), u), drainBody))
  ifNBody.add barrierCall

  let nDecl = newLetStmt(n, builtinCall("max", infix("-", hi, lo), newLit(0)))
  let uDecl = newLetStmt(u, builtinCall("min", newLit(stages - 1), n))

  result = nnkBlockStmt.newTree(newEmptyNode(), newStmtList(
    newLetStmt(lo, hdr.lo),
    newLetStmt(hi, hdr.hi),
    nDecl,
    uDecl,
    secs.prologue,
    nnkIfStmt.newTree(nnkElifBranch.newTree(infix(">", n, newLit(0)), ifNBody)),
    secs.epilogue))

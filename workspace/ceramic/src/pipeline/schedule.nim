# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipeline schedule macro: fill, steady state, and drain over a staged ring.

import std/macros
import workspace/crucible
import workspace/macroutils
import workspace/ceramic/src/hardware/h_copy_registry
import workspace/ceramic/src/tile_algebra/tile_loadasync
import ./sections

macro pipelined*(slot: untyped, range: untyped, stages: static int, body: untyped): untyped =
  ## Runs `prologue`, `fetch`, `loop`, and `epilogue` over a staged ring.
  ##
  ## Args:
  ##   - slot: identifier for the stage slot in `fetch` and `loop`
  ##   - range: `k in lo ..< hi` with `lo` and `hi` evaluated once
  ##   - stages: static stage count, 2 through 4
  ##   - body: sections `prologue`, `fetch`, `loop`, `epilogue` in that order
  ##
  ## Invariant:
  ##   - `n = max(hi - lo, 0)` and `u = min(stages - 1, n)`
  ##   - `prologue` and `epilogue` run once per call, outside the slot and k bindings
  ##   - fill, steady, and drain cover `k in lo ..< hi` and an empty range skips work
  ##   - `loop` consumes stage `(k - lo) mod stages` after `loadAsyncWait` and a barrier
  ##
  ##   fill → steady fetch/loop → drain
  if stages < 2:
    raiseAssert "pipelined: stages must be at least 2, got " & $stages
  if stages - 2 > SM80_CP_ASYNC_WAIT_waitDepth:
    raiseAssert "pipelined: stages must be at most " &
      $(SM80_CP_ASYNC_WAIT_waitDepth + 2) & ", got " & $stages

  let normalizedRange = rebuildUntypedAst(range, dropRootStmtList = true)
  let hdr = parseHeader(slot, normalizedRange)
  let secs = parseSections(body)
  let loExpr = hdr.lo
  let hiExpr = hdr.hi
  let slotId = ident(hdr.slotName)
  let kId = ident(hdr.kName)
  let loId = genSym(nskLet, "lo")
  let hiId = genSym(nskLet, "hi")
  let nId = genSym(nskLet, "n")
  let uId = genSym(nskLet, "u")
  let pId = genSym(nskForVar, "p")
  let kkId = genSym(nskForVar, "kk")
  let sLit = newLit(stages)
  let sMinus1 = newLit(stages - 1)
  let barrierSym = bindSym"threadgroup_barrier"

  proc emitCommit(): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      let commitSym = bindSym"loadAsyncCommit"
      result = quote do:
        `commitSym`()
    else:
      result = newStmtList()

  proc emitWait(depth: int): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      let waitSym = bindSym"loadAsyncWait"
      let depthLit = newLit(depth)
      result = quote do:
        `waitSym`(`depthLit`)
    else:
      result = newStmtList()

  let prologueNode = copyNimTree(secs.prologue)
  let epilogueNode = copyNimTree(secs.epilogue)
  let fillFetch = copyNimTree(secs.fetch)
  let steadyFetch = copyNimTree(secs.fetch)
  let steadyLoop = copyNimTree(secs.loop)
  let fillCommit = emitCommit()
  let steadyWait = emitWait(stages - 2)
  let steadyCommit = emitCommit()

  let fill = quote do:
    for `pId` in 0 ..< `uId`:
      block:
        let `slotId` {.inject.} = `pId`
        let `kId` {.inject.} = `loId` + `pId`
        `fillFetch`
      `fillCommit`

  let steady = quote do:
    for `kkId` in (`loId` + `sMinus1`) ..< `hiId`:
      `steadyWait`
      `barrierSym`()
      block:
        let `slotId` {.inject.} = (`kkId` - `loId`) mod `sLit`
        let `kId` {.inject.} = `kkId`
        `steadyFetch`
      `steadyCommit`
      block:
        let `slotId` {.inject.} = (`kkId` - `loId` - `sMinus1`) mod `sLit`
        let `kId` {.inject.} = `kkId` - `sMinus1`
        `steadyLoop`

  var drains = newStmtList()
  for d in countdown(stages - 2, 0):
    let dLit = newLit(d)
    let drainWait = emitWait(d)
    let drainLoop = copyNimTree(secs.loop)
    drains.add quote do:
      if `dLit` < `uId`:
        `drainWait`
        `barrierSym`()
        block:
          let `slotId` {.inject.} = (`nId` - 1 - `dLit`) mod `sLit`
          let `kId` {.inject.} = `loId` + `nId` - 1 - `dLit`
          `drainLoop`

  let work = quote do:
    block:
      `barrierSym`()
      `fill`
      `steady`
      `drains`
      `barrierSym`()

  result = quote do:
    block:
      let `loId` = `loExpr`
      let `hiId` = `hiExpr`
      let `nId` = max(`hiId` - `loId`, 0)
      let `uId` = min(`sMinus1`, `nId`)
      `prologueNode`
      if `nId` > 0:
        `work`
      `epilogueNode`

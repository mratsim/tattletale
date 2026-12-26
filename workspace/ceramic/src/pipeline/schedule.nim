# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT)
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0)
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipeline schedule macro: fill, steady state and static drain ladder.

import std/macros
import workspace/crucible
import workspace/ceramic/src/hardware/h_copy_dispatch
import workspace/ceramic/src/hardware/h_copy_registry
import ./sections

proc emitPipelined(
    slot, range: NimNode, stages: int, body: NimNode,
    barrierSym, entrySync: NimNode): NimNode {.compileTime.} =
  if stages < 2:
    failPipeline("stages = S must be at least 2, got " & $stages, body)
  if crucibleCompileTarget == ctCuda and stages - 2 > SM80_CP_ASYNC_WAIT_waitDepth:
    failPipeline("stages = " & $stages & " needs wait depth " & $(stages - 2) &
      " above the backend limit " & $SM80_CP_ASYNC_WAIT_waitDepth, body)

  let hdr = parseHeader(slot, range)
  let secs = parseSections(body)
  let hdrLo = hdr.lo
  let hdrHi = hdr.hi
  let prologueBody = secs.prologue
  let fetchBody = secs.fetch
  let loopBody = secs.loop
  let epilogueBody = secs.epilogue
  let slotId = ident(hdr.slotName)
  let kId = ident(hdr.kName)
  let lo = genSym(nskLet, "lo")
  let hi = genSym(nskLet, "hi")
  let n = genSym(nskLet, "n")
  let u = genSym(nskLet, "u")
  let sLit = newLit(stages)
  let sMinus1 = newLit(stages - 1)
  let headerStages = ident("pipelineHeaderStages")

  proc commitStmt(): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      result = quote do: commit_group(uint32)
    else:
      result = newStmtList()

  proc waitStmt(depth: int): NimNode {.compileTime.} =
    if crucibleCompileTarget == ctCuda:
      let d = newLit(depth)
      result = quote do: wait_group(uint32, `d`)
    else:
      result = newStmtList()

  let fillCommit = commitStmt()
  let steadyWait = waitStmt(stages - 2)
  let steadyCommit = commitStmt()
  let fill = quote do:
    for p in 0 ..< `u`:
      block:
        let `slotId` {.inject.} = p
        let `kId` {.inject.} = `lo` + p
        `fetchBody`
      `fillCommit`

  let steady = quote do:
    for kk in (`lo` + `sMinus1`) ..< `hi`:
      `steadyWait`
      `barrierSym`()
      block:
        let `slotId` {.inject.} = (kk - `lo`) mod `sLit`
        let `kId` {.inject.} = kk
        `fetchBody`
      `steadyCommit`
      block:
        let `slotId` {.inject.} = (kk - `lo` - `sMinus1`) mod `sLit`
        let `kId` {.inject.} = kk - `sMinus1`
        `loopBody`

  var drains = newStmtList()
  for d in countdown(stages - 2, 0):
    let dLit = newLit(d)
    let drainWait = waitStmt(d)
    drains.add quote do:
      if `dLit` < `u`:
        `drainWait`
        `barrierSym`()
        block:
          let `slotId` {.inject.} = (`n` - 1 - `dLit`) mod `sLit`
          let `kId` {.inject.} = `lo` + `n` - 1 - `dLit`
          `loopBody`

  let work = quote do:
    block:
      `entrySync`
      `fill`
      `steady`
      `drains`

  result = quote do:
    block:
      let `lo` = `hdrLo`
      let `hi` = `hdrHi`
      let `n` = max(`hi` - `lo`, 0)
      let `u` = min(`sMinus1`, `n`)
      const `headerStages` {.inject.} = `sLit`
      `prologueBody`
      if `n` > 0:
        `work`
      `epilogueBody`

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
  let barrierSym = bindSym"threadgroup_barrier"
  let entrySync = quote do: `barrierSym`()
  emitPipelined(slot, range, stages, body, barrierSym, entrySync)

macro pipelinedGuarded*(slot: untyped, range: untyped, stages: static int, entryGuard: untyped, body: untyped): untyped =
  ## Runs `pipelined` with the entry barrier executed only when `entryGuard` is true.
  let barrierSym = bindSym"threadgroup_barrier"
  let entrySync = quote do:
    if `entryGuard`:
      `barrierSym`()
  emitPipelined(slot, range, stages, body, barrierSym, entrySync)

## Pipelined schedule order, slot rotation, and bounds evaluation
##
## Test that `pipelined` runs fill, steady, and drain in stage order for stages 2 through 4.
## Test that short and empty ranges keep prologue and epilogue and skip work.
## Test that `lo` and `hi` evaluate once and internal bindings leave caller names intact.
##
## Run:
##   nim c -r --hints:off --warnings:off \
##     --outdir:build/tests/pipeline --nimcache:nimcache/tests/pipeline \
##     workspace/ceramic/tests/pipeline/t_pipeline_schedule.nim

import workspace/crucible
import workspace/ceramic/src/pipeline

proc runS2(lo, hi: int): seq[string] =
  var events: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 2):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc runS3(lo, hi: int): seq[string] =
  var events: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 3):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc runS4(lo, hi: int): seq[string] =
  var events: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 4):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc runNearHigh(): seq[string] =
  let lo = high(int) - 1
  let hi = high(int)
  var events: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 4):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc runGeneric[T](x: T, lo, hi: int): seq[string] =
  var events: seq[string]
  const S = 3
  pipelined(slot, k in lo ..< hi, stages = S):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc runCollision(lo, hi: int): seq[string] =
  let n = 11
  let u = 13
  let p = 17
  let kk = 19
  let d = 23
  var events: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 3):
    prologue:
      events.add("p:" & $n & ":" & $u)
    fetch:
      events.add("f" & $slot & ":" & $k & ":" & $p)
    loop:
      events.add("l" & $slot & ":" & $k & ":" & $kk & ":" & $d)
    epilogue:
      events.add("e:" & $n)
  events

proc runPrologueScope(lo, hi: int): int =
  var total = 0
  pipelined(slot, k in lo ..< hi, stages = 2):
    prologue:
      var acc = 0
    fetch:
      acc += k
    loop:
      acc += 10 * (k + 1)
    epilogue:
      total = acc
  total

var loCalls, hiCalls: int

proc countedLo(): int =
  inc loCalls
  0

proc countedHi(): int =
  inc hiCalls
  2

proc runCounted(): seq[string] =
  var events: seq[string]
  pipelined(slot, k in countedLo() ..< countedHi(), stages = 2):
    prologue:
      events.add("p")
    fetch:
      events.add("f:" & $slot & ":" & $k)
    loop:
      events.add("l:" & $slot & ":" & $k)
    epilogue:
      events.add("e")
  events

proc testScheduleOrder() =
  doAssert runS2(0, 3) == @[
    "p", "f:0:0", "f:1:1", "l:0:0", "f:0:2", "l:1:1", "l:0:2", "e"]
  doAssert runS2(2, 6) == @[
    "p", "f:0:2", "f:1:3", "l:0:2", "f:0:4", "l:1:3", "f:1:5", "l:0:4", "l:1:5", "e"]
  doAssert runS3(0, 3) == @[
    "p", "f:0:0", "f:1:1", "f:2:2", "l:0:0", "l:1:1", "l:2:2", "e"]
  doAssert runS4(0, 5) == @[
    "p", "f:0:0", "f:1:1", "f:2:2", "f:3:3", "l:0:0",
    "f:0:4", "l:1:1", "l:2:2", "l:3:3", "l:0:4", "e"]

proc testShortAndEmptyRanges() =
  doAssert runS4(0, 2) == @["p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert runS3(1, 2) == @["p", "f:0:1", "l:0:1", "e"]
  doAssert runS2(2, 2) == @["p", "e"]
  doAssert runS3(5, 1) == @["p", "e"]
  doAssert runS4(0, 0) == @["p", "e"]

proc testGenericAndCollision() =
  doAssert runGeneric[int](123, 0, 2) == @[
    "p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert runCollision(0, 2) == @[
    "p:11:13", "f0:0:17", "f1:1:17", "l0:0:19:23", "l1:1:19:23", "e:11"]

proc testNearHighBounds() =
  let lo = high(int) - 1
  doAssert runNearHigh() == @["p", "f:0:" & $lo, "l:0:" & $lo, "e"]

proc testPrologueScopeAndSingleEval() =
  doAssert runPrologueScope(0, 3) == 63
  loCalls = 0
  hiCalls = 0
  doAssert runCounted() == @["p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert loCalls == 1
  doAssert hiCalls == 1

proc runTests() =
  testScheduleOrder()
  testShortAndEmptyRanges()
  testGenericAndCollision()
  testNearHighBounds()
  testPrologueScopeAndSingleEval()

when isMainModule:
  runTests()

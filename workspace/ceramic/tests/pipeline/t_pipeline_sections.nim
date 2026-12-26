## Pipelined section grammar and schedule emission
##
## Test that pipelined parses sections, emits the schedule and rejects bad grammars.
##
## Run:
##   nim c -r --outdir:build/tests workspace/ceramic/tests/pipeline/t_pipeline_sections.nim

import std/[os, osproc, strutils]
import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/pipeline

proc run(lo, hi: int): seq[string] =
  var ev: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 2):
    prologue:
      ev.add("prologue")
    fetch:
      ev.add("fetch:" & $slot & ":" & $k)
    loop:
      ev.add("loop:" & $slot & ":" & $k)
    epilogue:
      ev.add("epilogue")
  ev

proc runGeneric[T](x: T, lo, hi: int): seq[string] =
  var ev: seq[string]
  const S = 2
  pipelined(slot, k in lo ..< hi, stages = S):
    prologue:
      ev.add("p")
    fetch:
      ev.add("f:" & $slot & ":" & $k)
    loop:
      ev.add("l:" & $slot & ":" & $k)
    epilogue:
      ev.add("e")
  ev

proc runS3(lo, hi: int): seq[string] =
  var ev: seq[string]
  pipelined(slot, k in lo ..< hi, stages = 3):
    prologue:
      ev.add("p")
    fetch:
      ev.add("f:" & $slot & ":" & $k)
    loop:
      ev.add("l:" & $slot & ":" & $k)
    epilogue:
      ev.add("e")
  ev

proc runHeaderNames(lo, hi: int): seq[string] =
  var ev: seq[string]
  pipelined(s, i in lo ..< hi, stages = 2):
    prologue:
      ev.add("p")
    fetch:
      ev.add("f:" & $s & ":" & $i)
    loop:
      ev.add("l:" & $s & ":" & $i)
    epilogue:
      ev.add("e")
  ev

proc runCollision(): seq[string] =
  let n = 1000
  let u = 1001
  let p = 2002
  let j = 3003
  let kk = 4004
  let m = 5005
  var ev: seq[string]
  pipelined(slot, k in 0 ..< 2, stages = 3):
    prologue:
      ev.add($n & "," & $u & "," & $p & "," & $j & "," & $kk & "," & $m)
    fetch:
      ev.add("f" & $slot & ":" & $k & ":" & $n)
    loop:
      ev.add("l" & $slot & ":" & $k & ":" & $j)
    epilogue:
      ev.add("e" & $m)
  ev

proc runTemplate(lo, hi: int): seq[string] =
  template body(): untyped =
    pipelined(slot, k in lo ..< hi, stages = 2):
      prologue:
        ev.add("p")
      fetch:
        ev.add("f:" & $slot & ":" & $k)
      loop:
        ev.add("l:" & $slot & ":" & $k)
      epilogue:
        ev.add("e")
  var ev: seq[string]
  body()
  ev

proc copy(a, b: int): int = a + b

proc runUnrelatedCopy(): seq[string] =
  var ev: seq[string]
  pipelined(slot, k in 0 ..< 2, stages = 3):
    prologue:
      discard
    fetch:
      ev.add($copy(1, 2))
    loop:
      ev.add($slot & ":" & $k)
    epilogue:
      discard
  ev

var loEvals, hiEvals: int

proc countedLo(): int =
  inc loEvals
  0

proc countedHi(): int =
  inc hiEvals
  2

proc runSingleEval(): seq[string] =
  var ev: seq[string]
  pipelined(slot, k in countedLo() ..< countedHi(), stages = 2):
    prologue:
      discard
    fetch:
      ev.add($slot & ":" & $k)
    loop:
      discard
    epilogue:
      discard
  ev

proc testEmission() =
  doAssert run(0, 3) == @[
    "prologue", "fetch:0:0", "fetch:1:1", "loop:0:0",
    "fetch:0:2", "loop:1:1", "loop:0:2", "epilogue"]
  doAssert run(2, 1) == @["prologue", "epilogue"]
  doAssert run(0, 1) == @["prologue", "fetch:0:0", "loop:0:0", "epilogue"]
  doAssert runGeneric[int](123, 0, 2) == @["p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert runS3(0, 3) == @[
    "p", "f:0:0", "f:1:1", "f:2:2", "l:0:0", "l:1:1", "l:2:2", "e"]
  doAssert runTemplate(0, 2) == @["p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert runHeaderNames(0, 2) == @["p", "f:0:0", "f:1:1", "l:0:0", "l:1:1", "e"]
  doAssert runCollision() == @[
    "1000,1001,2002,3003,4004,5005",
    "f0:0:1000", "f1:1:1000", "l0:0:3003", "l1:1:3003", "e5005"]
  doAssert runUnrelatedCopy() == @["3", "3", "0:0", "1:1"]

proc testSingleEval() =
  doAssert runSingleEval() == @["0:0", "1:1"]
  doAssert loEvals == 1 and hiEvals == 1

proc testRejections() =
  let fixture = currentSourcePath().parentDir() / "fixtures" / "bad_pipeline.nim"
  let example = "pipelined(slot, k in lo ..< hi, stages = S):"
  let cases = [
    ("caseMissing", "missing section"),
    ("caseDuplicate", "duplicate section"),
    ("caseOrder", "order"),
    ("caseMerge", "reserved for P3"),
    ("caseCopyBy", "reserved for P3"),
    ("caseFetchless", "fetch-less mode is reserved for P3"),
    ("caseBindings", "takes no arguments"),
    ("caseReturn", "`return` is not allowed"),
    ("caseBreak", "`break` is not allowed"),
    ("caseContinue", "`continue` is not allowed"),
    ("caseDefer", "`defer` is not allowed"),
    ("caseSync", "explicit synchronization"),
    ("caseStagesSmall", "at least 2"),
    ("caseMismatch", "stages"),
    ("caseMismatchCall", "stages"),
    ("caseMismatchNested", "stages") ]
  for (flag, needle) in cases:
    let cmd = "nim check --hints:off --warnings:off -d:" & flag & " " & quoteShell(fixture)
    let res = execCmdEx(cmd, options = {poStdErrToStdOut, poUsePath})
    doAssert res.exitCode != 0, "expected compile failure for " & flag & ": " & res.output
    doAssert needle in res.output,
      "expected `" & needle & "` for " & flag & ", got: " & res.output
    doAssert example in res.output,
      "worked example missing for " & flag & ": " & res.output

proc main() =
  testEmission()
  testSingleEval()
  testRejections()
  echo "[OK] t_pipeline_sections"

main()

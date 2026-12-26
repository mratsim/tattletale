import workspace/crucible
import workspace/ceramic/src/int_tuples
import workspace/ceramic/src/layout_algebra
import workspace/ceramic/src/tensors
import workspace/ceramic/src/tile_algebra
import workspace/ceramic/src/pipeline

when defined(caseMissing):
  proc badMissing() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop: discard

when defined(caseDuplicate):
  proc badDuplicate() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop: discard
      epilogue: discard
      prologue: discard

when defined(caseOrder):
  proc badOrder() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      fetch: discard
      prologue: discard
      loop: discard
      epilogue: discard

when defined(caseMerge):
  proc badMerge() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop: discard
      merge(remote): discard
      epilogue: discard

when defined(caseCopyBy):
  proc badCopyBy() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch:
        copyBy(slot, A, (0, k))
      loop: discard
      epilogue: discard

when defined(caseFetchless):
  proc badFetchless() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      loop: discard
      epilogue: discard

when defined(caseBindings):
  proc badBindings() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch(slot = s, k = i): discard
      loop: discard
      epilogue: discard

when defined(caseReturn):
  proc badReturn() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop:
        return
      epilogue: discard

when defined(caseBreak):
  proc badBreak() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop:
        for i in 0 ..< 2:
          break
      epilogue: discard

when defined(caseContinue):
  proc badContinue() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop:
        for i in 0 ..< 2:
          continue
      epilogue: discard

when defined(caseDefer):
  proc badDefer() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch: discard
      loop:
        defer:
          discard
      epilogue: discard

when defined(caseSync):
  proc badSync() =
    pipelined(slot, k in 0 ..< 4, stages = 2):
      prologue: discard
      fetch:
        threadgroup_barrier()
      loop: discard
      epilogue: discard

when defined(caseStagesSmall):
  proc badStagesSmall() =
    pipelined(slot, k in 0 ..< 4, stages = 1):
      prologue: discard
      fetch: discard
      loop: discard
      epilogue: discard

when defined(caseMismatch):
  proc badMismatch() =
    var words: array[stageWordCount(bfloat16, 2, 32, 16), uint32]
    let aStage = stageView(bfloat16, 2, 32, 16, addr words[0])
    var A = make_tensor(bfloat16, (64, 64))
    let aView = A.view()
    pipelined(slot, k in 0 ..< 4, stages = 3):
      prologue: discard
      fetch:
        aStage.copy(slot, aView, (0, k))
      loop: discard
      epilogue: discard

when defined(caseMismatchCall):
  proc badMismatchCall() =
    var words: array[stageWordCount(bfloat16, 2, 32, 16), uint32]
    let aStage = stageView(bfloat16, 2, 32, 16, addr words[0])
    var A = make_tensor(bfloat16, (64, 64))
    let aView = A.view()
    pipelined(slot, k in 0 ..< 4, stages = 3):
      prologue: discard
      fetch:
        copy(aStage, slot, aView, (0, k))
      loop: discard
      epilogue: discard

when defined(caseMismatchNested):
  proc badMismatchNested() =
    var words: array[stageWordCount(bfloat16, 2, 32, 16), uint32]
    let aStage = stageView(bfloat16, 2, 32, 16, addr words[0])
    var A = make_tensor(bfloat16, (64, 64))
    let aView = A.view()
    pipelined(slot, k in 0 ..< 4, stages = 3):
      prologue: discard
      fetch:
        block:
          aStage.copy(slot, aView, (0, k))
      loop: discard
      epilogue: discard

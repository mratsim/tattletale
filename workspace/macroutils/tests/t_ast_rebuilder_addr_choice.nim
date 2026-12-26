## Rebuild of a call whose head is a symbol choice resolving to `addr`
##
## Run:
##   nim c -r -d:release --hints:off --warnings:off \
##     --outdir:build/tests --nimcache:nimcache/tests \
##     workspace/macroutils/tests/t_ast_rebuilder_addr_choice.nim

import std/[macros, os]
import workspace/macroutils

macro addrChoiceRebuilds(): bool =
  ## `addr x` with the callee still a resolved symbol choice
  let node = nnkCall.newTree(
    nnkClosedSymChoice.newTree(bindSym"addr", bindSym"addr"),
    ident"x")
  let rebuilt = rebuildUntypedAst(node)
  doAssert rebuilt.kind == nnkAddr,
    "the addr choice rebuilds to nnkAddr, got " & $rebuilt.kind
  doAssert rebuilt[0].kind == nnkIdent and rebuilt[0].strVal == "x",
    "the operand survives the rebuild, got " & $rebuilt[0].repr
  result = newLit(true)

proc runTest() =
  doAssert addrChoiceRebuilds()
  echo "[OK] macroutils ast_rebuilder: the addr symbol choice rebuilds with its operand"

when isMainModule:
  runTest()

# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Compile-time evaluation of `evalOnceAs` for the ceramic `Int[V]` type.

import std/macros
import workspace/ceramic/src/integer_semi_modules

macro evalOnceAs*[V: static int](alias: untyped{nkIdent}, expression: Int[V]): untyped =
  ## Create an `alias` for `expression`
  ## - Returns: a template expanding to `expression`, evaluated once
  ##  ⚠  Every use inside a template body goes inside a `block:` scope.
  ##  ⚠  Standalone statements in a func body need no such scope.

  result = newStmtList()
  let evalOnceCT_staticInt = genSym(nskConst, "evalOnceCT_staticInt")

  # A `let` binding expression would fail with "cannot evaluate at compile-time"
  # So we rebuild a constant from the type.
  # As a side benefit, a C++ compiler dead-code eliminates the unused `let` expression.
  result.add newConstStmt(evalOnceCT_staticInt, IntCT(V))
  result.add newProc(
    name = genSym(nskTemplate, $alias),
    params = [untyped.getType()],
    body = evalOnceCT_staticInt,
    procType = nnkTemplateDef
  )

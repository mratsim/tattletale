# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Typed AST and compile-time macro utilities shared across the workspace.

import ./src/ast_rebuilder
import ./src/eval_once_as
import ./src/replace_nodes
import ./src/static_for
import ./src/varargs_to_par

export ast_rebuilder, eval_once_as, replace_nodes, static_for, varargs_to_par

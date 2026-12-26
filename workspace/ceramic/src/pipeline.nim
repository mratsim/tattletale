# Tattletale
# Copyright (c) 2026 Mamy André-Ratsimbazafy
# Licensed and distributed under either of
#   * MIT license (license terms in the root directory or at http://opensource.org/licenses/MIT).
#   * Apache v2 license (license terms in the root directory or at http://www.apache.org/licenses/LICENSE-2.0).
# at your option. This file may not be copied, modified, or distributed except according to those terms.

## Pipeline layer public surface.
##
## - `pipelined`: staged fill, steady state and drain over a reduction range
## - `copy`: staged-tensor tile copy with chunk map, predication and zero-fill
## - `stageView`: aligned TensorView over word-backed `{.smem.}` storage

import ./pipeline/sections
import ./pipeline/copy
import ./pipeline/schedule

export sections, copy, schedule

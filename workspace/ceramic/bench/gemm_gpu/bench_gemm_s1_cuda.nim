# Run:
#   nim c -r -d:release --outdir:build/bench workspace/ceramic/bench/gemm_gpu/bench_gemm_s1_cuda.nim
#
# Measures the bench-only stages = 1 serial control from `bench_kernel_gemm_smem_s1.nim`:
#   - default: bf16 inputs, bf16 output, fp32 accumulation
#   - --f32out: bf16 inputs, f32 output (apples-to-apples with the original kernel)

import std/[os, strutils]
import workspace/crucible
import workspace/ceramic/bench/gemm_gpu/bench_gemm_template

const ProblemSizes = [256, 512, 1024, 2048, 4096]

proc main() =
  var engine = newEngine(runCuda)
  var wanted: seq[int]
  var f32Out = false
  for p in commandLineParams():
    if p == "--f32out":
      f32Out = true
    else:
      wanted.add parseInt(p)
  separator()
  for mnk in ProblemSizes:
    if wanted.len == 0 or mnk in wanted:
      let iters = if mnk >= 4096: 20 elif mnk >= 2048: 100 else: 1000
      if f32Out:
        discard benchS1F32Out(engine, mnk, mnk, mnk, iters)
      else:
        discard benchS1Bf16Out(engine, mnk, mnk, mnk, iters)
      separator()
  separator()

when isMainModule:
  main()

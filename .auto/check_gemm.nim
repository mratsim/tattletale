## Correctness test for the staged CUDA GEMM over regular and ragged shapes.
import std/[math]
import workspace/crucible
import ./gemm_harness

const Cases = [
  (M: 32, N: 32, K: 16),
  (M: 65, N: 37, K: 49),
  (M: 128, N: 128, K: 64),
  (M: 256, N: 192, K: 128),
  (M: 2048, N: 2048, K: 16)]

proc reference(a, b: distinct TensorView, M, N, K: int): seq[float32] =
  result = newSeq[float32](M * N)
  for m in 0 ..< M:
    for n in 0 ..< N:
      var acc = 0.0'f32
      for k in 0 ..< K:
        acc += to(a[m, k], float32) * to(b[n, k], float32)
      result[m * N + n] = acc

proc main() =
  var engine = newEngine(runCuda)
  for cs in Cases:
    let (M, N, K) = (cs.M, cs.N, cs.K)
    let one = 1
    var
      aHost = makeHostTensor(bfloat16, (M, K), (K, one))
      bHost = makeHostTensor(bfloat16, (N, K), (K, one))
      dHost = makeHostTensor(bfloat16, (M, N), (N, one))
    fillInputs(aHost.view(), bHost.view(), M, N, K)
    let aDev = engine.bridge(aHost)
    let bDev = engine.bridge(bHost)
    let dDev = engine.bridge(dHost)
    launchSmem(engine, dDev, aDev, bDev, M, N, K, 1)
    engine.copyToHostFromDevice(dHost.data.toOpenArray(0, dHost.len - 1), dDev.data)
    let expected = reference(aHost.view(), bHost.view(), M, N, K)
    var maxAbs = 0.0'f32
    for i in 0 ..< M * N:
      let got = to(dHost.data[i], float32)
      let diff = abs(got - expected[i])
      maxAbs = max(maxAbs, diff)
      if diff > 0.02'f32 + 0.02'f32 * abs(expected[i]):
        doAssert false, "check_gemm mismatch at " & $(i div N) & "," & $(i mod N) &
          " M/N/K " & $M & "/" & $N & "/" & $K & " got " & $got & " expected " & $expected[i]
    echo "check_gemm ", M, "x", N, "x", K, " OK maxAbs=", maxAbs

main()

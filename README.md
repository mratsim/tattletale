# Tattletale

![Tattletale-banner](media/tattletale-banner.png)
*Tattletale: a high-performance GPU kernels, scientific computing and LLM inference engine project.*

See motivation and MVP goals at https://github.com/mratsim/tattletale/issues/1

See also a presentation made to Compute! Paris 2026:
[Presentations/2026-11-06 - Compute Paris 2026.pdf](<./Presentations/2026-11-06 - Compute Paris 2026.pdf>)

Tattletale provides composable primitives built on top of each other:

| Primitive | Description |
|---|---|
| Ceramic tile programming model | Write fast complex GPU kernels in small code. 70 LOC of tile algebra reaches the same perf as 700 LOC of MLX on Apple hardware |
| Ceramic cross-backend CuTe/Cutlass Layout Algebra | Ergonomic implementation for models that do not fit the tile paradigm |
| Crucible codegen | GPU kernel codegen at compile-time or runtime from Nim. Backends: C with tuned threadpool, Cuda, GLSL and SPIR-V for Vulkan, HLSL for DirectX 12, Metal, OpenCL, WebGPU for in-browser kernels |
| Tensorcery | Tensor library built on tiles and layout algebra |
| toktoktok | Zero-alloc in hot path tokenizer 3~4x faster than HF transformers and tiktoken |
| chattyninja | Almost zero-alloc in hot path chat template processor |

TL DR of goals (README-driven development):

| Goal | Description |
|---|---|
| High-performance LLM inference | Concurrent queries, 1M+ context per query, low latency |
| Embeddable | Single-binary, callable from C, C++, Rust, Python. Minimal friction, deployable without 6+ hours compilation and taming Python dependencies |
| Maintainable and easy to extend | |
| Multi-hardware multi-OS | |
| Formal verification | |
| Multi-modality | Audio and Image input |
| Diffusion models support | |
| First class EXL3 quantization | SOTA quantization in 2026 with random Welsh-Hadamard transforms, trellis and LatticeCodebooks |

Coming soon:
  - GPU kernel -> Lean 4 codegen for formal verification.
  - source-level compile-time auto-differentiation

Killer apps:
- Being an engine embeddable in a game that can handle parallel NPC dialogs and actions
- Text + Audio + Video assistant on desktop and phone with concurrent agents handling

Stretch goal because it's fun: compiling Nvidia TileIR on any backend, i.e. make the Crucible have 2 frontend, Nim and Nvidia TileIR

## Quick start

Save the file as `example.nim` and compile from the repository root.

```nim
{.experimental: "views".}
import workspace/crucible
import workspace/ceramic
import workspace/tensorcery

let a = [1.0f32, 2.0, 3.0, 4.0].toTensor([2, 2], runMetal)
let b = [5.0f32, 6.0, 7.0, 8.0].toTensor([2, 2], runMetal)
let c = a.matmul(b)
let expected = [19.0f32, 22.0, 43.0, 50.0].toTensor([2, 2], runMetal)
echo c.allClose(expected)
```

Compile and run:

```
nim c -d:release --path:. -r example.nim
```

## Highlights

- Promising performance with very high-level approach (50LOC for matmul) based on tile algebra implemented on top of CuTe Layout Algebra:

  | M = N = K | Tattletale/Ceramic 32×32×16 fp16 | Apple MLX steel (Tensor core API) 64×64×16 | Apple MLX NAX (Neural Accelerator API) 64×64×256 |
  |----------:|-----------------------:|-------------------:|------------------:|
  |       256 |                 1.21  |              1.09  |             1.00  |
  |       512 |                 5.32  |              4.36  |             5.17  |
  |      1024 |                11.09  |             11.15  |            11.67  |
  |      2048 |                12.21  |             13.00  |            12.48  |
  |      4096 |                12.85  |             13.29  |            12.83  |

  *Apple M4 Max, Metal, fp16 inputs / fp32 accumulate, TFlops = 2·M·N·K / time.*

  [[Crucible/Ceramic] Fix lowering of struct containing pointers - Fix GEMM bench: 99% 🔥 vs Apple MLX and Apple Neural Accelerator (NAX) - #140](https://github.com/mratsim/tattletale/pull/140)

- CuTe Layout Algebra port and tile model. Jagged attention with vllm-like pages and sliding-window attention matches MLX with 7x less code
  <details><summary>Jagged attention</summary>

  ```nim
  proc jagged_attn_fwd*(
      o, q, k_pool, v_pool: distinct TensorView,
      q_offsets: distinct TensorView,
      kv: JaggedKv,
      scale: float32, layer, H, Nkv: int,
      page_size, D: static int,
      windowed: static bool = false, windowSize: int = low(int32),
      mmaQK: static TiledMma) =
    ## Online softmax: each KV block of the segment's pages rescales the running
    ## O and token sum by exp2(m_prev - m), a windowed launch masks the KV tokens
    ## more than windowSize - 1 below each query's band and skips the tiles
    ## entirely below the window.
    ##
    ## - launch dims: (q token blocks, H, num_seqs), 32 lanes
    ## - the kernel grid-strides the linearized (q block, head, segment) tiles,
    ##   a wider grid only adds idle threadgroups
    static: doAssert mmaQK.atom.getThreadCount() == getLaneWidth(),
      "jagged attention: one simdgroup per threadgroup, the atom must cover the lanes"
    static: doAssert page_size mod mmaQK.NT == 0,
      "jagged attention: a kv tile's tokens must lie inside one page"

    const
      mt = mmaQK.MT
      nt = mmaQK.NT
      qkMma = tiledMma(float32, q.T, k_pool.T, mt, nt, D)
      pvMma = tiledMma(float32, q.T, v_pool.T, mt, D, nt)
      qMap  = qkMma.getThreadValueMap(opA)       # Q
      kMap  = qkMma.getThreadValueMap(opB)       # K: (S, Dk) storage, (N, K) view
      vMap  = pvMma.getThreadValueMap(opB)       # Vᵀ: (Dv, S) storage, (N, K) view
      oMap  = pvMma.getThreadValueMap(opC)
      qkMap = qkMma.getThreadValueMap(opC)       # scores: band cut
      qkCLayout = qkMma.getMmaLayout(opC)        # S tile, per lane
      pvCLayout = pvMma.getMmaLayout(opC)        # O tile, per lane
      rowStatsL = reducedLayout(qkMap.layout, 1)

    let qMul = scale * Log2e                     # exp2 shape of the softmax

    let thrID = getLocalThreadID()
    # Flat grid-stride over (q slot, head, segment), x-major, the contracted grid's
    # tiles covered once, a wider grid only adds idle threadgroups
    let
      qW = get_num_groups(0)
      hW = get_num_groups(1)
    for tileID in countup(getLocalTileID(getGridSize()), getGridSize() - 1, getGridSize()):
      let
        qSlot = tileID mod qW
        head = (tileID div qW) mod hW
        segId = tileID div (qW * hW)

      let
        q0: int = q_offsets.data[segId]
        qLen = q_offsets.data[segId + 1] - q0
        kvLen: int = kv.seqlens[segId]
        # decode (q_len = 1) attends cached tokens only, prefill (q_len >= 2) also attends the new tokens, one token more per q token
        decodeAdj = (if qLen == 1: 1 else: 0)
        cachedLen = kvLen - qLen + decodeAdj
        totalK = cachedLen + qLen - decodeAdj
        bandBase = cachedLen - decodeAdj
        # KV loop bounds: the segment's pages and the query tiles cap the walk
        pageBlocks = totalK.round_multiple_up(page_size) div nt
        kvHead = head div (H div Nkv)
        qBlocks = qLen.ceil_div(mt)
      # Per-head q/o tokens:
      # - [q0, q0 + qLen) of the packed (num_qo_tokens, H, D) tensors.
      # - Loads/stores past qLen are padded/dropped.
      let
        segQ = q(q0 ..< q0 + qLen, head, _)
        segO = o(q0 ..< q0 + qLen, head, _)

      var
        qReg: tile(q.T, qkMma.getMmaLayout(opA))    # (mt, D)
        qk = zeros(tile(float32, qkCLayout))        # S = Q·Kᵀ scores, (mt × nt)

      # Each workgroup starts at its own query tile and steps by the grid width,
      # so a grid smaller than the tile count still covers every tile
      for qBlock in countup(qSlot, qBlocks - 1, qW):
        # Per-tile softmax state: a workgroup runs several tiles when the grid
        # is smaller than the tile count
        var
          mI = finiteFloor(tile(float32, rowStatsL))  # running max over keys, (mt × 1)
            # k_tile_sdpa's finite-floor init: with bandBase >= 0 the first tile always contains the attended kPos 0
          lI = zeros(tile(float32, rowStatsL))        # running attention-weight sum, (mt × 1)
          acc = zeros(tile(float32, pvCLayout))       # (mt × D) accumulator
        let
          q0Local = qBlock * mt
          lastKey = (if cachedLen + q0Local + (mt - 1) < totalK - 1:
                      cachedLen + q0Local + (mt - 1)
                    else:
                      totalK - 1)
          lastAttBlock = lastKey div nt + 1
          kvBlocks = (if pageBlocks < lastAttBlock: pageBlocks else: lastAttBlock)
          # kvStart skips the tiles entirely below the window's left edge
          kvStart = (when windowed:
                      max(0, (bandBase + q0Local - windowSize + 1) div nt)
                    else:
                      0)
        qReg.load(segQ, qMap, thrID, (qBlock, 0))

        for kvBlk in kvStart ..< kvBlocks:
          let
            kvPos = kvBlk * nt
            pageIdx = kvPos div page_size
            inPage = kvPos - pageIdx * page_size
            pageId: int = kv.indices[kv.offsets[segId] + pageIdx]
            # Bounds at the covered tokens: a 0·NaN from the garbage tail would poison the P·V mma.
            covered = min(nt, kvLen - kvPos)
            # K subview: (covered, D) over the token stride
            # V subview: the transposed slab view (D, covered) that the P·V mma reads as Vᵀ
            vK = k_pool(pageId, layer, inPage ..< inPage + covered, kvHead, _)
            vV = v_pool(pageId, layer, inPage ..< inPage + covered, kvHead, _)
                  .transpose(0, 1)

          var kReg: tile(k_pool.T, qkMma.getMmaLayout(opB))  # (nt, D)
          kReg.load(vK, kMap, thrID, (0, 0))
          qk.fillWith(0'f32)
          qkMma.atom.gemm_tile(qk, qReg, kReg, qk)   # S = Q·Kᵀ   (MMA 1)

          qk *= qMul                                 # scale, before the band cut

          qk.applyAttentionMask(qkCLayout, qkMap, thrID, q0Local, kvPos):
            kPos > bandBase + qPos or
            (when windowed:
              kPos < bandBase + qPos - windowSize + 1
            else:
              false)

          var mIj: tile(float32, rowStatsL)
          mIj.max(qk, axis = 1, qkMap)
          mIj = max(mI, mIj)                         # merge into the running max
          var alpha: tile(float32, rowStatsL)        # rescale factor (mt × 1)
          alpha = mI - mIj
          alpha.exp2()
          mI = mIj
          qk -.= mIj
          qk.exp2()
          lI *= alpha                                # attention-weight-sum rescale
          var lIj: tile(float32, rowStatsL)          # (mt × 1) attention-weight sum
          lIj.sum(qk, axis = 1, qkMap)
          lI += lIj

          let p = qk.downcast(q.T)                   # P.to(q.T), layout preserved
          acc *.= alpha                              # (mt × D) *.= (mt × 1)
          var vReg: tile(v_pool.T, pvMma.getMmaLayout(opB))  # (D, nt), B operand of MMA 2
          vReg.load(vV, vMap, thrID, (0, 0))
          pvMma.atom.gemm_tile(acc, p, vReg, acc)    # O += P·V   (MMA 2)

        acc /.= lI                                   # (mt × D) /.= (mt × 1)
        segO.store(acc.downcast(o.T), oMap, thrID, (qBlock, 0))
  ```

  </details>

- Embeddable, dependencies on drivers and LibTorch.
  There is a LibTorch C++ dependency being phased out and beign replaced by a written from scratch Tensor library

- Bidirectional Python, C, C++ integration:
  - Nim can call Python and Python can call Nim\
    https://github.com/mratsim/tattletale/blob/9975f37/workspace/libtorch/tests/python_integration/test_tensor_bridge.nim#L25-L85
  - Nim can call C/C++ and C/C++ can call Nim (by virtue of compiling to C/C++ as an intermediate language).

- Nim -> C (with high-performance threadpool), Cuda, OpenCL, Metal, Vulkan, WebGPU compiler implemented in Nim macros.

- IntrusiveAttention uses a PagedRadixTrie on intrusive WAVL-tree for guaranteed worst-case latency. No rebuilding, rehashing or tombstones
  ~50ns+O(memory bandwidth) for prefix matching at any fan-out or depth
  Handles 100K+ cached requests on one machine
  Partial formal verification in Lean4
  - https://github.com/mratsim/tattletale/blob/dbb44dd/workspace/transformers/src/stateful/kvcache.nim
  - https://github.com/mratsim/tattletale/blob/dbb44dd/workspace/transformers/src/stateful/kvcache.lean

- EXL3 quant support, highest quality quantization scheme using random Hadamard rotations, trellis and LatticeCodebooks.

## Future highlights

- No more libTorch dependencies, let's write my yet-another-tensor library in Nim
  - [[Design] Tensorcery: Migrating away from libtorch](https://github.com/mratsim/tattletale/issues/111)
  - [[Design] Ceramic tile algebra & Tensorcery tensor library #127
](https://github.com/mratsim/tattletale/issues/127)

## Documentation

- [`ARCHITECTURE.md`](ARCHITECTURE.md): layer stack, data flow, repo layout, extension points.
- [`workspace/README.md`](workspace/README.md): per-project catalog of the sub-projects.

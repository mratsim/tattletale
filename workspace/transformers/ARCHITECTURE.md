# Transformers — Architecture

## Position in the stack

The `workspace/transformers` package implements the inference engine.
It builds from lower-level libraries of the Tattletale monorepo.
It consumes public APIs and does not depend on internals.

| Concern | Library | Role |
|---------|---------|------|
| Tensors / device | `workspace/libtorch` | `Tensor` type, CUDA/CPU device, tensor ops |
| Tokenizer | `workspace/toktoktok` | `BPETokenizer` encode/decode |
| Model I/O | `workspace/safetensors` | weight loading / deserialization |
| Kernels | `workspace/positron` | e.g. Hadamard transforms for EXL3 |

`workspace/transformers/transformers.nim` is the public entry point, it imports and re-exports
`src/models.nim`, so consuming code imports `workspace/transformers` and nothing else.

## Structural overview

```mermaid
flowchart LR
    subgraph Load
        A["config.json + safetensors"] --> B["loadModel"]
        B --> C["ModelRegistry dispatch"]
        C --> D["qwen3 model build"]
    end
    subgraph Generate
        E["prompt"] --> F["BPETokenizer.encode"]
        F --> G["Orchestrator.startSequence"]
        G --> H["PREFILL"]
        H --> I["sample"]
        I --> J{"decode loop"}
        J --> K["Orchestrator.decodeStep"]
        K --> L["forward single token"]
        L --> I
        J --> N["BPETokenizer.decodeToString"]
    end
    subgraph Stack
        H2["Embedding"] --> R["TransformerDecodeLayer"]
        R --> O["RMSNorm"]
        O --> P["RopeGQAttention"]
        P --> Q["GatedDenseFFN"]
        Q --> S["LMHead"]
    end
    P --> KV[("KV cache")]
    KV --> P
    L --> Stack
    H --> Stack
    C --> S
```

## Annotated tree

```
workspace/transformers/
├── transformers.nim
├── transformers.nimble
├── src/
│   ├── models.nim
│   ├── models/
│   │   ├── all_interfaces.nim
│   │   ├── all_reexports.nim
│   │   └── qwen3.nim
│   ├── layers.nim
│   ├── layers/
│   │   ├── embedding.nim
│   │   ├── linear.nim
│   │   ├── lmhead.nim
│   │   ├── ffn.nim
│   │   ├── norm.nim
│   │   ├── rope.nim
│   │   ├── decoder_layers.nim
│   │   └── attn_ssm/grouped_query_attention.nim
│   ├── quantizations/
│   │   ├── exl3.nim
│   │   ├── exl3_codecs.nim
│   │   ├── datatypes.nim
│   │   └── unquantized_codecs.nim
│   ├── samplers.nim
│   ├── deserialization.nim
│   └── stateful/
│       ├── inference_context.nim
│       ├── kvcache.nim
│       ├── kvcache.lean
│       ├── orchestrator.nim
│       ├── page_pool.nim
│       └── stateful_testutils.nim
└── tests/
```

## Data-flow walkthrough

1. Load and tokenize.
   `loadModel` parses `config.json` and dispatches via `ModelRegistry`.
   `deserialization.nim` loads safetensors weights into a `Model`.
   `generate` encodes the prompt with `BPETokenizer` and produces token ids.

2. Orchestrate and prefill.
   `Orchestrator` owns KV cache and page pool.
   `startSequence` allocates pages and tracks `kv_position`.
   Prompt forwards through the layer stack to `LMHead` and `kv_position` updates after prefill.

3. Decode loop.
   `decodeStep` advances KV offset, runs single-token forward, and `sample` picks a token.
   `kv_position` advances after forward to keep the write offset prior.
   The loop ends on EOS or on `maxTokens`/`maxCtx`.

4. Decode.
   Accumulated ids decode back to a string.

## KV cache design

The cache is `src/stateful/kvcache.nim` and is a PagedRadixTrie with path compression and 256-token pages.

Key properties:

* No hashmaps. Hashmaps add compute and forbid early exit.
* No global heap eviction. Eviction uses statistics after `graftPages`.
* WAVL tree is an LPM index. Comparator returns signed mismatch position.

The Lean 4 formalization spans `src/stateful/kvcache.lean`, `formalities/kvcache.lean` and `formalities/wavl_tree.lean`.
It partially verifies the design.

Attention copies page KV into contiguous views via `copyFrom` in `src/layers/attn_ssm/grouped_query_attention.nim`.

## Extension points

* Additional architectures. Add a model module under `src/models/` that implements the `Model` iface and registers in `ModelRegistry`.
* Additional quantization schemes. Add codecs under `src/quantizations/` and wire them into layers. Linear includes an EXL3-quantized path.
* Additional layer types. Add the type to `src/layers/` and to the `Layer` union in `src/layers.nim`.
* Sampling strategies. Replace or extend `sample` in `src/samplers.nim`.

* Cache and attention. `Orchestrator` and `KVCache` integrate page lifecycle and prefix matching.

### Extension points require tests

A new architecture, layer, or codec requires a test tree.

* generators per fixture tier in `tests/testgen/`
* suites: fixture-replay tiers and analytic suites
* assert surface `assertStats` / `assertArgMax` in `tests/harness/README.md`

The full recipe lives in the testing skill with `tests/README.md`.

Skipped recipes fail the commit.

The `tests/linters/` checks flag generators outside the naming scheme, fixtures over size caps, and suites off the assert surface.

## Related docs

* `README.md`, capabilities, WIP status, build/run
* `docs/DESIGN.md`, design principles, stateless forward
* `AGENTS.md`, monorepo build/test/lint conventions
* root `README.md` and `AGENTS.md`, project goals

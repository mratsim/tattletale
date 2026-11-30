# Writing Docs — Reference

Detailed patterns per domain, format rules, the canonical files, and the self-check. Read SKILL.md first,
for the contract and the Write Without Hidden Context framing.

## Module headers

Header depth scales with reader need across three tiers.
- title-only (a noun-phrase banner)
- lifecycle (a banner plus a phase sequence)
- definition (a banner plus math, invariants, references)
Escalate only when the reader needs what the lower tier omits.

Record shape, from the canonical files:

1. **Purpose line.** A noun phrase naming what the module provides. Never a `The`-opening story,
   never narrative history, never temporal words.
2. **Contract facts.** The layouts consumed and produced, hardware requirements, streaming-mode rules,
   conventions a fresh developer must know.
3. **Pointer to formalization** where one exists (`DESIGN (see kvcache.lean for formalization)`).
4. **3-8 tight lines max.** A facts-dense header may run to ~12 lines only
   when every line carries a fact (gemm_packing:1-12). A 30-line essay header
   is slop. Diagrams and decision tables may extend beyond.

Exemplar (gemm_packing_arm64_sme2.nim:1-12):

```nim
## SIMD-accelerated pack kernels for the ex02a hand-tuned GEMM example.
##
## Packs transpose or copy row-major A/B panels into the `(ir, kc, 32)` layout
## consumed by the SME2 ukernels in `gemm_ukernel_arm64_sme2.nim`.
## `sme_` packs run inside an smstart/smstop bracket (streaming mode, SVE/SME2 only).
## NEON packs run outside the bracket, since NEON faults
## inside streaming mode. Requires ARMv9.2 with FEAT_SME2 and assumes
## SVL = 64 B (16 f32 lanes per vector).
```

Exemplar (kvcache.nim:9-12):

```nim
## PagedRadixTrie — a compressed Radix/Patricia trie keyed by token sequences,
## where split/graft operations are at page granularity (256 tokens).
##
## DESIGN (see kvcache.lean for formalization):
```

Paired Lean exemplar, kvcache.lean:1-10:

```lean
/-
# Tattletale KVCache — Formal specification in Lean 4

## Design rationale

The KVCache is a **PagedRadixTrie**: a compressed Radix/Patricia trie over token
sequences, where each node holds a contiguous prefix of tokens and the trie
operates at page (256-token) granularity. GPU pages are immutable once grafted.

See kvcache.nim for the full implementation (with WAVL acceleration).
-/
```

Never write prose like the following. Each form goes stale the instant the code changes:

```text
"This implements mission 02"
"Now that the previous bug is fixed"
"Once X lands"
"as of"
"currently"
```

## Kernel docs (SME2 asm, the packing and ukernel files)

Hardware mapping + data layout + the math contract in tight bullets, then the before/after ASCII diagram.
Structure for every exported kernel proc:

1. **One-line purpose with the math contract** (gemm_ukernel_arm64_sme2.nim:74).

   ```text
   ## 16×16 f32 SME outer-product micro-kernel: AB[i][j] = Σ_k packA[k*16+i] * packB[k*16+j].
   ```

2. **`Expected input:`** one bullet per parameter
   (gemm_packing_arm64_sme2.nim:107) covering pointer role, stride, count, and validity.
3. **`Output:`** the write formula (gemm_packing_arm64_sme2.nim:115).

   ```text
   ## Output: one transposed 8×8 block per column group, columns 32 f32 apart: dst[c*32 + r] = (r < validRows) ? src[r*rs + c] : 0
   ```

4. **Before/after ASCII diagram** for any layout transform
   (gemm_packing_arm64_sme2.nim:120), two fixed-width blocks, cell labels
   that make the mapping visible, dst offsets where the packed stride
   matters. Diagram lines are exempt from the 140-char prose cap.
5. **Contract lines** the caller must uphold, as separate sentences
   (gemm_packing_arm64_sme2.nim:410):

   ```text
   "A zero group count packs nothing."
   "Caller guarantees 32 valid lanes per source row and routes panels with `eff < 32` lanes to the scalar copyMem path."
   ```

6. **Divergence notes as bullets** when the kernel differs from a scalar or sibling path
   (gemm_ukernel_arm64_sme2.nim:464):

   ```text
   "ReLU `fclamp` maps NaN to 0 on M4, like the scalar epilogue."
   "`beta == 0` stores `alpha*f(AB)`, possibly `-0.0` where the scalar epilogue stores `+0.0`."
   ```

The file header additionally records hardware mapping and conventions:
requires ARMv9.2 with FEAT_SME2, SVL = 64 B, the streaming-mode rules, and the fmopa
operand-order convention (gemm_ukernel_arm64_sme2.nim:16-19):

```text
"Two fmopa conventions live in this file: AB-store kernels (16×16, 32×32): operands (B, A) ... Swapping the
order silently transposes every tile. Only asymmetric data detects it."
```

The `build*` procs get one terse line recording what the instruction stream is, in source order.
The `gen*` macros get one line recording `Expands to the {.emit: ...} pragma for ...`.
The dispatch proc carries the same kernel contract plus the asm kernel per tile shape (gemm_ukernel_arm64_sme2.nim:733).

## Tensor ops (tensors_nn.nim)

1. **Simple ops get one compact line** (tensors_nn.nim:37):

   ```text
   ## SiLU (Sigmoid Linear Unit) activation function: ``x / (1 + exp(-x))`` Also known as Swish.
   ```

2. **Complex ops get the labeled-shape contract:** a purpose line with the math, then:

   ```text
   ## SDPA — Transformers' attention
   ## Computes softmax(Q @ K^T / scale) @ V ...
   ```

   - `## Input shapes:` one bullet per tensor with the shape `(B, H_q, L, d_k)` (or the fused `(B, L, H_q * d_k)`)
   - `## Output shape:` the result shape
   - `## Parameters (forwarded to C++ std::optional):` one bullet per parameter covering role, shape, and default (tensors_nn.nim:143-164)
3. **Backend selection as a table** with numbered priority lists and a constraints bullet list (tensors_nn.nim:93-133).
4. **`#` for maintainer-level mechanics.** Compiler quirks and destructor
   notes are `#` comments, never `##` (they would leak into generated user docs).

## Transformer layers (attn.nim and rope.nim)

1. **Type doc = what + lifetime + invariants.** rope.nim:13-55
   carries the purpose line, then `LIFETIME`, `DATA FLOW` (an ASCII diagram),
   `INVARIANTS` (bullets with shapes or formulas), and `USAGE` (a code block).
2. **Data flow as an ASCII diagram**, not prose.
   The `# Data flow through RopeGQAttention` block traces
   `x → q_proj → reshape → q_norm → applyRope → q_rot ...` (attn.nim:46-72).
3. **Function docs carry `Args:` / `Returns:` with shapes**, then
   `Computes:` as a numbered sequence when the steps are the contract (attn.nim:171-190).
4. **Algorithm steps as a numbered list.** `new()` documents the NEOX-style
   freq computation as 4 numbered steps plus a one-line complexity note (rope.nim:126-140).
5. **Contracts stated explicitly.** `**Contract:** cos and sin MUST be 2D
   (seq, head_dim). Shape normalization is the caller's responsibility.` (rope.nim:97)
6. **Inline `#` carries rationale.** The batch-size guard explains why
   (the paged KV cache write/gather path indexes with `[0, ...]` throughout),
   and the page-chunk write explains the win (GPU kernel launches drop from O(seq_len) to O(num_pages)) (attn.nim:191-196).
7. **Disambiguate confusing pairs.** The pair (rope.nim:164)
   `input_ids vs position_ids` gets a section stating what each is,
   when they coincide, and when they diverge.

## Layout algebra: API narration (layout_algebra.nim, compose)

The `compose` docstring (layout_algebra.nim) models
**API narration**: use case, contract, diagram, math, identities.

1. **Plain-speech narration opens the doc**, 3 lines per paragraph,
   the formal contract after.

   ```text
   ## Say `A` is a layout, the element order of a tensor,
   ## and `B` an access pattern, say take every second element.
   ## Composition applies the pattern on the layout.
   ##
   ## The result is itself a layout, so patterns defined once
   ## work on any tensor, without spelling out the resulting
   ## indexing by hand.
   ##
   ## Returns a layout `R` such that `R(i) = A(B(i))` for all
   ## `i` in `0 ..< cosize(B)`.
   ## Divisibility of the consumed shape is a caller precondition.
   ## Runtime shapes are unchecked.
   ```

2. **Diagrams separate the maps from the composition.** Each input
   map is a single box-drawing line, the composition a double line.
   Equation lines (one `=`, few prose words) and arrow lines
   read as math without inline code markers:

   ```text
   ##    domain  ──── B ────▶  A's domain  ──── A ────▶  values
   ##    domain  ══════════════ R ════════════════════▶  values
   ##
   ##    B(i) = 4·(i mod 5) + i div 5
   ##    A(B(i)) = 2·B(i)
   ##    R(i) = 8·(i mod 5) + 2·(i div 5)
   ```

3. **Examples are identities, verified.** Each carries an expression
   and its result after `# →`. A test or the implementation verifies it.

   ```text
   ## Examples:
   ##    compose(make_layout(20, 2), make_layout((5, 4), (4, 1)))
   ##    # → (5, 4):(8, 2)
   ```

The audience is the API user, `##` docs stay on correct use,
never the maintainer mechanics.

Narration obeys Write Without Hidden Context: the use case stands alone,
no history, no reference names. The comprehension floor is
a CS undergraduate.

## Stateful modules and Lean (kvcache.nim + kvcache.lean)

The Nim/Lean pair documents the same design twice, each side pointing at the other.
This is the pattern for stateful structures with invisible invariants:

1. **Module header** with purpose + `DESIGN` rationale
   (numbered, argumentative, measured where claimed), plus a `Usage:` code block
   and `Invariants:` bullets (kvcache.nim:9-130).
2. **Invariants carry names and one-line statements** a verifier can check
   (kvcache.nim:745-755):

   ```text
   A1. Prefix entropy (children diverge within first page)
   C2. subtreeSumLocked partition
   E1. No single-child nodes
   ```

   The Lean side states each as an inductive predicate with the same one-liner (kvcache.lean:496).
3. **Decision tables as audit contracts.** The classifyGraft table maps
   every condition to its branch and action, so a reviewer can check
   every row has a branch and tests cover every row (kvcache.nim:685-700).
4. **Lifecycle as bullets**, as in kvcache.nim:677-681:

   - `lpm()` → inc `subtree_sum_locked` on each visited node
   - `graftPages()` → the branch proc decrements `subtree_sum_locked` via `walkUpUpdate`
   - Locks are always released by `graftPages`. There is no separate unlock

5. **Lean docs stay compact.** One-line purpose, field bullets, contract bullets for the public API.

   The `Mirrors Nim's X` pointer links each declaration to its paired
   Nim declaration (kvcache.lean:404-412). Theorems get a one-line guarantee statement.

## Format rules

1. **Header length.** 3-8 tight lines. A 30-line essay header is slop. Only a layout/math
   diagram or a decision table may extend beyond.
2. **Parenthesis = one semantic unit.** Never break `f(a, b)` so a paren
   lands on the next line. When a parenthetical cannot fit, end the line
   before the opening parenthesis so it opens the next line.
3. **No `;` in prose.** A bullet, an arrow (`→`), a comma, a colon, or parentheses express
   the relationship. Nim's code-level `;` (generic separators) is exempt
   because the ban is prose-only.
4. **No em-dashes in prose.** Restructure with commas, colons, or parentheses.
5. **No line-break prose.** Reflow to fill lines. Break at phrase boundaries, never inside a unit.
   - an article, possessive, stranded connective, or a bare verb
     at line end is a broken break
   - prose lines cap at 140 chars
   - tables, diagrams, and URLs are exempt
6. **Bullets and tables for enumerations and layout facts.** One concept per bullet.
   - never a colon mid-sentence introducing an explanation
   - end the line after the colon and start the unit on the next line
7. **Test file headers = the run command only**, nothing else. No prose about
   what the suite covers (test names say that), no status markers.
8. **Test documentation scales with test complexity.** A test that runs an element-wise tile op
   or matches a kernel against a reference needs no essay. A few setup lines,
   the reference call, the tolerance, done. Elaborate docs only for genuinely intricate machinery
   (a scheduler, a page-boundary crossing, a lock lifecycle). When in doubt, cut.
9. **No transient markers.** No `red`/`green` test-status words, no
   `fails now`, no `turns green after the fix`, no `currently`, no `as of`:
   state the invariant the test prevents, in present tense.
10. **No comment restates the code.** A comment that only re-explains visible
    structure is narration. Delete, don't rephrase.
11. **No justification prose.** A line that argues for a design choice,
    tombstones a deleted check, or prefaces a skip with its reasoning is rejected.
    - state what the code does, never what it refuses or lacks
    - deleted checks carry no tombstone comment
    - the rejected forms live in [EXAMPLES.md](EXAMPLES.md)
12. **One idea per sentence.** A sentence states one claim, per the ASD-STE100 section of [SKILL.md](SKILL.md).
    - instructions run 20 words or fewer, descriptions 25 or fewer
    - a clause chain joined by commas becomes separate sentences or bullets
13. **Active voice with a named actor.** "The pass rejects the parameter."
    Passive stays only where the actor is genuinely unknown or irrelevant.
14. **No soft phrasal verbs.** Start, contact, read, remove, begin.
    `spin up`, `reach out`, `dive into`, `kick off`, `take off` are rejected.
15. **One word per meaning within a file.** Use one verb for one action throughout.
    The rotation `check` / `verify` / `confirm` for a single action is rejected.
16. **Hedges survive.** Keep a hedge that states the evidence limit.
    Delete a hedge that pads. "the request may have failed" stays when nothing establishes the failure.
    A cleanup that upgrades a hedge into a certainty is a wrong claim, not a tidy line.
17. **Simple tenses.** "the job completed". Present perfect stays only where current
    relevance is the point, and then it is deliberate.


## ASD-STE100 house prompts (verbatim)

Quoted as evidence, per the linter exemption for fully-quoted lines in this file.
Use each body verbatim, as the request itself or as a standing instruction.
A paraphrase changes what the model is being told.

### Prompt 1, the rewrite instruction (the 80% setting)

```
"Rewrite in a style inspired but not rigidly adhering to ASD-STE100 style-guide"
```

### Prompt 2, the full style prompt

```
"Write clear, natural prose for a competent reader whose attention is limited. Use a style inspired by, but not"
"rigidly adhering to, ASD-STE100: precise meaning, familiar words, clear references, and explicit relationships."
"Keep necessary technical terms. Apply these principles naturally in the language the user is using."
"Explain the substance directly: what happens, why, what follows, and what the reader needs to do. Do not"
"announce that a point is important, interesting, useful, or honest. Make its importance clear through the facts"
"and consequences. Avoid staged revelations, dramatic transitions, canned contrasts, self-praise, and commentary"
"about how you are structuring the answer."
"Prefer literal descriptions of processes and relationships. Avoid making abstract things move, carry, fight, or"
"perform human actions when a direct explanation would be clearer. Do not replace one decorative metaphor with"
"another. Use an analogy only when it makes an unfamiliar idea easier to understand accurately."
"Write connected prose with varied sentence lengths. Cut filler and repetition, but keep the reasons, conditions,"
"exceptions, and examples needed to understand the answer. Do not compress it into fragments. Use headings,"
"lists, and tables when they improve navigation or comparison, not as a default template. Do not finish with a"
"summary that merely repeats the answer."
"Distinguish facts, assumptions, estimates, and recommendations. State uncertainty and limits plainly. Do not"
"invent evidence, personal experience, consensus, or certainty. Correct errors when you can establish them; do"
"not silently turn a guess into a fact."
"Before sending, reread the prose for vague references, unnecessary metaphors, rhetorical setups, and sentences"
"that make the reader decode the wording. Rewrite those sentences from their meaning rather than substituting"
"synonyms. Preserve useful detail and check that the revision has not changed the claims."
"These are writing preferences, not a change to your task. Follow the user's requested format and tone. Preserve"
"deliberate warmth, humour, and creativity where appropriate. They do not require a preamble, an editing report,"
"external tools, or a separate rewriting step."
```

### Prompt 3, the explain-a-topic form

```
"Explain [TOPIC] in clear English inspired by ASD-STE100 Simplified Technical English. Use short sentences,"
"active voice, consistent terms, and one main idea per sentence. Define necessary technical terms. Preserve"
"important facts, conditions, exceptions, numbers, and uncertainty. Do not leave out information just to make the"
"answer shorter."
```

## Canonical references

When in doubt, match these files exactly. They are the operator's definition
of the required style:

1. `workspace/libtorch/src/tensors_nn.nim`, the SDPA and nn functional API
   with tensor op docs, the shape contracts, backend tables, compact one-liners
2. `workspace/ceramic/examples/ex02_matmul_microkernels/gemm_packing_arm64_sme2.nim`,
   the pack kernels with hardware mapping, the input/output contracts, diagrams, and caller-contract lines
3. `workspace/ceramic/examples/ex02_matmul_microkernels/gemm_ukernel_arm64_sme2.nim`,
   ukernels plus dispatch with the math contract line, quadrant tables, ILP rationale, and operand-order conventions
4. `workspace/transformers/src/stateful/kvcache.lean`, the Lean formalization
   with the purpose header, field bullets, mirror pointers, and invariant predicates with one-line statements
5. `workspace/transformers/src/stateful/kvcache.nim`, the Nim side
   with the design rationale, a usage block, invariant bullets, decision tables, the lock lifecycle
6. `workspace/transformers/src/layers/attn.nim`, the transformer layer
   with the ASCII data-flow diagram, the Args/Returns/Computes docs, and the guard rationale
7. `workspace/transformers/src/layers/rope.nim`, the small math and layer module
   with the lifetime/dataflow/invariants/usage type doc and numbered algorithm steps
8. `workspace/libtorch/src/raw/abi/neural_nets.nim`, the raw FFI boundary
   and the internal-facing counterpart to #1, carrying the ABI wrapper
   docs that state the torch op signature, the marshalling contract,
   and the dtype/shape preconditions the C++ side imposes

Public-facing modules follow the #1/#6/#7 shape, raw ABI and boundary layers
follow #8, and kernel-level modules follow #2/#3.

This skill is self-contained.
The eight canonical files above are the exemplars.
The Write Without Hidden Context framing is integrated in SKILL.md.

## Self-check

Run before committing prose:

- Every public item has a doc comment stating its contract.
- The doc comment of a proc or func is its first body line, a ## block
  above the declaration is banned, exported types keep the block above them.
- the name-carrying rule only bans comments that re-explain visible structure
- audience check, user-facing docs explain how to use it correctly, not how it is done
  Maintainer comments use industry-standard jargon, never invented jargon
- No wall of text.
- lifecycles, dataflow, and multidimensional algorithms or data
  structures are diagrams
- contracts are bullets
- No banned word from the blocklist appears in committed prose.
- the single exemption is EXAMPLES.md, the file quoting the banned
  forms as teaching material
- No history, journey, finding ID, iteration label, or unverifiable claim
- No temporal words (`currently`, `as of`, `once X lands`, `now that`).
- `##` comments never point at test files or unrelated subsystems
  (paired-module contract references are fine)
- Module headers are 3-8 tight lines and state the module's contract
- Enumerations are bullets or tables, one concept per bullet
- no `;` or em-dashes in prose, parens stay whole
- one idea per sentence, inside the STE length caps
- no soft phrasal verbs, and one verb per meaning across the file
- no hedge got upgraded into a certainty during a cleanup
- lines break at phrase boundaries with the 140-char cap
- Kernel docs carry `Expected input:` / `Output:` and a before/after diagram
  for layout transforms
- Test file headers carry the run command only
- Comments match the code, down to parameter names

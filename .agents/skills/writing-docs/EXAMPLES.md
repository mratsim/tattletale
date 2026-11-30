# Writing Docs — Examples

Banned vocabulary with replacements, and before/after pairs from actual slop
seen in this repo.

## Banned vocabulary (hard blocklist)

Campaign terms and test-theater metaphors that must NEVER appear in any
committed doc comment, module header, or prose. A reviewer greps for
these, so even a domain-legitimate use should be rephrased to the
replacement below. Terms ruled acceptable by the operator and removed
from this list: fingerprint (format names and prose), sentinel (the CS
term of art), harness, smoke.

| Banned | Replacement |
|---|---|
| `pin` / `pinned` | "verified against", "checked by", "locked" (never "pins behavior"). CUDA page-locked memory: write "page-locked", never "pinned" |
| `gate` / `gates` / `gating` (for tests) | "test", "check", "assert" — model-architecture names (gate.weight, sigmoid gate) are exempt |
| `draw` / `draws` (test/harness verb) | "read", "take", "use" |
| `bite` | "chunk", "step", "case" |
| `mission` (campaign phase label) | the module's real name or path ("ex02a", never "Mission 02") |
| `digest` (test-run summary sense) | "summary", "report" (the cryptographic sense stays: "Returns the SHA-256 digest" is canonical) |
| `mutation` (test-theater sense) | "change", "variation" |
| `RED` / `GREEN` (test-status theater) | never. State the invariant or behavior in present tense |
| `oracle` | "reference implementation" |
| `probe` | "test". Test files are `test_*.nim`, never "probes" |
| `deviation class` | describe the actual difference (ulps, bytes, layout) |
| `load-bearing` | every `-bearing` compound is banned ("load-bearing" → "essential", "necessary"; "value-bearing" → "containing values") |
| `seam` | "boundary", "interface", "edge" ("the seam between tiles" → "the boundary between tiles") |
| `-bearing` (any compound: "value-bearing", "call-bearing", "physics-bearing") | "containing X" or the construct's name ("the value-bearing slices" → "the slices containing values") |
| `physics` / `physics-bearing` (for numerical behavior) | "honest rounding", "rounding", "drift behavior" ("the physics-bearing slices" → "the slices with honest rounding") |
| `committed bytes` / `committed blob hashes` (invented compounds) | "recorded inputs", "recorded files", "recorded checksums" ("pure functions of committed bytes" → "deterministic ops on recorded inputs"). The plain word blob is fine, "frozen blobs" reads correctly |
| `tail-mass` / `tail mass` | "tail probability" (the standard statistics term for the scalar, probability beyond the top ranks; "tail distribution" would suggest a shape comparison). Applied to the on-disk key and identifiers too: "tail_probability", tailProbability, fkTailProbability |
| `arm` (test-variant sense: "CPU arm", "MPS arm", "forced-first-step arm") | "variant" or rephrase ("the CPU variant (reference device)", "the forced first step") |
| `rail` / `rails` (reference-path sense: "sequential rail", "KV page rails") | "reference", "reference path", "boundary reference" |
| `battery` (set-of-checks sense: "model battery", "battery log") | "checks", "suite"; "battery log results" → "the re-run results" |
| `wave` (campaign-phase sense: "re-record wave", "device-matrix wave") | "pass" ("re-record pass"), "work" ("device-matrix work") |
| `donor` (fixture-source sense: "fixture donor", "the same donor") | "recorded family", "recorded source" |
| `law` / `laws` (set-of-rules sense: "harness law", "fixture law") | "rule", "rule set", "contract" ("harness law" → "harness contract") |
| `lineage` | "from X", "descends from X", "the X-era form of the technique" ("ATM lineage" → "from ATM networks") |
| `substrate` | "base", "foundation", or the component's name ("continuation substrate" → "continuation base") |
| `extent` (shape/launch sense) | "size", "dims", or "bounds" ("padded extent" → "padded size", "launch extents" → "launch dims"). Vulkan `VkExtent3D` and CUDA API doc quotes keep the ABI's own name |
| `mode` (tuple/layout sense, ceramic only) | "dimension" — tuples and tensors have dimensions ("per-mode contribution" → "per-dimension contribution"). CuTe vocabulary leak; crucible and positron keep their own vocabulary |
| `recon` / `reconstructed` (bridge-arg sense) | "rebuilt argument", "the struct literal", "rebuilt from the leaf params" — say what the object is, not the operation that made it |
| `spell` / `spelled` (type-declaration sense) | "declared with type X", "typed as X" |
| `not name(s)` (the "X, not Y" justification: "compare types through the type system, not names") | state the required form plainly ("compare types through the type system; the string form is the banned shape"). The contrast clause narrates the design instead of stating the contract |

## Line-end hazards from the reflow scanner

The line-break checker rejects lines ending on more words than the doc
skill lists. Words seen flagged in review, in addition to the documented
stopwords: `both`, `own`. When a line would end on one, reflow it so the
line ends on a content noun or verb.

| Rejected line end | House style |
|---|---|
| "...the subject and committer date survive both" | "...the subject and committer date survive both events" |
| "...the report readable on its own" | "...the report self-contained" |

## Justification prose (lawyer speak)

A doc line that argues for a design choice, tombstones a deleted check,
or prefaces a skip with its justification is rejected on review. State
what the code does, never what it refuses, lacks, or why something is
absent. Real lines from this repo, all rejected:

| Rejected justification | House style |
|---|---|
| "The per-token top-8 routing index equality case drops here, because neither assert expresses a top-8 id list, and the routing weights record carries the routing coverage." | the tombstone comment is deleted outright, the kept check carries the coverage |
| "The stored K must differ from the raw k_proj output. That negative contrast case drops here, because neither assert expresses a must-differ comparison." | deleted, the suite states the cases it runs |
| "The decode fixture carries no stats sidecar, so the record comes off the fixture payload in-suite." | deleted, the in-suite recording call shows it |
| "The layer-3 payload carries no stats sidecar, its records come off the fixture." | deleted from the module header, no absent-capability notes |
| "The recorded intermediates accept zero drift, so no cross-device drift case applies and the suite skips." | the echo line alone: "cross-device replay is out of scope for this suite, skipping on <device>" |

## Agent verbs on non-agents

A type, a value, a text, or a name never refuses, keeps, stays, pairs, travels,
names, or lives. The subject of the verb is the code that acts (the pass, the
printer, the compiler) or the specification that rules (the spec, the row, the
table). A file, a row, a module, or a doc never "states" its contents: a file
declares, a row lists.

| Banned (agent verb on a non-agent) | House style |
|---|---|
| "`bfloat16` names no MSL type here, values travel as raw bits" | "no MSL type exists for bfloat16, the value emits as raw bits" |
| "`float16` keeps a first-class `half` identity" | "float16 has a first-class `half` identity, its conversions are plain native calls" |
| "`flavor` stays untyped so overload resolution never sees the body" | "`flavor` is untyped so overload resolution never sees the body" |
| "a const_mem local without an initializer refuses in the pass" | "the pass refuses a const_mem local without an initializer" |
| "a 16-bit float pair refuses on the printer wiring state" | "the printer refuses a 16-bit float pair on the wiring state" |
| "an unprovenanced integer names no storage" | "an unprovenanced integer has no storage, only the default device" |
| "openArray[T] travels as a span over the element type" | "the frontend passes openArray[T] as a span over the element type" |
| "the value lives in the type (phantom objects like Int[V])" | "the value is a phantom parameter of the type (phantom objects like Int[V])" |
| "targets_registry.nim states every family" | "targets_registry.nim declares every family" |
| "a scalar row states any subset of the cells" | "a scalar row lists any subset of the cells" |
| "a whole-vector coordinate read meets the printer's refusal, the flat thread index takes its canonical token, a name passes through" | the noun-soup poster child: every clause makes a value the actor of a human verb (meets, takes, passes) — rewrite in the arm's own terms ("whole-vector coordinate reads refuse; the thread index returns its token; other names return unchanged") or delete when the branches and refusal messages already say it |

## Controlled-language rewrites

From the ASD-STE100 section of [SKILL.md](SKILL.md). Each table gives the rejected form and the house form.

### Soft phrasal verbs

| Banned | House style |
|---|---|
| "spin up the job" | "start the job" |
| "reach out to the maintainer" | "contact the maintainer" |
| "dive into the trace" | "read the trace" |
| "kick off the pass" | "begin the pass" |
| "take off the guard" | "remove the guard" |
| "carry out a validation run" | "validate" |

### One word per meaning

The same action keeps one name across a file. Rotation makes the reader recount.

| Rotated | House style |
|---|---|
| "check the header, verify the footer, confirm the trailer" | "check the header, check the footer, check the trailer" |
| "emit, then output, then print the token" | one verb for one action, throughout the file |
| "utilize the arena, employ the pool" | "use the arena, use the pool" |

### Nominalization

| Banned | House style |
|---|---|
| "perform an analysis of the log" | "analyze the log" |
| "provide assistance to the caller" | "help the caller" |
| "make a comparison of the two layouts" | "compare the two layouts" |

### Hedges are content

Padding dies. A hedge that states the evidence limit survives, and upgrading it is a
reporting error, not a cleanup.

| Input | Wrong cleanup | House style |
|---|---|---|
| "the request may have failed" (no evidence of the failure) | "the request failed" | "the request may have failed" |
| "it is important to note that this may potentially help to improve throughput" | (kept, padded) | "this may improve throughput" |
| "the kernel is believed to be correct" | "the kernel is correct" | "the kernel matches the reference on the recorded fixtures" |
| "this should generally avoid reallocation" | "this avoids reallocation" | "this avoids reallocation on the prefill path, per the allocation counter" |

A claim gets its status label: verified, assumed, estimated, or recommended.
Never supply a cause, a frequency, or a mechanism the source did not state.

### Marketing adjectives

| Banned | House style |
|---|---|
| "seamless" | delete, or name the mechanism that removes the seam boundary |
| "robust" | name the cases it actually covers |
| "powerful", "cutting-edge", "effortless", "blazing-fast" | delete, or give the measurement |

## Before → after

From actual slop seen in this repo:

| Sloppy (banned) | House style |
|---|---|
| "the closed form emits per dimension" | "the direct (T):(d) divide emits per dimension" |
| "pinned by the probe's host mirror" | "verified against the host reference" |
| "probe gates cb2 with that deviation class" | "cb2 matches the CUDA-faithful rounding to within a few fp16 ulps" |
| "Missions 02/03 import this module" | "The ex02a microkernel examples import this module" |
| "the harness draws a sample from the fixture" | "the test reads a sample from the fixture" |
| "gates this check with RED until the fix" | "checks that the packed layout round-trips" |
| "the oracle emits the reference layout" | "the reference implementation emits the expected layout" |
| "smoke test covers the load path" | "sanity test covers the load path" |
| "a sentinel row marks the tile end" | "a marker row ends the tile" |
| "the tail-mass check catches the drift" | "the tail-probability check catches the drift" |
| "a pure function of committed bytes" | "a deterministic op on recorded inputs" |
| "the physics-bearing slices of the family" | "the slices of the family containing values" |
| "record-time drift physics differ per row class" | "drift behavior differs per row class" |

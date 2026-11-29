---
name: writing-docs
description: "Repository documentation contract for Tattletale: the required style for doc comments, module headers, inline comments, and any committed prose.
Use when writing or updating doc comments, module headers, inline comments, or any committed prose, and when de-sloping existing comments."
license: MIT
metadata:
  audience: developers
  workflow: documentation
---

# Writing Docs (Tattletale House Style)

## Golden rules

- Scale comment density with complexity.
  Simple code earns none, intricate contracts earn dense ones.
  
- No paraphrase comments on internal procs.
  A comment needs a usage contract, a design ruling, an external constraint, or non-trivial control flow.
  
- `##` docs serve users, `#` comments serve maintainers.
  A CS undergraduate is the comprehension floor.
  
- Write without hidden context.
  Rewrite any sentence that needs "you had to be there".
  

- Walls of text are hostile.
  Contracts become bullets, lifecycles and dataflow become diagrams.
  
- Write coursebook sentences.
  Every prose sentence has a subject and a verb.
  Titles, headers, and label bullets are exempt.
  
- No filler.
  Every clause must change reader behaviour.
  
- No invented actions.
  Only kernels and threads read.
  Bindings, slots, and descriptors never read.
  Write "the kernel loads the buffer", "the buffer is released".
  

- No subtitles and no X-not-Y relabels.
  A sentence ends at its clause.
  A trailing relabel restates the formula before it.
  
  Bad: `Core section, not an appendix`.

## Controlled language (ASD-STE100)

Use ASD-STE100 Simplified Technical English at 80% of the way.
House ruling adopts the style and drops the ~900-word approved dictionary.
The dictionary forces odd circumlocutions in technical prose.
Claim dictionary compliance nowhere.

### Modes

| Mode | Reader | Lexical | Length caps |
|---|---|---|---|
| Strict | Error strings, tool descriptions, prompts, inter-agent instructions | Enforced, one word per meaning | Enforced |
| STE-flavored | Committed prose, doc comments, module headers, reports, briefs, README text | Direction of travel only | Enforced |

### House prompts

House prompts live in [REFERENCE.md](REFERENCE.md), quoted verbatim.

- Prompt 1 requests the 80% rewrite when prose reads dense or hedged.
  
- Prompt 2 keeps language clean and removes model tells.
  
- Prompt 3 explains a topic.
  Its closing clause is non-negotiable: information is never dropped to shorten an answer.
  
  A compression that loses a condition, an exception, a number, or a hedge is wrong.

### Where the standard does not bind

- Creative, marketing, or persuasive text, where voice is the meaning.
  
- Vocabulary an external specification owns: `VkExtent3D` and CuTe keep their names.
  
- Deliberate warmth or humour in operator-facing text.
  

### Structural rules

| Rule | Required | Rejected |
|---|---|---|
| Active voice | "The pass rejects the parameter." | "The parameter is rejected." where an actor exists |
| One idea per sentence | "Open the file. Read line 3." | Clause chains joined by commas |
| Sentence length | 20 words for instructions, 25 for descriptions | Clause chains |
| Semicolons | Split into sentences or use a bullet | Any semicolon in prose |
| Phrasal verbs | "Remove the panel." "Start the job." | "Take off the panel." "Spin up the job." |
| Ellipsis | Keep subject, verb, and article explicit | "Files not backed up will be lost" |
| Noun stacks | Three words or fewer | "high pressure fuel pump inlet valve assembly" |
| One topic per paragraph | Six sentences or fewer | Multi-topic paragraphs |
| Lists for sequences | Bullets or numbers for three or more steps | A sequence buried in one sentence |
| Simple tenses | "the job completed" | "the job has completed" with unstated current relevance |

### Lexical rules

- One word per meaning inside one document.
  Rotating `check`, `verify`, `confirm` for one action makes the reader recount the nouns.
  
- Prefer the verb over the noun form.
  "Analyze the log" beats "perform an analysis of the log", which hides who acts.
  
- Keep necessary technical terms.
  Define each on first use.
  
- Marketing adjectives die unless a measurement backs them.
  Banned: `seamless`, `robust`, `powerful`, `cutting-edge`, `effortless`.
  

### Hedges

A hedge records how far the author's evidence reaches. Confidence is part of what a sentence asserts.

| Situation | Action |
|---|---|
| Evidence does not establish the outcome | Keep it: "the request may have failed" |
| Padding asserts nothing | Delete it: "it is important to note that this may potentially help to improve" → "this improves" |
| Status of a claim is unclear | Label it: verified, assumed, estimated, or recommended |
| A rewrite wants to supply a cause, frequency, or mechanism | Refuse it, the source stated none |

The `No filler` golden rule deletes padding, and it never promotes a hedge into a certainty.
The reconciliation lives in `engineering-discipline`.

## Contract

- What, not how.
  State what code does and contract it upholds.
  
- What, not how.
  Exception: narration of invisible strategy, dataflow, or lifecycle is legitimate.
  Examples are scheduler strategy, sync path with deadlock, concurrency, memory ordering, asm correctness.
  
- Contracts over narration: preconditions, postconditions, invariants, ownership, shapes, lifecycle.
  Enumerations and layout details are bullets or tables, one concept per bullet.
  
- State and prove non-obvious math.
  

- Never narrate the journey.
  Canonical documentation is a present-state specification, not a changelog.
  Replace stale claims instead of layering history.
  Chronology, rejected attempts, and retrospectives belong in historical documents.
  
- Documentation states the present system.
  
  Change-of-state verbs `stays`, `remains`, `unchanged`, `became`, `no longer` are banned.
  They reference a history the reader does not have.
  Bad: `The pre-commit hook stays unchanged`.
- Open a description with what the thing is, never with `The`.
  Value-returning functions open with `Returns ...`.
  
- `##`/`///` is for API users.
  `#`/`//` for maintainers and auditors.
  `##` comment never points at test files or unrelated subsystems.
  Contract reference to paired module is legitimate.
  

- The identifier contains the doc.
  When the identifier says what it is, drop the comment that restates it.
  Public items have a doc comment stating the contract.
  
- Doc comment of proc or func is first body line.
  `##` block above declaration is banned.
  
- Banned-vocabulary blocklist ([EXAMPLES.md](EXAMPLES.md)) is absolute for every committed prose.
  This skill's own files included.
  EXAMPLES.md alone quotes banned forms as teaching material.
  
- Format: never break a parenthesis across lines, no `;` and no em-dashes in prose.
  Lines break at phrase boundaries, 180 characters per prose line.
  A prose colon ends its line and what it introduces starts on the next lines.
  No line opens on a severed one-word continuation.
  

- No reduced relative clauses.
  The connectives `that`, `which`, and `who` are never omitted where the syntax needs them.
  
- TODOs state the missing condition and the removal criterion.
  
- Commits and PRs state resulting behavior, technical reason, compatibility impact, and validation.
  They recount no attempts or pivots.
  
- No justification prose.
  State what code does.
  Deleted check has no tombstone comment.
  

- License banner is `#`-prefixed fixed legal text: maintainer comment, never `##` or `///`.
  
- Module headers run 3-8 tight lines.
  Test file headers carry the run command only.
  Test docs scale with test complexity: setup, reference, tolerance for intricate machinery.
  When in doubt, cut.
  
- Fix in batches: one scripted replace pass per file, then one rescan.
  
- Compose every comment block in the passing form the first time.
  A clean block costs no fix tokens.
  

## Provenance

A skill states its rules directly.

Skills, docs, and comments never recount provenance.
They never mention upstream projects, licenses, or the story of how the material was obtained.

Fixed legal banner text is the single exemption.

Bad: `The upstream project danyuchn/asd-ste100-skill (MIT) encodes the same categories and ships the linter below`.

## Linting

`tools/lint_md_nim_py.py` is the blocking pre-commit check.

It enforces banned-vocab, license-prefix, wall-no-air, comma-the, missing-diagram, severed-tail.
It enforces unit-split, article-eol, single-word-eol, stray-fragment.
It also enforces module-header-length, license-driveby, and license-banned.

An advisory STE linter gives a mechanical first pass over the structural rules.

Run `python3 scripts/ste-lint.py --json FILE`, or `--baseline N FILE` to tolerate N known findings.

Passive voice and compound tenses are advisory and never fail a run.

Modality is never flagged: `--selftest` asserts that "may have failed" passes clean.

Read the output instead of chasing zero.

Per-domain patterns, canonical references, and the full self-check live in [REFERENCE.md](REFERENCE.md).

Banned-vocabulary replacements and before/after examples live in [EXAMPLES.md](EXAMPLES.md).

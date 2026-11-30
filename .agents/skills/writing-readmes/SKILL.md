---
name: writing-readmes
description: "Product-introduction contract for package READMEs: product framing is the core message, capability sentences answer the reader's questions, precision replaces adjectives, reader and prerequisites in natural prose, a compile-verified quick start, reference tables only after the hook, and bans on catalogue voice, internal names, provenance, and untracked paths. Use when writing or reviewing any package README."
license: MIT
metadata:
  audience: developers
  workflow: documentation
---

# Writing package READMEs

A README introduces a package to a reader who does not know the code.
It states what the package does, why it exists, and how to use it on first run.
It never documents symbols first.

## Product framing

The README frames a product, not a codebase.
Product sentences tell what the product does for the reader: `Reading a value compiles and runs the GPU work.`
Code-level sentences fail this test: `The eval walk replaces roots.`

Each package appears as the answer to a question the reader has.
"How do I avoid hand-writing five GPU backends" sells better than a component list.

Persuade with precision, not adjectives.
No superlatives, no hype cadence, no paper voice ("we present", "this package provides").
The capability does the selling: state the concrete capability that removes a week of work.
Every claim points at a file or test the reader can check.

## Reader and prerequisites

Open with prose that states the reader and what they bring.
Do not print labels such as `Reader identity:` or `Prerequisite:`.
The identity and the prerequisites live inside the first sentences.

Example of the opening, one paragraph. First sentence: Tensorcery is the tensor layer
for Nim developers.
Second sentence: The examples assume Nim 2.2, a Metal-capable macOS host, and the habits
of lazy evaluation.

Bad, labelled catalogue form:
`Reader identity: developers who write Nim inference code.`

## Context before code

Explain the problem the package solves, where it is placed in the stack, and what it does not do.
Use simple sentences. Avoid implementation detail.

The reader needs a why before a what.
Give one short paragraph for the problem, one for placement, one for boundaries.
Boundaries are positive: state what the package covers, then state what it leaves to other layers.

## First run

The first runnable example must be the shortest complete program that compiles and produces observable output.
Show the exact commands to compile and run.

Verify the example by compilation before writing it.
State the build command verbatim. Keep the example free of private names.
Use only public API symbols the reader can import.
The example must import the package and call at least one public API.

Progressive disclosure order: why, what, first run, concepts, reference, where next.

## Reference sections

Reference material belongs after the reader is hooked.
API tables, op catalogs and configuration details are reference.
They earn their place after the quick start.

Place reference after Concepts.
Group tables by category.
Each entry states the contract, not the implementation.

## Style bans

Do not use provenance narration.
Bad: the upstream project encodes the same categories.
Good: state the rule directly.

Do not use change of state verbs.
Bad: the pre-commit runs with no change.
Good: the pre-commit runs on every commit.

Do not use temporal history words.
Bad: new, old, current, next.
Use concrete names instead.

Do not use X-not-Y relabels.
Bad: core section, not an appendix.
Good: core section.

Do not use semicolons in prose.

Do not use anthropomorphic verbs on artifacts.
Bad: the README tells.
Good: the README states.

Do not use mechanical catalogue voice.
Lead with framing, not a symbol table.
A list without a framing sentence is a catalogue.

Do not address the reader in the second person.
Bad: `You write device functions in Nim.`
Good: `Nim device functions carry the backend macros.`
Use product sentences or verb-first imperatives instead.

Do not use "X is the Y" as a repeated section opening.
At most one definition sentence earns its place.
Open sections with what the reader or the package does, verb-first.

## Contract over implementation

State the contract, not the implementation.
The reader test: could the sentence survive the package being reimplemented behind the same API.
If not, it leaks internals.

- Bad: the widget getter calls __widget_pool_alloc on every request.
- Good: widgets come from a warm pool. Requesting one does not allocate memory each time.
- Bad: a ban example cites a symbol that ships in this repo.
- Good: a ban example uses a placeholder symbol.

Use only exported names.
Internal proc names, private fields and module wiring never appear.
Generic skills keep generic vocabulary.

## Progressive disclosure

| Step | Content |
|---|---|
| Why | why the package exists |
| What | what it provides at the API layer |
| First run | runnable example with build command and output |
| Concepts | the ideas the example uses |
| Reference | API table, catalogs, batching, tests |
| Where next | links to design docs that exist in the tree |

Keep each section short.
One idea per sentence.
Use bullets for sequences of three or more steps.

## Checks before shipping

* The quick start compiles and prints the stated output
* Reference tables come after the quick start
* Every path mentioned is tracked in git, and no absolute path appears
* The opening uses natural prose and avoids private names, banned vocabulary and semicolons

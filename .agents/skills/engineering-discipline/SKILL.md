---
name: engineering-discipline
description: "MANDATORY READING BEFORE ANY EDIT in this monorepo.
  Engineering rulings for the Tattletale workspace: golden rules (no speculative code, no overdefensive code, no guard without a failing input, no paraphrase comments, no how-narration, check preexisting primitives first), naming rules (action verbs, the get prefix implies a cheap read-only lookup, a better name deletes a comment), comment budget (comments scale with need), the output-understanding ladder (STE-flavored prose, then diagram, then HTML page, then video), and the hedge rule (confidence is
  content).
  Use when writing or reviewing code, or when reading model output."
license: MIT
metadata:
  audience: developers
  workflow: engineering
---

# Engineering Discipline

## Golden rules

- No speculative code.
  A feature nobody asked for, an option nobody sets, an abstraction with one implementation dies before it enters.
  
- No overdefensive code.
  A covered failure gets no second guard.
  The Nim typechecker is one such covering layer.
  The first compile catches internal authoring mistakes, and the fix is writing the data correctly.
  
- No guard without a failing input.
  A check states the input that fails it, or it is a deletion candidate.
  Record an untestable platform limit in a comment and never assert against it.
  
- Check the preexisting primitives first.
  The stdlib, the sibling module, and the helper one directory over come first.
  A new dependency or a new name for an existing mechanism needs a reason.
  

- No paraphrase comments.
  A comment that translates visible code into English words is deleted.
  Rewording does not save it.
  
- No how-narration.
  A comment that paraphrases visible code or narrates obvious steps dies.
  Narration of non-trivial control flow the code cannot show is content and belongs to the comment budget.
  Examples include invisible ordering, state machine and sync path.
  
- The mathematics survives.
  Math the code hides is content: sum identity `n*(n+1)/2`, sigmoid derivative `s*(1-s)` in a backward pass.
  Math the code shows is narration.
  
- No subtitle appositions and no X-not-Y relabels.
  A sentence ends at its clause. A trailing relabel restates the formula before it and dies.
  A label is content only when the code branches on it: attention splits decode and prefill on `q_len`.
  Bad: `Core section, not an appendix`.
  

## Mandatory reading

- Read `.agents/skills/writing-docs/SKILL.md` alongside this skill.
  
- Read this skill before any edit in any directory.
  
- Read the AGENTS.md of the subpackage being edited before writing.
  Its naming, verification, and refusal rules bind locally.
  

## Naming

- Start function names with an action verb.
  
- `get` means a cheap read-only lookup: no side effects, no refusal.
  Never use `get` for transforming, recording, or rewriting.
  
- A better name deletes a comment.
  
  An identifier that needs a sentence to explain is not named yet: rename it and delete the comment in the same commit.
  When renaming is impossible, the comment states the contract.
- Changing an exported identifier needs an operator ruling.
  Name private and internal identifiers freely in files under change.
  

## Comment budget

| Kind | Content |
|---|---|
| Usage contract | Returns, requires, raises on public procs |
| Background | Design rulings, external constraints, bugs avoided |
| Mathematics | The equation the code hides |
| Control flow | Lifecycle or dataflow of a non-trivial path |

- Simple code with a self-explanatory name receives no comment.
  
- Prefer a diagram over prose once flow exceeds a handful of states.
  

## No filler

- Every clause must change reader behaviour or die.
  A clause that restates its own sentence dies.
  
- Dead on sight: "in order to", "note that", "it should be noted that", "simply", "just",

  "obviously", and a trailing "etc." after a closed enumeration.
- Comments that only translate visible code or narrate the next lines die.
  
- No X-not-Y rhetorical relabels.
  
  State the requirement positively.
  A negation earns its place only when denying it prevents a real reader error, and then it stands as its own sentence.
  Bad: `Core section, not an appendix`.

## No invented actions

- Use the domain's vocabulary.
  Buffers, values, types, and kernels do not want, remember, survive, serve, or discover.
  
- Bindings, slots, and descriptors never read.
  Only kernels and threads read.
  "a binding reads X" becomes "`arrayLength` returns 0".
  
- State the actor that performs the operation.
  Write "the kernel loads the buffer".
  

## Big comments earn their size

- Keep derivations, identities, and equations behind the code.
  
- Keep lifecycle and dataflow diagrams for complex interactions.
  
- Keep spec notes that exist nowhere else.
  
- Keep worked examples on the public API as contract.
  

## Audience

- Write for a reader fluent in the language, data structures, and algorithms.
  A CS undergraduate is the comprehension floor.
  
- State a concept in full at first use in the file.
  Comments stand alone without 200 lines of context.
  
- Direct subjects, active verbs, mechanisms over labels.
  No marketing speech, no lawyer speech.
  
- Never omit a `that`, `which`, or `who` the syntax requires.
  

## Understanding model output

The ladder, cheapest tier first, escalate when a tier fails:

| Tier | Use |
|---|---|
| 1. STE-flavored prose | Definitions and contracts |
| 2. Diagram | Structure, lifecycle, dataflow, anything multidimensional, mandatory once the flow exceeds a handful of states |
| 3. HTML page | The reader varies parameters, steps through a pipeline, or inspects a layout: one self-contained file, no build step, no dependencies |
| 4. Narrated video | Long-form walkthrough where motion is the explanation |

- Ask for the format explicitly.
  Dense prose that fails once fails always: request the next tier.
  
- Request the explain-a-topic prompt, quoted in `writing-docs/REFERENCE.md`, when an explanation is hard to parse.
  
- Level 3 and 4 artifacts are disposable: `.scratchspace` only, no doc comment, no test, no maintenance.
  

## Hedges are content

- A hedge states how far the evidence reaches.
  Confidence is part of what a sentence asserts.
  
- Tightening never upgrades a hedge into a certainty.
  Rewrite "the kernel is believed to be correct" as "the kernel matches the reference on the recorded fixtures" or delete the claim.
  
- Label every claim: verified, assumed, estimated, or recommended.
  
- Never supply a cause, a frequency, or a mechanism the source did not state.
  

- The `No filler` rule deletes padding.
  It never promotes a hedge into a claim.
  

## Verification

- Reproduce the bug failing before the fix and passing after it.
  State the test and the machine where it fails.
  
- A check is falsifiable or it is code smell: state the environment where it can fail.
  

## No drive-by comment edits

- A change touches the comments of the code it edits.
  It does not reword unrelated comments in passing, and it does not delete them for convenience.
  

## Provenance

A skill states its rules directly.

Skills, docs, and comments never recount provenance.
They never mention upstream projects, licenses, or the story of how the material was obtained.

Fixed legal banner text is the single exemption.

Documentation states the present system.
Change-of-state verbs `stays`, `remains`, `unchanged`, `became`, `no longer` are banned.
They reference a history the reader does not have.

Bad: `The upstream project danyuchn/asd-ste100-skill (MIT) encodes the same categories and ships the linter below`.
`The pre-commit hook stays unchanged`.

## Linting

`tools/lint_md_nim_py.py` (writing-docs) is the blocking pre-commit check.

Read its banned-vocabulary table and examples in `writing-docs/REFERENCE.md` and `writing-docs/EXAMPLES.md` before composing prose.

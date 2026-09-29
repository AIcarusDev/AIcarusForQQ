# Phase 2 memory study: source-grounded temporal recall

**Status:** retrospective evaluation protocol draft, 2026-09-29. This study is independent of the running [prospective-memory-v1](prospective_memory_study.md) collector. It does not change bot prompts, memory writes, replies, or v1 labels. No model comparison or ground-truth case set is complete yet.

## Decision this study must support

Can the bot select and use the right past evidence, distinguish identities, and revise an account after later observations, while keeping the answer source-supported and the context budget bounded? The product goal is an evolving memory, which can already be implemented with incremental explicit storage. The research hypothesis is that a persistent learned latent state adds measurable value beyond strong explicit-memory retrieval and reading. Both are planned comparison arms once the cases and labels support a fair test; latent-state research is not conditional on the explicit baseline failing. A simplicial-hole feature is a separate exploratory hypothesis about useful inquiries. The target spans QQ, browser, and future workspace activity; emotion/personality and next-speaker prediction are outside this decision.

## Evaluation unit and answer contract

A case is `(source cohort, cutoff, query, permitted evidence, reference judgment)`. The cutoff is the latest observation available to the evaluated system. Each case records:

- source IDs, platform/session/actor identifiers, event time, approximate first-available time, content hash and modality;
- the query, task type, relevant source IDs, optional refuting/superseding IDs, and the answer expected *as of the cutoff*;
- whether the answer concerns **an observed report** ("this user said X"), **an externally observed action/outcome** (tool result or inspected media), or **a world claim** that may remain unverified;
- one of `supported`, `superseded`, `conflicted`, `ambiguous_identity`, or `insufficient_evidence`, with an `unknown`/abstain answer where appropriate;
- adjudicator, rubric version, and rationale tied to source IDs. Disagreement is recorded rather than silently forced into a single label.

The result shown to the reader is a concise, query-specific projection of the selected evidence with citations and temporal/conflict status. Full episodes stay in the evidence store. It is not a new persisted `SummaryCard` or a claim that a source report is objectively true.

## Cohorts and leakage boundary

The initial retrospective source is frozen at `chat_messages.id <= 59889` and `bot_turns.rowid <= 23231`, before prospective collection started. Use read-only source access. Historical `created_at` is only an approximate first-seen time; event timestamps can be earlier. Exclude or flag late-written rows and any case whose pre-cutoff availability cannot be reconstructed. A later edit to `reply_to`, a derived `MemoryEvent`, or a retained prompt snapshot must not appear as if it were available earlier. `cognition` is an interpretation or model feature, never external truth. Historical image originals need the legacy media-reference adapter and explicit missing-media flags; tool results do not prove unobserved background workspace changes.

Candidate discovery may inspect later material to find interesting cases, but every evaluated system input is rebuilt solely from pre-cutoff evidence. Store candidate-selection method separately from the final human judgment. Keep case manifests and any raw private message excerpts in ignored local research data, never in Git. The tracked protocol contains only schema and aggregate observations.

Use chronological development/holdout separation and report day/session concentration. If repeated questions share the same episode, claim, or actor, keep them in the same evaluation cluster; do not count them as independent wins. A retrospective result validates methods, not prospective causal performance.

## Case selection and adjudication

The pilot should include:

1. **Cross-day episodic recall:** questions about a particular prior utterance, observation, or action, with another similar but irrelevant episode present.
2. **Temporal update:** two cutoffs around a later correction, cancellation, retraction, or changed plan; ask both what was said earlier and what is most recently supported. Repeated reposts do not count as independent corroboration.
3. **Identity and sense:** duplicate or changed display names, pronouns, and polysemous terms. Platform actor IDs anchor observed speakers; cross-platform same-person identity needs independent evidence.
4. **Cross-modal continuity:** cases where a browser/tool result or registered image is necessary; mark cases unsupported if the original artifact is missing.
5. **Abstention and conflict:** plausible queries with no answer in the available evidence, or multiple incompatible sources that cannot be resolved.

Direct QQ `reply_to` events can seed some recall cases, but they are neither semantic truth labels nor the only case source. A future explicit reply identifies a message that was later referenced; it does not establish that the message was relevant to the checkpoint's preceding conversation. Use model-assisted or lexical searches only to propose records for inspection; neither may assign semantic ground truth. Blind adjudicators see the original evidence without retrieval scores or system answers. Preserve unresolved cases as `ambiguous` rather than deleting them to inflate accuracy.

The first deliverable is a small audited pilot manifest and annotation rubric, followed by a coverage/label-yield report. Set any larger sample target only after that report. No held-out examples are used for prompt, threshold, or model selection.

## Baselines and measurements

For a fixed evidence pool, cutoff, query, reader model, and token budget, compare:

1. Current explicit event recall and a simple chronological/source-aware retrieval control.
2. A genuine semantic/hybrid retrieval control (not the current local hash embedding fallback), with source and time metadata available to all systems.
3. Only after the pilot: an isolated Graphiti-like temporal/provenance baseline and/or EMem/HippoRAG-style associative retrieval, chosen by feasibility rather than adopted wholesale.

Separate candidate coverage from ranking quality. Report evidence Recall@k and NDCG/MRR where applicable; source-supported answer accuracy; false identity merges/splits; pre-/post-correction accuracy; correct abstention; unsupported-claim rate; context tokens, latency, and model cost. Inspect errors by task type and source modality. A high rank on explicit replies does not establish update, identity, or multimodal memory ability.

After the pilot and strong explicit baselines, run the pre-registered persistent-state comparison on the same cases if label coverage is sufficient, regardless of whether the baselines are strong or weak. Its incremental benefit must beat matched history/semantic controls; state-reset and order-shuffle ablations should remove any genuine sequence-dependent advantage. If it adds no benefit, report that result rather than redefine the task. A derived simplicial-hole score needs its own useful-inquiry labels and must beat simple structural controls. Freeze model versions and predictions before prospective outcomes arrive. Bot-facing use requires a separate intervention study.

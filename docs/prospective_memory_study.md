# Prospective memory study, protocol v1

This branch is a frozen `cmer` baseline. The collector in
`scripts/prospective_research.py` is a separate, read-only observer of
`data/AICQ.db`; it has no path into the bot's prompts, recall, tool choices, or
replies. It starts at the current maximum source IDs and does not bulk-import
history. Its own database lives at `data/prospective_research.sqlite3` and is
git-ignored. The collector may start while the bot is running.

## Question and causal boundary

Can an evolving implicit state rank previously observed conversation evidence
better than fixed recency and lexical baselines, given the same candidates and
the same information available at prediction time? This is a retrieval question,
not a test for human-like emotions or a claim that a vector is inherently
"alive." The first product effect, if warranted, would be a bounded memory
reranker. No latent state controls the bot during this study.

Every 5 minutes at most, when a QQ group has a newly observed human message,
the collector writes a checkpoint. It records the last three observed user
messages as the query, the source-table cursors, the collector time, and up to
32 text candidates per age band: 30 minutes–6 hours, 6–24 hours, 1–7 days,
and more than 7 days. Candidates must have been observed before the checkpoint.
For each fixed candidate set, it stores recency and character-bigram overlap
rankings. It also freezes count and 20-message-half-life distributions for the
next-speaker control task. The `OTHER` class represents senders outside the
trailing 100 observed human messages.

The primary **automatic** target is the first explicit QQ reply, within the
next 20 human messages or 24 hours, to a candidate message that was already
available at the checkpoint. `reply_to` and the referenced source row form an
external, inspectable label. This target measures which older message is
explicitly referenced in a later QQ message. The later reply may start a new
topic, so it does not establish that the older message was relevant to the
checkpoint's preceding query. A missing direct reply is a negative only for
this narrow target; it says nothing about implicit semantic relevance. The
next-speaker task checks the timing and probability pipeline, but a win on it
alone does not validate memory. Historical QQ message timestamps and database
write times are stored separately from the collector's first-seen time.
Recovered old messages cannot become future outcomes merely because they were
inserted after a checkpoint. Messages without a timezone-aware occurrence
timestamp remain in the evidence journal but are excluded from predictions and
future labels.

`chat_messages` content and segment references are copied as they first appear
in the collector. Later changes or retractions in the bot database do not
silently rewrite the research evidence. The bot's cognition-derived
`MemoryEvents` are deliberately excluded from ground-truth labels.

## Cross-platform and multimodal evidence

QQ is only the first **prediction task**, not the boundary of the evidence
model. Every newly persisted `bot_turns` row is copied into `turn_evidence`,
including `home/default` browser play and future workspace tool use. The
evidence preserves the original result JSON (including `cognition`), world XML,
and tool arguments/results. The research database records when it copied them.
The world and tool results are observations/actions; `cognition` is the bot's
interpretation. It can be a model input but cannot be a ground-truth label for
what the browser displayed or what a workspace command actually changed.

Image references from chat messages, browser world snapshots, and tool results
are linked in `media_links` to their media-registry SHA-256, MIME type, and a
content-addressed research archive under `data/prospective_media/`. The
collector verifies the original bytes and pins them with a hard link when
possible, falling back to a verified copy. Missing or changed media is recorded
as a status rather than silently replaced by a caption. The image file and its
textual description remain separate evidence. Audio, video, and arbitrary
workspace files need corresponding artifact adapters before they can receive
the same guarantee; the present implementation archives registered images.

This evidence extension is `multimodal-evidence-v1` and does not alter the
frozen QQ prediction protocol. On upgrade, it repairs only turns and messages
observed after the original study boundary. Repaired rows carry
`capture_kind=recovered_after_upgrade` and their actual later capture time;
they cannot be treated as available to earlier predictions. Future rows are
captured as `live`. Browser and workspace outcome tasks still need separate,
versioned definitions before any model comparison. A tool call log can show a
workspace action and returned output, but it is not a complete timeline of
background file changes.

## Evaluation sequence

1. Keep normal bot operation. Do not stage special conversations to make the
   model look good. Check collector health and source cursor lag periodically.
2. Once there are enough frozen checkpoints, audit candidate coverage and
   positive labels by day and session. A useful initial feasibility gate is
   at least 200 checkpoints with candidates and 30 direct-reply positives
   spanning several days. If this target is too sparse, version a new protocol
   rather than relabeling v1 after seeing model results.
3. On a chronological holdout, compare top-1/top-5 and mean reciprocal rank
   against both frozen rankings, with the *same* candidate lists. Report
   candidate coverage, conditional retrieval accuracy, no-reply rate, and
   session/day-clustered uncertainty. Tune only on earlier data.
4. Separately sample checkpoints for blind human judgment of future semantic
   remention, correction, or contradiction. Give the judge the past candidate
   and future context without showing model rankings. Record `unclear` rather
   than forcing a label. This is necessary because exact `reply_to` captures
   only one kind of reference.
5. Only after the baselines and label audit should a versioned GRU/RSSM or
   other state updater be trained. Freeze model version and prediction output
   before its future labels arrive. A model must show a reproducible gain over
   both controls on new days and sessions before any bot-facing experiment.

This protocol does not require historical message retrieval for startup. The
collector starts with an empty research history and builds long-range
candidates over time. If the pilot needs historical context, import it as a
separately flagged feature source in a *new* protocol version; never call it
prospective evidence or mix it with the initial v1 cohort.

## Operation

Use the project's Python interpreter. `once` establishes or resumes the
boundary and performs a single read. `watch` polls every 30 seconds by
default. Both actions use a single-process lock and resume from committed
cursors; a second instance exits instead of duplicating predictions.

```powershell
& 'E:\Tools\miniconda\envs\feng\python.exe' scripts\prospective_research.py once
& 'E:\Tools\miniconda\envs\feng\python.exe' scripts\prospective_research.py watch
& 'E:\Tools\miniconda\envs\feng\python.exe' scripts\prospective_research.py status
```

Restart `watch` after a machine reboot or an intentional process stop. A
collector outage does not change past records; the process catches up with
source rows on restart, marks their actual first-seen time, and makes no
backdated predictions. Keep the study database when switching or comparing
experimental code; its protocol version and source path are checked on resume.
Transient source read errors are retried. If source IDs move backward, the
collector stops: reusing IDs after a database reset would corrupt the timeline
and requires a new study version.

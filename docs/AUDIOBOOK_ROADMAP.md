# Narraneer audiobook production roadmap

## Goal and scope

A first-time audiobook maker should be able to import an EPUB, record a reference in their own voice, check a cloned paragraph, repair a bad line, and export a playable chapter without leaving Narraneer. The same project should scale to a full book with resumable rendering, proof listening, and chapter delivery.

The roadmap builds on Audio8 voice references and auto-transcription, EPUB chapter subprojects, the timeline, pronunciation rules, parked takes, segment caching, and project recovery. The existing editor remains available alongside the guided workflow. Each item below keeps its original backlog number.

**Current status.** The desktop implementation covers the complete A–F feature set below, including guided voice setup, EPUB/PDF review, Audio8 reference quality and cleanup, timeline editing and pickups, resumable local/CUDA/Space rendering, review inbox and speech checks, chapter export, M4B metadata/artwork/credits, mastering, loudness checks, and delivery presets. The Hugging Face setup path uses IPv4-only HTTPS with retries and a read-only connection diagnostic. Automated unit, Qt, and deterministic audio checks pass. Physical microphone confirmation, an independent FFmpeg-player check, and a first-user release observation remain release-gate validation tasks; they are deliberately not represented as completed automated tests.

**Build order.** A → B → C → D → E → F is the completed implementation order. The remaining work is release-gate validation and packaging, not additional feature design; keep feature numbers in the corresponding issues or pull requests.

The book navigator portion of #8 is now implemented in the **Workspace → Book** panel. It lists root-level chapter subprojects with ready/stale or clip progress, estimated or rendered duration, and total book duration. Double-click/Open enters a chapter, Rename updates an opened child project, and Move up/Move down reorders chapters through the normal undo stack.

The Welcome screen now includes **Open offline practice book** (#5). It creates an original three-passage manuscript and assigns the built-in Dummy engine, so the timeline and export workflow can be tried without a model download, credentials, microphone, or network. The practice audio is rendered deterministically on first open rather than shipped as a binary asset.

Welcome also exposes a persistent guided **Set up a voice → Test the voice → Open the editor** sequence (#1). The first two actions reuse the existing Voice Reference dock and preview pipeline, so they do not create a second copy of voice or engine settings; completion markers are stored in the user profile and survive restart.

Short previews (#4) now identify the actual backend and route in the status line (CPU, CUDA, or Hugging Face Space), include elapsed time, and surface the same detail when a preview fails.

The same panel now provides a chapter readiness report (#39) with export blockers for missing voices and stale/unrendered clips, plus an advisory count for clips that have not been approved.

Selected chapters can now use **Cast voice** (#9). Narraneer previews the affected clip count, links the selected root character into child projects when needed, and commits the reassignment as an undoable edit; affected clips are marked stale for regeneration.

Export now has a listening-sample mode (#48): choose a marker or loop range, enable the mode, and Narraneer writes a separately named file with sample metadata while leaving the main export name untouched.

Export also checks the written file (#44), measuring duration, sample rate, channels, RMS, peak, silence, and readability and including any findings in the completion summary.

The Export dialog now includes reusable delivery presets (#49): Personal listening starts with MP3 and loudness matching, Lossless archive starts with FLAC and unmodified dynamics, and Custom leaves the current choices untouched. Render failures are now written to the affected clip's review note, while transient Hugging Face errors retry and dedicated-GPU batch-capacity errors are automatically subdivided (#32). Batch generation now reports elapsed time and a throughput-based ETA alongside completed clips (#34); chapter batch exports use the same timing feedback across the selected chapters. Short previews can be queued during a dirty render batch and run at its next boundary without discarding completed work (#33). Project bundles now include Audio8's archived voice versions and metadata, so pinned references remain resolvable after transfer (#19). A transcript selection can now be auditioned and, after explicit confirmation, split into its own clip and regenerated without touching surrounding takes (#23).

Edit now provides named checkpoints (#40). A checkpoint stores the active project's serialized transcript, clip settings, and take selections while continuing to reference existing audio assets; restoring it is a single undoable edit.

Timeline **Pickup** now provides **Record pickup…** and **Import pickup…** for a selected clip. Recording plays a 250 ms timeline pre-roll, the take is auditioned before applying, and the applied replacement is immediately auditioned with one neighboring clip on each side and timeline pre-roll. The file is copied into the project bundle, the previous generated audio remains a parked take, and the replacement is one undoable edit. The timeline's **Audition splice** action temporarily overlaps the selected clip with its predecessor using an 80 ms crossfade, then restores the unchanged project schedule when playback stops.

Pronunciation rules (#27) can now be seeded from selected transcript text through **Add pronunciation rule…** and auditioned in context with the Lexicon panel's **Preview selected text** action before committing the rule.

Approval tracking (#38) now fingerprints the active take, spoken text after lexicon resolution, and segment assets. Regenerating an approved clip marks it for re-review and places an explanation in the Review inbox; approving through the timeline or inbox records the fingerprint as one undoable action.

M4B export (#42) now accepts optional JPG/PNG cover artwork and embeds it as an attached picture in the AAC/M4B output while retaining title, author, and chapter metadata. Metadata editing, cover selection, and optional spoken opening/closing credits now persist with the project export settings (#47). Credits are synthesized with the active narrator on the backend worker and placed outside the manuscript mix with a short separator.

Skip reading (#28) is available from a clip's timeline context menu. It keeps the manuscript and occupied timeline slot visible, marks the clip as skipped, and omits it from both transport and export; toggling it is undoable.

Voice variant audition (#18) is available from the Transcript panel's **Compare…** control when the current character has saved Audio8 variants. Each variant can be rendered with the current clip text and settings and played independently; the selected clip's active variant is not changed by comparison.

Chapter batch export (#41) is available from **Workspace → Book → Export chapters**. It exports selected chapters, or all chapters when none are selected, as ordered, sanitized filenames using the current delivery format, channel, subtitle, cue-sheet, loudness, and metadata settings. **Changed only** reuses per-chapter export fingerprints to skip chapters whose manuscript and delivery inputs are unchanged. Chapter files are written in a background job and the existing transport progress panel reports the work.

Reference cleanup (#15) is available from **Voices → Clean up…**. It creates a previewable copy with optional gentle rumble reduction, 50/60 Hz hum reduction, and endpoint silence trimming. The original recording remains untouched, and the cleaned copy is only used after the author accepts it.

Narration mastering (#45) is available as the opt-in **Spoken-word clarity** voice treatment in Export. It applies a conservative rumble filter and peak compression before the existing optional loudness match; **Off** preserves the prior export behavior and a level-matched bypass remains available by exporting with the treatment disabled.

## A. First launch and voice setup

| # | Feature | Deliverable |
| --- | --- | --- |
| 1 | New Audiobook | **Implemented.** Welcome provides import, voice setup, voice test, and editor steps; imported drafts use project recovery, and completion markers persist in the user profile. |
| 2 | Single-narrator template | **Implemented.** New projects start with one narrator character and the existing Arrangement layout and pacing defaults. |
| 3 | Renderer setup | **Implemented.** Readiness and setup actions cover CPU, NVIDIA CUDA, and a private Hugging Face Space; remote sending requires explicit Space selection. |
| 4 | Renderer test | **Implemented.** Short previews report backend, CPU/CUDA/Space route, elapsed time, and actionable failure text; the saved-reference audition remains separate from manuscript preview. |
| 5 | Practice book | **Implemented in-app.** Welcome opens an original short manuscript, creates it in a writable project directory, and renders deterministic Dummy-engine practice audio offline. The audio is generated locally rather than shipped as a binary asset, so it remains license-clean and reproducible. |
| 11 | Record my voice | **Implemented in desktop code.** Provide microphone selection, live input level, record and stop, playback, and transfer into the reference editor. Physical-device confirmation remains a release test. |
| 12 | Guided reading | **Implemented.** Provide a short original passage, elapsed timer, and a 30-second reference limit with shortening guidance. |
| 13 | Reference quality check | **Implemented.** Imported and recorded WAVs report clipping, low levels, excessive silence, and likely steady noise with remedies. |
| 14 | Waveform trim | **Implemented.** Select and audition exactly the portion sent to Audio8 while preserving the original recording. |
| 15 | Optional cleanup | **Implemented.** Preview gentle rumble/hum reduction and silence trimming against the original; processing is opt-in. |
| 16 | Transcript confirmation | **Implemented.** Auto-transcribe the trimmed audio, review/edit the result, and require transcript text before saving the reference. |
| 17 | Clone audition | **Implemented.** Play the original, preview the saved clone, and audition fresh text without replacing the saved reference. |

**Acceptance.** A fresh profile can open and export the practice book without a network connection. With a supported renderer, a user can capture or import a WAV, confirm its transcript, and audition the clone. Simulate a microphone failure and a render failure. Verify that cancellation cleans up the stream and a failed audition preserves the saved reference.

## B. Book organization and portable voices

| # | Feature | Deliverable |
| --- | --- | --- |
| 6 | EPUB import review | **Implemented.** Present chapters in source order and let users exclude front matter, navigation, endnotes, and previews. |
| 7 | Manuscript cleanup preview | **Implemented.** Suggest PDF header removal, line-wrap repair, and hyphenation fixes. Preview each edit and apply selected changes as one undo step. |
| 8 | Book navigator | **Implemented.** List chapter subprojects with titles, progress, and estimated or actual durations. Support jump, rename, reorder, readiness, and batch export. |
| 9 | Book-wide voice casting | **Implemented.** Apply a narrator or character voice to selected chapters and preview which clips become stale before committing. |
| 10 | Reviewable Auto-split | **Implemented.** Chapter/paragraph/tag, sentence, pause, speaker, and FX planning is available; **Generate → Review auto-split…** lets the author exclude passages and edit transcript boundaries before applying all changes as one undoable operation. |
| 18 | Voice variant audition | **Implemented.** Render the same line with selected saved variants and compare them side by side. |
| 19 | Voice versions | **Implemented.** Saved references receive stable IDs, characters can pin a version, and project bundles include the archived WAV/transcript pairs and manifest needed to resolve that pin on another machine. |
| 20 | Portable voice library | **Implemented.** Support backup, restore, and relink by content checksum; bundles contain opt-in reference audio and never credentials. |

**Acceptance.** Import and reorder a multi-chapter EPUB, undo an automatic split, and reopen the project with the same order and cast. Restore a reference on another profile and verify that matching content preserves cache reuse.

## C. Edit and audition corrections

| # | Feature | Deliverable |
| --- | --- | --- |
| 21 | Multi-select clips | **Implemented.** Shift-click selection supports group delete, casting, pause changes, and rendering. |
| 22 | Split and join | **Implemented.** Split at the transcript cursor or join adjacent clips, invalidate affected audio, and undo the operation. |
| 23 | Regenerate selected text | **Implemented.** **Regenerate selection…** previews the selected passage, then explicitly applies a split and dispatches only the new middle clip for generation; surrounding clips and takes remain untouched. |
| 24 | Take comparison | **Implemented.** Parked takes support waveform comparison, level-matched A/B listening, notes, and active-take selection. |
| 25 | Gap editing | **Implemented.** Clip deletion offers Close gap and Keep timing while respecting fixed cues. |
| 26 | Proof listening | **Implemented.** Playback supports pitch-preserving speed, short rewind, selection playback, and pre-roll. |
| 27 | Pronunciation in context | **Implemented.** Selected words can be auditioned with lexicon rules and assigned clip, book, or reusable scope. |
| 28 | Skip reading | **Implemented.** Excluded passages remain visible and are clearly marked while omitted from generated audio. |
| 29 | Spoken-text overrides | **Implemented.** Spoken overrides feed synthesis, cache fingerprints, and quality checks without changing manuscript text. |
| 30 | Manual pickups | **Implemented.** Record/import a replacement with timeline pre-roll, audition before and after applying, retain the previous generated take, undo the replacement, and audition a temporary neighboring splice with crossfade. |

**Acceptance.** Repair one sentence with both a generated take and a recorded pickup. Audition them in context, accept one, and undo to the original. Verify that skipped text stays on screen, pronunciation changes reach the model, and pinned cues keep their timing.

## D. Long renders and quality review

| # | Feature | Deliverable |
| --- | --- | --- |
| 31 | Persistent render queue | **Implemented.** Save chapter and clip IDs plus input fingerprints in the project session, pause safely after the active clip, resume without losing completed work, recover matching unfinished work after reopening, and mark edited inputs stale. |
| 32 | Actionable failures | **Implemented.** Transient cloud failures retry with backoff, dedicated-GPU capacity failures split into smaller batches, token-limit errors retain distinct guidance, and persistent per-clip failures are written into Review inbox notes. |
| 33 | Preview priority | **Implemented.** Keep Preview available during dirty-clip rendering, queue the current audition, run it after the active batch completes, and resume the next chapter/subproject batch afterward. |
| 34 | Progress and ETA | **Implemented.** Show completed clips, chapters, or the aggregate multi-chapter queue, elapsed time, and a throughput-based ETA in the transport progress line; renderer status continues to identify local or Hugging Face execution. |
| 35 | Spoken-text verification | **Implemented.** Timeline **Verify speech** compares local ASR output against lexicon-resolved spoken text, normalizes case/punctuation, and flags likely omissions, repetitions, and unrelated speech as advisory findings. |
| 36 | Audio defect scan | **Implemented.** Flag clipping, abrupt cuts, unexpected silence, and duration outliers for generated clips and link findings to the affected clip. |
| 37 | Review inbox | **Implemented.** Gather render failures, scan findings, and editorial notes with Next issue, Retry, Dismiss, and Approve actions. |
| 38 | Approved takes | **Implemented.** Approval stores the active take, resolved spoken text, and segment assets. Changes surface an approval-stale Review inbox item while retaining the prior approval fingerprint for audit. |
| 39 | Chapter readiness | **Implemented.** Link missing voices, unrendered text, stale audio, and unresolved findings while distinguishing blockers from advisory findings. |
| 40 | Named checkpoints | **Implemented.** Save chapter text, settings, and take selections by reference to existing assets; restore is undoable. |

**Acceptance.** Interrupt a multi-chapter job, reopen it, and verify cache reuse. Confirm edited inputs become stale and previews run at batch boundaries. Exercise the review inbox using correct speech, missing or repeated words, and unrelated speech fixtures. Verify that a dismissed flag stays dismissed for the same take and that checkpoint restore preserves assets.

## E. Chapter export and delivery

| # | Feature | Deliverable |
| --- | --- | --- |
| 41 | Chapter batch export | **Implemented.** Export selected or all chapters as ordered WAV, FLAC, MP3, OGG, or M4B files; **Changed only** uses per-chapter fingerprints of manuscript, project, and delivery inputs. |
| 42 | Chaptered M4B | **Implemented.** Detect FFmpeg, produce chapter marks and title metadata, embed optional JPG/PNG artwork, and independently validate the written AAC/MP4 container with FFprobe when available. |
| 47 | Book metadata and credits | **Implemented.** Export supports persistent title, author, JPG/PNG cover artwork, and optional spoken opening/closing credits using the active narrator. |
| 48 | Listening sample | **Implemented.** Export and preview an independently named range with its own metadata. |
| 50 | Export summary | **Implemented.** Show completed files, chapter order, durations, warnings, and actions to play a sample or open the output folder. |

**Acceptance.** Export chapter files, an M4B, and a listening sample. Verify chapter order, artwork, and navigation in a compatible player. Edit one chapter and re-export only that file. Cancel during encoding and verify that previously completed files remain playable. Stage files before replacing destinations and ask before overwriting existing files.

## F. Mastering and delivery checks

| # | Feature | Deliverable |
| --- | --- | --- |
| 43 | Book-wide loudness matching | **Implemented.** Match perceived chapter levels, preserve dynamics, and enforce the configured true-peak ceiling. |
| 44 | Encoded-file checks | **Implemented.** Measure written files for loudness, peak, duration, silence, format, and M4B container validity. |
| 45 | Narration mastering | **Implemented.** Offer an opt-in spoken-word preset with clarity and level controls plus level-matched bypass through the non-destructive FX path. |
| 46 | Automatic ducking | **Implemented.** Lower music beds under narration and restore them during pauses with configurable depth and consistent preview/export behavior. |
| 49 | Delivery presets | **Implemented.** Save Personal listening, Lossless archive, and Custom profiles while keeping technical output checks separate from distributor acceptance. |

**Acceptance.** Export chapters with deliberately different levels and a music bed. Verify audible ducking, consistent chapter loudness, and measured peaks after encoding. Confirm that a deliberately out-of-spec chapter produces a useful finding.

## Data and release checks

- **Projects.** Store book-wide data at the root of the existing versioned `.tbaw` format and clip-specific data in chapter projects. Default absent fields when reading older projects. Keep IDs and cached audio whenever effective render inputs match.
- **Session and profile.** Keep interrupted queue state in the writable project session and reusable voice assets and delivery presets in the user profile. Make writes recoverable and keep downloads, analysis, and encoding off the UI thread.
- **Rendering.** Reuse the current local CUDA and authenticated private-Space contracts. Test retry, cancellation, resumption, and stale results with fake backends, then smoke-test CPU, CUDA, and an authorized private Space on Windows.
- **Regression tests.** Cover project migration, undo and redo, reference relinking, cache reuse, interrupted exports, and chapter ordering. Use scripted WAVs for repeatability and independent playback for format and chapter navigation checks.
- **First-user release test.** Give a new user an EPUB and a microphone. Observe whether they can record and approve their cloned voice, fix a bad line, resume an interrupted render, and find and play their export unaided. Triage the places they get stuck before release.
- **Release operations.** Use `run.bat` for desktop iteration. An MSI build, GitHub release tag, or Hugging Face deployment is a separate release action.
- **Release validation.** Follow [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) for the verified automated commands and the remaining Windows, microphone, FFmpeg-player, and first-user checks.

## Design references

- [Hindenburg Narrator workflow](https://hindenburg.com/academy/guides/guides-narrator/) for manuscript navigation, pickups, and book export.
- [Audacity recording](https://manual.audacityteam.org/man/punch_and_roll_record.html) and [multiple-file export](https://manual.audacityteam.org/man/export_multiple.html) for pre-roll, crossfades, and chapter files.
- [Ableton Arrangement View](https://www.ableton.com/en/live-manual/12/arrangement-view/), [Logic Pro comping](https://support.apple.com/en-mt/guide/logicpro/lgcp317d758e/10.7/mac/11.0), and [Descript Regenerate](https://help.descript.com/hc/en-us/articles/17676714027533-Use-Regenerate-to-fix-or-smooth-out-any-jumpy-abrupt-or-awkward-audio) for selection editing and take audition.
- [REAPER User Guide](https://dlx.reaper.fm/userguide/html/) for templates, regions, and render queues.
- [Adobe Audition Essential Sound](https://helpx.adobe.com/audition/desktop/editing-audio-files/essential-sound-panel.html) and [WaveLab loudness analysis](https://www.steinberg.help/r/wavelab-pro/13.0/en/wavelab/topics/audio_analysis/analyzing_loudness_t.html) for approachable mastering and measurable checks.

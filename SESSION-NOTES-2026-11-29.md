# ✅ M1a CONFIRMED PASS — 2026-11-29 14:22 EST (J in Gate Dashboard)

Milestone banked. v14.2 (depth-debow + arm-aware measurement) deployed to Colab; both subjects' M1a retries produced clean, recognizable Anny reconstructions — J confirmed pass. Tagged m1a-pass at 1257f62.

State for M1b: spike/m1-accuracy already merged (f9df036, OTA cd533724). Zero app/lib commits since → app already has M1b UI; NO new OTA needed. v14.2 zip (sent to J via Telegram 14:05) contains all tuning machinery (12 markers verified). M1b = per-subject tape tuning, HARD GO/NO-GO: after-tuning MAE < 2.0cm.

---

# SESSION PICKUP STATE — 2026-11-29 15:49 EST (for next session)

## Milestones banked
- **M0a, M0b, M0c: CONFIRMED** (2026-11-28). Tag `spike-v13-best` at 40457dd.
- **M1a: CONFIRMED PASS** 2026-11-29 14:22 EST by J, on v14.2 (retry runs). Tag `m1a-pass` at 1257f62.
- **M1b: ACTIVE GATE** — first HARD numeric gate (after-tuning MAE < 2.0cm). All machinery already deployed (see below). J's next action: per-subject M1b runs with tape measurements FILLED IN (blank tape = untuned baseline only).

## Commits this session (all local main; GitHub push still blocked 403 — iclawdius-maximus has pull-only on vorousjames/ai-wardrobe)
- `b1d3260` v14.1: pose-aware alignment sweep — shoulder-bone abduction deltas (3 axes x 2 signs x 0.2/0.4/0.6 rad = 18 poses + identity) x 8 yaw fractions, chamfer-scored; warm-starts arm rotvecs; identity ties win (zero regression). algo_version m0b_v14_1.
- `1257f62` v14.2: M0a depth-debow + output gate; arm-aware band measurement. algo_versions m0a_v14_2 + m0c_v14_2 (both bust checkpoints).
- `5442535` session notes (M1a pass + M1b handoff).

## Root causes + learnings (the forensic record)
1. **M1a subject_01 first fail (23:12 11-28):** arms held ~12"/30cm from body broke the rigid template alignment (align_chamfer_m 0.1399 vs 3-5cm healthy) → contorted fit → plausibility gate refused (clean fail, by design). Fixed by v14.1 sweep.
2. **M1a subject_02 "alien" Anny:** SAM 3D Body reconstructed the body BENT IN DEPTH — a banana, not a barrel. Every cross-section human-sized (20-25cm) but z-center drifts with height (chest +0.18m, hips +0.04m, thighs +0.01m) → 0.687m global depth (h/d 2.37). The FIT was innocent — it faithfully copied a broken M0a input. Fixed by v14.2 `_depth_debow`: robust deg-2 poly fit to slice z-medians, flatten to legs' plumb line (0.10-0.30H), applied only when h/d < 3.0. Validated on real mesh: 0.687m → 0.376m. Plus new M0a output gate: still-implausible mesh after debow = loud RuntimeError, never silently exported.
3. **subject_01 hips 212cm:** hips measurement band arm-swamped (1942/2098 slice pts were arm/hand at 12in abduction); RANSAC ellipse discarded ("outside anatomical bounds") → raw-hull fallback wrapped tape around ARMS. Fixed in v14.2: strip laterally-separated arm clusters (>0.165*H from chest-band centerline) BEFORE hull/ellipse. Validated: 212.09 → 115.72cm, all bands "ellipse-inlier hull | arm-stripped".
4. **IMPORTANT correction from J (13:36):** subject_01's Anny mesh was FINE visually — only subject_02 was the alien. The 212cm hips was a measurement-stage bug (number), not a mesh bug. Do not over-diagnose; J's eyes are the gate instrument.
5. **Capture protocol (validated):** fitted clothing, arms slightly abducted 10-15° (hand's-width at bicep — NOT more; 12" breaks alignment), 2-3m distance, chest-height camera, no 0.5x ultrawide, full body in frame. Same pose both subjects produced one fine + one broken mesh → pose is NOT the main variable; per-photo depth inference is.

## Colab deploy state
- Runtime live, v14.2 deployed via scratch cell (J re-sent code 15:02 for re-deploy). Deploy cell pattern: os.chdir('/content') FIRST (ghost-CWD lesson), rmtree repo, files.upload() → write bytes to disk, extract, refresh Drive backup zip.
- Gotchas on record: (a) never re-run Cell 1 on live runtime; (b) kernel CWD persists across cells — rmtree'ing the CWD tree breaks files.upload() (the v13 FileNotFoundError saga); (c) files.upload() returns bytes in memory, must write to disk before zipfile.
- v14.2 zip: `~/Downloads/ai-wardrobe-code-v14-2.zip` (also workspace copy). Same zip covers M1b (12 tuning markers verified).

## App/OTA state
- Current OTA: group `cd533724-d99e-466d-bf71-749ec11acae8` (preview branch, runtime 1.0.0, commit f9df036 = M1a/M1b merge). App has 3-subject capture flow + M1b GO/NO-GO UI. NO new OTA needed for M1b — zero app commits since.
- EAS dashboard: expo.dev/accounts/iclawdius-org/projects/ai-wardrobe/updates/cd533724-d99e-466d-bf71-749ec11acae8

## M1b drill (handed to J 14:22, voice note)
1. Tape measurements (chest/waist/hips) for the 3 subjects — real tape, snug not digging.
2. App → M1b card → subject_01 → attach same photo → FILL IN tape numbers (triggers tuning) → Run.
3. Worker: multi-seed fit (seeds 42/137/2026), tunes Anny semantics toward tape, computes before/after MAE.
4. Pass = after-tuning MAE < 2.0cm + tuning overlay hugs reference bands. Job record has verdict field (literal PASS/FAIL). Repeat per subject.
5. Expect a few min per run on L4 (3 seeds x 3 fits).
- On numbers landing: verify MAE math before J taps Confirm.

## Session-state conventions (J's preferences)
- VOICE NOTES for remainder of session (2026-11-29 13:34 directive): Kokoro, US accent, voice af_heart, `~/.kokoro-venv`, pattern: text → KPipeline(lang_code='a') → 24kHz wav → ffmpeg libopus 48k ogg → MEDIA: line. Text summary alongside is welcome.
- When J asks for code: send ONLY the copy-pasteable code block, no prose.
- J's rubric questions deserve the rubric FIRST, then diagnosis. His eyes = the gate instrument for visual gates.

## Open items
- M1b runs + confirmation (pending J's tape measurements).
- GitHub push blocked — J needs to restore auth (PAT deleted from keychain 11-28) or push himself. main + tags local only.
- Localbids cron jobs + PepDirect MCP server decision (4 questions pending from 11-28, see memory/2026-11-28.md) — unrelated, parked.
- Forensic artifacts for reference: /tmp/m1a_artifacts/ (subject meshes, renders, debow proof) + workspace media/m1a-debug/ — disposable; findings recorded here.

# ✅ M1b CONFIRMED PASS — 2026-11-29 20:21 EST (J in Gate Dashboard)

HARD NUMERIC GATE CLEARED on v16 (the upside-down fix). The full arc: v14 alignment sweep → v15 rest-frame → v16 H0 (meshes upside-down since day one) + exact-hull tuning loss. Tuning now improves every subject below the 0.79in MAE gate. Tagged m1b-pass at 43286ee. M0 + M1 complete. Next: M2a (Single-Garment Drape).

# ✅ M2a CONFIRMED PASS — 2026-11-29 21:53 EST (J in Gate Dashboard)

v18 body-tailored tee validated on BOTH subjects: s01 0 clip verts all 4 poses (~15mm median), s02 1 clip vert total (gate OK), both contact sheets visually natural fit. Budget: ~9s/$0.002 vs 2min/$0.05. Tagged m2a-pass at a880d10. M0+M1+M2a complete. Next: M2b (4-pose sweep) — code already deployed in v17/v18; just run the M2b card.

# `spike/exports/` — Gate Output Convention

Every Colab spike script (`m0_reconstruct.py`, `m0_mhr_to_anny.py`, `m0_measurements.py`, `m2_drape.py`, `m3_compose.py`) writes visual proof artifacts (`.png`), mobile-ready 3D meshes (`.glb`), and structured metrics (`.json`) into this directory and atomically updates `manifest.json`.

## File Naming Convention
- `manifest.json` — index read by the dev-only `app/dev/SpikeGateScreen.tsx`
- `m0a_reconstruct_<subject>.png`
- `m0b_mhr_vs_anny_<subject>.png`
- `m0c_measurements_<subject>.png`
- `m1b_tuning_overlay_<subject>.png` & `m1b_accuracy_<subject>.json`
- `m2a_drape_<subject>_<garment>.png` / `m2b_drape_<subject>_<garment>.png`
- `m3a_compose_<subject>.png` / `m3b_compose_<subject>.png`
- `m3b_diff_<subject>.png` & `m3b_determinism_<subject>.json`
- `m3b_dressed_avatar_<subject>.glb` (loaded by `lib/rendering3d/AvatarScene.tsx` for M4a/M4b)

Committed runs are kept lightweight (PNGs/JSONs for `SPIKE-REPORT.md`); large raw checkpoints stay in `spike/runs/` (gitignored if desired) or Google Drive.

# AI Wardrobe — Feasibility Spike Pipeline (`spike/`)

Authoritative spec: [MVP-PLAN.md](../MVP-PLAN.md) & [SESSION-NOTES-2026-11-27.md](../SESSION-NOTES-2026-11-27.md).

**Architecture:** The mobile app (`app/dev/GateDashboardScreen.tsx`) is the milestone confirmation surface. Google Colab runs as a **headless GPU worker** (`spike/worker.py`) polling the Supabase `spike_jobs` table and publishing `.glb` meshes, overlay PNGs, and measurement JSON to the `spike-artifacts` bucket.

---

## 1. Headless Colab GPU Worker Setup (One-Time)

1. Apply the Supabase SQL migration [`supabase/spike_jobs.sql`](../supabase/spike_jobs.sql) in the Supabase SQL Editor (creates `spike_jobs`, `spike_gates`, RLS policies, and the `spike-artifacts` public bucket).
2. Open [`spike/m0_reconstruct.ipynb`](m0_reconstruct.ipynb) in Google Colab (Google AI Ultra plan).
3. Select **Runtime → Change runtime type → L4 or A100 GPU** (~12 GB+ VRAM required for Meta SAM 3D Body).
4. Add Colab Secrets (left sidebar 🔑 icon):
   - `SUPABASE_URL` — `https://tmcfiscdluwwpkcaeyky.supabase.co`
   - `SUPABASE_SERVICE_ROLE_KEY` — service role key from Supabase Project Settings → API
   - `HF_TOKEN` — Hugging Face token with access to `facebook/sam-3d-body-dinov3`
   - `REPO_URL` *(optional)* — git URL to clone `/content/ai-wardrobe` automatically
5. Run **Cell 1 (Setup)** once per Colab session (mounts Google Drive cache at `/content/drive/MyDrive/ai-wardrobe-spike-cache/` so weights and checkpoints persist across resets).
6. Run **Cell 2 (Start Headless GPU Worker)** — polls `spike_jobs` every 15s and streams logs cleanly. Leave it running while you capture photos, inspect 3D `.glb` meshes, and confirm gates in the app.

### Local Worker Smoke Test (Optional)
```bash
export SUPABASE_URL="https://tmcfiscdluwwpkcaeyky.supabase.co"
export SUPABASE_SERVICE_ROLE_KEY="<service-role-key>"
python spike/worker.py --once --synthetic
```

---

## 2. Standalone CLI Scripts (Debugging)

All stage scripts remain usable standalone for debugging. They save atomic JSON checkpoints under `spike/runs/<subject_id>/`. Pass `--force` to bypass a checkpoint, or `--synthetic` for a local CPU smoke test without GPU weights.

### M0a — SAM 3D Body Inference (`m0_reconstruct.py`)
```bash
python spike/m0_reconstruct.py \
  --image /path/to/public_test.jpg \
  --subject-id public_test
```

### M0b — MHR → Naver Anny Conversion (`m0_mhr_to_anny.py`)
```bash
python spike/m0_mhr_to_anny.py \
  --mhr-npz spike/runs/public_test/mhr_params.npz \
  --subject-id public_test
```

### M0c & M1b — `clad-body` ISO 8559-1 Measurements & Tuning (`m0_measurements.py`)
```bash
# M0c untuned extraction
python spike/m0_measurements.py \
  --anny-dir spike/runs/public_test \
  --subject-id public_test

# M1b measurement tuning against real tape ground truth (HARD GO/NO-GO: MAE < 2.0 cm)
python spike/m0_measurements.py \
  --anny-dir spike/runs/subject_01 \
  --subject-id subject_01 \
  --target-chest 96.5 --target-waist 81.0 --target-hips 98.5
```

### M2a & M2b — Physics Garment Drape (`m2_drape.py`)
```bash
# M2a / M2b 4-pose sweep (uses bundled stand-in quad tee spike/assets/standin_tee.obj)
# Prefers anny_tuned.npz (M1) and falls back to anny_mesh.npz for M0-only subjects
python spike/m2_drape.py \
  --body-npz spike/runs/subject_01/anny_tuned.npz \
  --subject-id subject_01 \
  --garment-type tee \
  --poses a_pose_front,a_pose_side,a_pose_back,a_pose_three_quarter
```

### M3a & M3b — Deterministic Multi-Garment Layering (`m3_compose.py`)
```bash
# M3a 2-garment stack (tee + pants)
python spike/m3_compose.py \
  --body-npz spike/runs/subject_01/anny_tuned.npz \
  --subject-id subject_01 \
  --layers pants,tee --tuck-mode untucked

# M3b 3-garment stack + SHA-256 / solid-black diff determinism proof (HARD GO/NO-GO)
python spike/m3_compose.py \
  --body-npz spike/runs/subject_01/anny_tuned.npz \
  --subject-id subject_01 \
  --layers pants,tee,jacket --tuck-mode untucked
```

---

## 3. MVP Sub-Gates Map (Mirroring `MVP-PLAN.md`)

| Gate | Name | Worker Pipeline | Pass Criteria | Hard Gate |
|---|---|---|---|---|
| `M0a` | SAM 3D Body Bring-Up | `m0_reconstruct` (+ M0 chain) | **SEE (in-app):** Clean 3D MHR body mesh rotating in `AvatarScene` from 1 clothed photo. | — |
| `M0b` | MHR-to-Anny Conversion | `m0_mhr_to_anny` | **SEE (in-app):** Same person in Naver Anny topology side-by-side with MHR (~10mm benchmark). | — |
| `M0c` | Clad-Body Measurements | `m0_measurements` | **SEE (in-app):** Colored ISO 8559-1 bands + chest/waist/hips cm table. | — |
| `M1a` | 3-Subject Capture & Recon | `m0_reconstruct` chain (×3) | **SEE (in-app):** 3 real subjects reconstructed cleanly from clothed photos. | — |
| `M1b` | Measurement Tuning vs. Tape | `m0_measurements` (tuned) | ⚠️ **MAE < 2.0 cm** after tuning vs. tape + before/after overlay renders. | ⭐ **GO/NO-GO #1** |
| `M2a` | Single-Garment Drape (1 Pose) | `m2_drape` (`a_pose`) | **SEE (in-app):** Garment draped cleanly (no clipping/floating); **<$0.05** & **<2 min**. | — |
| `M2b` | 4-Pose Drape Sweep | `m2_drape` (4 poses) | **SEE (in-app):** 4-pose contact sheet with clean drape across all poses. | — |
| `M3a` | 2-Garment Layering (Tee + Pants) | `m3_compose` (`pants,tee`) | **SEE (in-app):** Clean waist overlap and seam junctions, zero clipping. | — |
| `M3b` | 3-Garment Stack & Determinism | `m3_compose` (`pants,tee,jacket`) | **SEE (in-app):** Jacket occludes tee+pants AND diff frame is **solid black**. | ⭐ **GO/NO-GO #2** |
| `M4a` | Anny Body in `expo-gl` on Phone | Body `.glb` in `AvatarScene` | **SEE/FEEL (in-app):** Tuned Anny `.glb` loads & rotates smoothly on phone. | — |
| `M4b` | Dressed Avatar on Phone + FPS | Dressed `.glb` in `AvatarScene` | **SEE (in-app):** Dressed multi-garment avatar on phone; ⚠️ sustains **~30 fps**. | — |
| `M5` | End-to-End Vertical Slice | Full chain | **SEE (in-app):** Final dressed avatar + share overlay + timing/cost log (**<$0.10/subject**). | **Exit Gate** |

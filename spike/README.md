# AI Wardrobe — Feasibility Spike Pipeline (`spike/`)

Authoritative spec: [MVP-PLAN.md](../MVP-PLAN.md) & [SESSION-NOTES-2026-11-27.md](../SESSION-NOTES-2026-11-27.md).

This directory contains the checkpoint-safe, idempotent Colab pipeline scripts covering gates **`M0a`–`M3b`** (with `.glb` and manifest exports feeding **`M4a`/`M4b`** on-device mobile rendering and **`M5`** end-to-end vertical slice).

---

## 1. Google Colab Run Instructions

### Runtime & Hardware
1. Open `spike/m0_reconstruct.ipynb` in Google Colab (Google AI Ultra plan).
2. Set **Runtime → Change runtime type → Hardware accelerator: GPU (L4 or A100)** — Meta **SAM 3D Body** requires ~12 GB VRAM (~80s/subject on L4).
3. Authenticate with Hugging Face (`huggingface-cli login`) for `facebook/sam-3d-body-dinov3`.

### Google Drive Mount & Weight Caching
`spike/common.py` automatically mounts `/content/drive` when running in Colab and points `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, and `TORCH_HOME` at:

```text
/content/drive/MyDrive/ai-wardrobe-spike-cache/
```

This avoids ~66s cold model downloads every time an ephemeral Colab runtime resets.

### Installing Dependencies in Colab
```bash
pip install -r spike/requirements.txt
pip install git+https://github.com/naver/anny.git
pip install git+https://github.com/datar-psa/clad-body.git
git clone --depth 1 https://github.com/facebookresearch/sam-3d-body.git /content/sam-3d-body
pip install -e /content/sam-3d-body
export PYTHONPATH=/content/sam-3d-body:$PYTHONPATH
```

Optional (only if running `--engine blender` in `m2_drape.py`; default `--engine pbd` requires no extra system packages):
```bash
apt-get update -qq && apt-get install -y -qq blender
```

---

## 2. Running Each Gate Script

All scripts save atomic JSON checkpoints under `spike/runs/<subject_id>/` and publish visual artifacts + status metadata to `spike/exports/manifest.json` (read by the dev-only `SpikeGateScreen` in the mobile app). Pass `--force` to bypass a checkpoint, or `--synthetic` for a local CPU smoke test without GPU weights.

### M0a — SAM 3D Body Inference (`m0_reconstruct.py`)
```bash
python spike/m0_reconstruct.py \
  --image /content/drive/MyDrive/ai-wardrobe-spike-inputs/public_test.jpg \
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
# M2a single pose
python spike/m2_drape.py \
  --body-npz spike/runs/subject_01/anny_tuned.npz \
  --subject-id subject_01 \
  --garment-type tee \
  --garment-mesh /content/drive/MyDrive/ai-wardrobe-spike-inputs/stock_tee.glb \
  --poses a_pose

# M2b 4-pose sweep
python spike/m2_drape.py \
  --body-npz spike/runs/subject_01/anny_tuned.npz \
  --subject-id subject_01 \
  --garment-type tee \
  --poses a_pose,t_pose,relaxed_stand,quarter_turn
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

## 3. MVP Sub-Gates Checklist (Mirroring `MVP-PLAN.md`)

| Status | Gate | Name | Script / Screen | Pass Criteria | Hard Gate |
|---|---|---|---|---|---|
| [ ] | `M0a` | SAM 3D Body Bring-Up | `spike/m0_reconstruct.py` | **SEE:** Clean 3D MHR body mesh rendered from 1 public test photo; weights load from Google Drive cache on repeat runs. | — |
| [ ] | `M0b` | MHR-to-Anny Conversion | `spike/m0_mhr_to_anny.py` | **SEE:** Same person in Naver Anny topology side-by-side with M0a MHR mesh; faithful proportions (benchmark ~10mm error). | — |
| [ ] | `M0c` | Clad-Body Measurements | `spike/m0_measurements.py` | **SEE:** Anny mesh with colored ISO 8559-1 circumference bands + plausible chest/waist/hips cm callouts. | — |
| [ ] | `M1a` | 3-Subject Capture & Recon | `spike/m0_reconstruct.py` (×3) | **SEE:** 3-panel comparison sheet pairing each real subject's clothed photo beside their reconstructed Anny render. | — |
| [ ] | `M1b` | Measurement Tuning vs. Tape | `spike/m0_measurements.py` | ⚠️ **MAE < 2.0 cm** after tuning vs. tape across all 3 subjects + before/after accuracy table + natural-looking overlay renders. | ⭐ **GO/NO-GO #1** |
| [ ] | `M2a` | Single-Garment Drape (1 Pose) | `spike/m2_drape.py --poses a_pose` | **SEE:** Commercial-OK stock garment draped naturally on tuned Anny body (no clipping/floating); **<$0.05** & **<2 min**. | — |
| [ ] | `M2b` | 4-Pose Drape Sweep | `spike/m2_drape.py` (4 poses) | **SEE:** 4-pose contact sheet with clean drape across all poses; **<$0.05** & **<2 min** per garment. | — |
| [ ] | `M3a` | 2-Garment Layering (Tee + Pants) | `spike/m3_compose.py --layers pants,tee` | **SEE:** Clean waist tuck/overlap semantics and seam junctions with zero clipping or z-fighting. | — |
| [ ] | `M3b` | 3-Garment Stack & Determinism | `spike/m3_compose.py --layers pants,tee,jacket` | **SEE:** Jacket cleanly occludes tee+pants AND re-render diff frame is **solid black** (identical SHA-256 pixel hash). | ⭐ **GO/NO-GO #2** |
| [ ] | `M4a` | Anny Body in `expo-gl` on Phone | `lib/rendering3d/AvatarScene.tsx` | **SEE/FEEL:** Tuned Anny `.glb` loads cleanly on physical phone via `expo-gl` / R3F with smooth touch rotation. | — |
| [ ] | `M4b` | Dressed Avatar on Phone + FPS | `app/dev/SpikeGateScreen.tsx` | **SEE:** Dressed multi-garment avatar on mid-range phone matching Colab renders; ⚠️ sustains **~30 fps** during rotation. | — |
| [ ] | `M5` | End-to-End Vertical Slice | Full chain → `SPIKE-REPORT.md` | **SEE:** Share-image artifact (real subject + 2 draped garments) + full timing/cost log benchmarking **<$0.10/subject**. | **Exit Gate** |

# SDXL + InstantID Identity-Conditioned Reconstruction (`v99`)

Implements [directives/2026-12-23-rebuild-directive.md](../directives/2026-12-23-rebuild-directive.md) — full latent-image regeneration with persistent facial identity conditioning (IP-Adapter Resampler + IdentityNet ControlNet) inside `approach2_worker`.

---

## 1. Licensing Disclosure & Commercial Deployment Path (Directive §§2, 15)

| Component | Source | License Status | Commercial Deployment Action |
|---|---|---|---|
| Base generator | `stabilityai/stable-diffusion-xl-base-1.0` | CreativeML Open RAIL++-M | Review license terms before commercial distribution. |
| InstantID pipeline code | `instantX-research/InstantID` (vendored in `approach2_worker/instantid/`) | Apache-2.0 | Permissive code license (retained verbatim copyright headers). |
| InstantID adapter checkpoints (`ip-adapter.bin`, `ControlNetModel`) | `InstantX/InstantID` | **RESEARCH-ONLY (non-commercial)** | **MUST NOT** be shipped as unrestricted commercial software. Obtain a commercial license from the rights holders or train/replace with a commercially licensed identity adapter before commercial launch. |
| Face recognition encoder (`antelopev2` / `buffalo_l`) | InsightFace model zoo | **RESEARCH-ONLY (non-commercial)** | Obtain commercial license from InsightFace or swap for a commercially licensed/open-trained recognition encoder before commercial launch. |

**Commercial replacement path:**
1. Validate architecture feasibility first using this research stack (Experiments A–D).
2. Before any commercial release, either (a) execute commercial licenses for the restricted adapter and face-recognition checkpoints, or (b) replace the face encoder with a commercially licensed/permissively licensed encoder and train a general-purpose identity adapter on an explicitly consented, licensed multi-identity dataset following Directive §§9–11 (multi-level reconstruction loss with frozen face encoder, differentiable alignment/decoding, and held-out identity validation).
3. Treat biometric reference embeddings as sensitive data; never train on unconsented scraped facial datasets.

---

## 2. Exact Reproducible Configuration

### Models & Loader Semantics

| Role | Repo / Pack | Subfolder / File | Loader Semantics |
|---|---|---|---|
| Base SDXL model | `stabilityai/stable-diffusion-xl-base-1.0` | (repo root) | `StableDiffusionXLInstantIDImg2ImgPipeline.from_pretrained(base, controlnet=controlnet, torch_dtype=torch.float16)` |
| IdentityNet ControlNet | `InstantX/InstantID` | `subfolder="ControlNetModel"` | `ControlNetModel.from_pretrained("InstantX/InstantID", subfolder="ControlNetModel", torch_dtype=torch.float16)` — **NEVER** pass `"InstantX/InstantID/ControlNetModel"` as a repo ID (HF returns HTTP 404). |
| Identity IP-Adapter | `InstantX/InstantID` | `ip-adapter.bin` | `hf_hub_download("InstantX/InstantID", "ip-adapter.bin")` -> `pipe.load_ip_adapter_instantid(ip_bin)` after `pipe.cuda(dtype=torch.float16)` (matches official `infer_img2img.py`). |
| Face detector & encoder | InsightFace `antelopev2` (InstantID) + `buffalo_l` (QA) | `antelopev2` ONNX pack (`glintr100.onnx`, `scrfd_10g_bnkps.onnx`, `1k3d68.onnx`, `2d106det.onnx`, `genderage.onnx`) | `FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])`, `prepare(ctx_id=0, det_size=(640, 640))` + synthetic self-test (`np.zeros((640, 640, 3), np.uint8)`). All 5 `antelopev2` ONNX files prefetched FLAT from ungated `DIAMONIK7777/antelopev2` into `/root/.insightface/models/antelopev2/` by `runpod/bootstrap.sh` (`buffalo_l` kept in `/root/.insightface/models/buffalo_l/` for `perception.py` ArcFace QA). |

### Inference Parameters & Payload Overrides

Defaults follow Directive §5 and can be overridden per job in `approach2_jobs.payload`:

| Payload Key | Engine Parameter | Default | Suggested Sweep Range |
|---|---|---|---|
| `polish_backend` | Backend selector | `"instantid"` (explicit) | `"instantid"` |
| `polish_strength` | `strength` | `0.85` | `0.65 – 0.95` |
| `polish_ip_scale` | `ip_adapter_scale` | `0.8` | `0.6 – 1.0` |
| `polish_cn_scale` | `controlnet_conditioning_scale` | `0.8` | `0.6 – 1.0` |
| `polish_steps` | `num_inference_steps` | `30` | `30 – 40` |
| `polish_guidance` | `guidance_scale` | `5.0` | `4.0 – 7.0` |
| `polish_ablation` | Ablation switch | `"none"` | `"none"` \| `"no_identity"` |
| `polish_prompt_override` | `prompt_override` | Directive §12 prompt | Optional verbatim string |
| `seed` (engine kwarg) | `seed` | `42` | Fixed seed across A–D comparisons |

### Pipeline Behavior (Directive §§4–8)

- **No L1 polish / no silent fallback (`worker.py` v94+):** Raw upload passes directly (`rgb_l1 = rgb`). Any L2 / face-detection / inference error raises `RuntimeError` loudly with exception type and traceback tail.
- **Identity embedding extraction (`extract_identity_embedding`):**
  1. Detects all faces on the full source image and selects the largest face by bbox area (verifies detection BEFORE generation; fails loud if none).
  2. Draws 5-point IdentityNet landmarks (`draw_kps`) mapped to the **full-body source composition**.
  3. Extracts a context-expanded, aspect-preserving facial crop (`pad_x=0.6`, `pad_y=0.8`).
  4. Upscales **only when** `min(crop_h, crop_w) < 512` (target min side `640`, LANCZOS4) for encoder input compatibility.
  5. Re-detects and aligns on the context crop, extracts an L2-normalized 512-d embedding (averaging + L2-renormalizing any `extra_refs` portraits), and stores alignment metadata (`det_score`, `bbox_full`, `crop_box`, `upscale_factor`, `encoder_input_size`, `kps_full`, `embedding_norm`, `raw_embedding_norm`, `extra_refs_used`) in `result.polish.l2.instantid.alignment`.
- **Full-image reconstruction:** Aspect-preserving SDXL canvas (`min_side=1024`, `max_side=1344`, rounded to multiples of `64`). No foreground freezing and no pixel compositing inside `InstantIDEngine`.
- **Structural conditioning hook (`prepare_structural_conditioning`):** Clean stub for Experiment C (`mode="none"` is a no-op; `"pose"` / `"depth"` raise `NotImplementedError` until a verified SDXL Pose/Depth ControlNet checkpoint is pinned and wrapped in `MultiControlNetModel([identitynet, struct_cn])`). No unverified checkpoint downloads.
- **Two-stage local facial refinement (`refine_face_local`):** Explicitly deferred (`NotImplementedError`). `StableDiffusionXLInstantIDImg2ImgPipeline` does not expose a masked inpainting API; per Directive §8 we do not fabricate unsupported diffusers kwargs or silently paste raw pixels.

### Default Prompts (Directive §12)

- **Prompt (`PROMPT_INSTANTID_DIRECTIVE`):** Directive §12 verbatim editorial reconstruction prompt.
- **Negative prompt (`NEGATIVE_PROMPT_INSTANTID`):** Directive §12 verbatim negative prompt.

---

## 3. Controlled Ablation Experiments A–D (Directive §13)

Run all four experiments on the **same source photograph, prompt, dimensions, and seed (`42`)** without supplying any external proprietary/ChatGPT render as a runtime reference. Set `"skip_l2_gates": true` during measurement runs so raw outputs are preserved for side-by-side comparison and offline evaluation via `scripts/eval_identity.py`.

| Exp | Name | Payload Configuration | What It Measures |
|---|---|---|---|
| **A** | **No identity conditioning (baseline)** | `{"polish_backend": "instantid", "polish_ablation": "no_identity", "polish_strength": 0.85, "polish_steps": 30, "polish_guidance": 5.0, "skip_l2_gates": true}` | Forces `ip_adapter_scale=0.0` and `controlnet_conditioning_scale=0.0` while keeping SDXL img2img, prompt, canvas, and seed identical. Establishes baseline identity drift and proves the identity adapter actively shapes the face. |
| **B** | **Identity conditioning only** | `{"polish_backend": "instantid", "polish_ablation": "none", "polish_strength": 0.85, "polish_ip_scale": 0.8, "polish_cn_scale": 0.8, "polish_steps": 30, "polish_guidance": 5.0, "skip_l2_gates": true}` | Activates normalized face embedding (IP-Adapter) + full-composition IdentityNet facial landmarks. Follow with single-variable sweeps (`strength` 0.65–0.95, `ip_scale` 0.6–1.0, `cn_scale` 0.6–1.0, `steps` 30–40). |
| **C** | **Identity + body structure** | Reserved (`structural_cond={"mode": "pose" \| "depth"}` via `MultiControlNetModel`) | Adds verified SDXL Pose or Depth ControlNet alongside IdentityNet (`prepare_structural_conditioning`) to test whether anatomical/body-proportion drift decreases without losing scene reconstruction. |
| **D** | **Full pipeline + evaluation** | Pass-1 global reconstruction (best B/C config) + optional Pass-2 `refine_face_local` (once verified SDXL InstantID inpaint pipeline is wired) + `scripts/eval_identity.py --calibrate` | End-to-end verification of all 8 Directive §14 success criteria (identity cosine vs calibrated subject distribution, silhouette IoU / area ratio / height ratio, visual inspection of lighting, skin/beard detail, and background coherence). |

### Telemetry Captured Per Run

Every InstantID run records into `result.polish.l2.instantid` (and `result.polish.l2.ablation`):
- Exact model IDs (`models`) and research license note (`licensing_note`)
- `ablation` (`"none"` or `"no_identity"`)
- `input_resolution`, `input_aspect`, `canvas_resolution`, `canvas_aspect`
- Effective `params` (`strength`, `ip_adapter_scale`, `controlnet_conditioning_scale`, `num_inference_steps`, `guidance_scale`), `seed`
- Full `alignment` metadata (face detection score, bbox, crop box, upscale factor, encoder input size, embedding dim/norm, `extra_refs_used`)
- `runtime_sec` and `peak_vram_mb`
- Worker-level `arcface_cosine`, `body_drift`, and `calibration`

### Offline CPU Evaluation

```bash
python3 scripts/eval_identity.py original.png generated_expB.png --calibrate
```

Reuses `approach2_worker.photo_polish.identity_cosine`, `body_drift_metrics`, `body_drift_fail`, and `calibrate_identity` directly on CPU (`CPUExecutionProvider`).

---

## 4. Init-Chain Verification Table (`v95` → `v99` Zero-GPU Preflight)

| Step | Target | Zero-GPU Check Performed | Result | Remaining GPU-Only Verification |
|---|---|---|---|---|
| **1. Syntax & Imports** | All modified Python files + vendored `approach2_worker/instantid/**` | `ast.parse` on all changed/new files; every imported symbol from vendored `instantid/` verified as a real `class`/`def` in the vendored tree; zero `assert False` remaining in vendored pipelines. | **PASS** | Runtime import inside pod venv (`torch 2.6.0`, `diffusers`, `insightface`). |
| **2. Base & ControlNet Weights** | `stabilityai/stable-diffusion-xl-base-1.0` & `InstantX/InstantID` (`subfolder="ControlNetModel"`) | Live HF API + resolve probes: SDXL API `HTTP 200` (`gated=False`); InstantID API `HTTP 200` (`has_ip=True`, `has_cn=True`); `/resolve/main/ControlNetModel/config.json` `HTTP 200` (`_class_name=ControlNetModel`, `conditioning_channels=3`); `/api/models/InstantX/InstantID/ControlNetModel` confirmed `HTTP 404` (subfolder semantics verified). Verified loaded 7/7 on pod in v97 (`20261223_223146.log`). | **PASS** | — (confirmed live in v97 pod log). |
| **3. IP-Adapter Weights** | `InstantX/InstantID` -> `ip-adapter.bin` | Live HF `HEAD /resolve/main/ip-adapter.bin` `HTTP 200` (`1,691,134,141` bytes); `load_ip_adapter_instantid` + `set_ip_adapter_scale` verified defined in vendored img2img pipeline; `hasattr(pipe, "enable_vae_slicing")` guarded (v96 bug #14); confirmed loaded in v97 pod log. | **PASS** | — (confirmed live in v97 pod log). |
| **4. InsightFace (`antelopev2`, v95–v97)** | `FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])` | **FAILED ON POD IN v97 (`b90047dc`)**: `antelopev2.zip` packed a nested `antelopev2/` top-level dir (`antelopev2/scrfd_10g_bnkps.onnx`, etc.), causing files to unpack one level too deep inside `/root/.insightface/models/antelopev2/` and hitting `assert "detection" in self.models` at `face_analysis.py:160` (bug #15). | **FAIL (superseded by v98/v99)** | Superseded by flat ungated `antelopev2` install in v99 below. |
| **4b. InsightFace (`buffalo_l`, v98)** | `FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])` + synthetic self-test + `bootstrap.sh` prefetch | Mechanically succeeded end-to-end on pod in v98 (`8958fa41`, 94.5s, 14.7GB peak), **BUT** `arcface_cosine = -0.0376` due to embedding-space mismatch (bug #16: `buffalo_l/w600k_r50` is out-of-distribution for InstantID's `antelopev2/glintr100`-trained Resampler). Kept prefetched solely for `perception.py` ArcFace QA. | **MECH PASS / QUALITY FAIL (bug #16)** | Superseded for InstantID by `antelopev2` in v99 below. |
| **4c. InsightFace (`antelopev2`, v99)** | `FaceAnalysis(name="antelopev2", providers=["CPUExecutionProvider"])` via ungated mirror (`DIAMONIK7777/antelopev2`), flat install | All 5 ONNX files (`glintr100.onnx` 260.7MB, `scrfd_10g_bnkps.onnx` 16.9MB, `1k3d68.onnx` 143.6MB, `2d106det.onnx` 5.0MB, `genderage.onnx` 1.3MB) verified `HTTP 200` on `https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/`; `runpod/bootstrap.sh` prefetches all 5 FLAT via `prefetch_file_with_watchdog` (aria2c/curl) directly into `/root/.insightface/models/antelopev2/` (no zip extraction -> bug #15 cannot recur) and lists dir contents at boot; `instantid_engine.py` uses `face_analysis="antelopev2"`, retains `CPUExecutionProvider`, `ctx_id=0`, `det_size=(640, 640)`, synthetic self-test (`[instantid] face-app self-test OK: antelopev2 loaded`), `hasattr(pipe, "enable_vae_slicing")` guard, and logs raw embedding norm (`WARNING` if `> 4.0`) while conditioning on `f.normed_embedding`. `buffalo_l` prefetch retained for `perception.py`. | **PASS (static + live HF 200 verify)** | First live GPU run with `antelopev2/glintr100` embeddings into `InstantX/InstantID` IP-Adapter Resampler + IdentityNet; verify `arcface_cosine` and face fidelity vs source. |
| **5. Pipeline `__call__` & Control-Image Prep** | `StableDiffusionXLInstantIDImg2ImgPipeline.__call__` | Reconciled with official `infer_img2img.py` and `diffusers` 0.36/main signatures; removed `else: assert False` (~line 864, bug #13) via `_is_multi_controlnet(controlnet)`; added `ip_adapter_scale` kwarg + `int -> float` scale coercion; fixed `_np` NameError and full-frame kps overwrite in `instantid_engine.py`. | **PASS** (static + unit test; proven live in v98) | Live denoising pass with `antelopev2/glintr100` conditioning (both `ablation="none"` and `ablation="no_identity"`), measuring ArcFace cosine, body drift, runtime, and peak VRAM. |
| **6. Bundle Packaging & Pointers (`v99`)** | `v99` across 4 pointers + `/tmp/a2_worker_bundle_v99.zip` | `scripts/verify_pointers.py --expected v99` verified all 4 pointers (`approach2_worker/config.py`, `approach2_engine/config.py`, `runpod/bootstrap.sh`, `runpod/orchestrator.py`); built zip with exact required layout including `KNOWN_BUGS.md`; passed `bootstrap.sh` static verification. | **PASS** | Upload to Supabase + cold-boot pod test (outside this CPU-only session). |

## v98 result + embedding-space finding (2026-12-23 23:05 UTC)

**v98 run (job 8958fa41): pipeline mechanically SUCCESSFUL end-to-end for the first time.**
- buffalo_l loaded + self-test passed; face det 0.7982/0.8475; 512-d embedding, L2-norm 1.0
- SDXL 7/7 + ControlNet subfolder + ip-adapter loaded; denoise 30 steps @ strength 0.85 → 94.5s, 14.7GB peak
- Shipped generative image; fail-loud never fired; all gates skipped per test directive

**Quality metrics (raw, measurement batch):**
- arcface_cosine: **-0.0376** — generated face does not match subject
- body_drift: iou 0.325, area 1.85×, height 1.22× — body re-imagined
- Suspicious: raw_embedding_norm 21.4 pre-normalization (post-norm input was valid)

**ROOT-CAUSE ANALYSIS (embedding-space mismatch):**
InstantID's ip-adapter.bin Resampler was trained on **antelopev2/glinttr100** embeddings (per
official infer_img2img.py: `FaceAnalysis(name='antelopev2')`). v98 fed it **buffalo_l/w600k_r50**
embeddings — a different ArcFace checkpoint with a different embedding space. Out-of-distribution
conditioning → the IdentityNet could not anchor the face → drift. This is exactly directive
section 5's warning: verify the adapter is *actually* influencing output; with wrong-space
embeddings it cannot.

**THE FIX (v99, zero-GPU prep verified):**
- antelopev2's `glintr100.onnx` (+ `scrfd_10g_bnkps.onnx` detector) available ungated at
  `https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/{glintr100,scrfd_10g_bnkps}.onnx`
  (both verified HTTP 200; flat layout — no nested-zip problem, bug #15 does not recur)
- Install flat into `/root/.insightface/models/antelopev2/` at bootstrap; `FaceAnalysis(name="antelopev2")`
  then loads the EXACT encoder InstantID was trained against
- Detector can stay buffalo_l's det_10g (proven) or use scrfd_10g from the same pack — both
  SCRFD variants are interchangeable for insightface's insightface detector slot
- Licensing unchanged: research-only for both packs; already disclosed above

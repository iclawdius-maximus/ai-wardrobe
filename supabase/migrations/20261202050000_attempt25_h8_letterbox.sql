-- Attempt 25 / Cycle 4 (v26): H8 letterbox reference prep + avatar-only control
-- Prior verdicts: ALL environmental hypotheses eliminated (deps, LoRA, prompt,
-- quantization via A100 bf16 oracle). Mosaic signature = reference-photo
-- fragments painted as fabric. Prime suspect: garment cutouts stretched to
-- full canvas enter reference latents distorted.
-- Job A: H8 letterbox — 3-garment nf4, letterboxed native-aspect references
-- Job B: H8-control — avatar only, ZERO garment references (DiT purity check)
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage)
values
(
  'c5aae500-0000-4000-8000-0000000025a1',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v26_c5a_h8_letterbox',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','outerwear_closure','open','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g5_jeans','slot','bottom','z_index',10,'size','32x30','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/30f1139b-3c39-45df-80d7-646a1b687755/garment_cutout.png'),
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png'),
      jsonb_build_object('garment_id','g6_open_jacket','slot','outerwear','z_index',30,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/a515eb15-a278-474e-9ab8-67f16da7d444/garment_cutout.png')
    )
  ),
  'queued'
),
(
  'c5aae500-0000-4000-8000-0000000025b2',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v26_c5b_h8_control',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'upload_debug_images', true,
    'seed', 43,
    'layers', jsonb_build_array()
  ),
  'queued'
) on conflict (id) do nothing;

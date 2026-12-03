-- Attempt 28: reference-conditioning isolation on the 0.43 stack.
-- Avatar-only on 0.43 = CLEAN. 3-garment letterboxed on 0.43 = MOSAIC.
-- Isolate: does ref PREP (letterbox vs stretch) or ref COUNT corrupt denoising?
-- Job A: avatar + 1 garment (jeans), letterboxed refs (current default)
-- Job B: avatar + 1 garment (jeans), legacy stretched refs
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage)
values
(
  'c8bda800-0000-4000-8000-0000000028a1',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v27b_c8a_1g_letterbox',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png')
    )
  ),
  'queued'
),
(
  'c8bda800-0000-4000-8000-0000000028b2',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v27b_c8b_1g_stretch',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'letterbox_refs', false,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png')
    )
  ),
  'queued'
) on conflict (id) do nothing;

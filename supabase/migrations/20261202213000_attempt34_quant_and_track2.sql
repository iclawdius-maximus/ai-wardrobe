-- Attempt 34 (v34): TASK 1 quant_mode='nf4_safe' (Job A) + TASK 2 Track 2 FASHN VTON v1.5 outerwear eval (Job C)
-- Job A (d1ffe100-0000-4000-8000-0000000034a1): 3 garments (g5, g4, g6), quant_mode='nf4_safe', all v33c flags, seed=43
-- Job C (d1ffe100-0000-4000-8000-0000000002c1): avatar + jacket g6 ONLY, engine='track2_vton', vton_provider='fashn', aspect_fix=true, seed=43
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage, created_at)
values
(
  'd1ffe100-0000-4000-8000-0000000034a1',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v34_jobA_nf4_safe',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'quant_mode', 'nf4_safe',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'ref_mode', 'indices',
    'ref_scale', 'calibrated',
    'fit_mode', 'keyed',
    'aspect_fix', true,
    'vertical_qa', true,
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
  'queued',
  now()
),
(
  'd1ffe100-0000-4000-8000-0000000002c1',
  'outfit_render',
  'track2_vton',
  'out_o3_Jim_02_real_v34_jobC_track2_fashn_outer',
  jsonb_build_object(
    'engine', 'track2_vton',
    'vton_provider', 'fashn',
    'aspect_fix', true,
    'fit_mode', 'keyed',
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','outerwear_closure','open','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g6_open_jacket','slot','outerwear','z_index',30,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/a515eb15-a278-474e-9ab8-67f16da7d444/garment_cutout.png')
    )
  ),
  'queued',
  now() + interval '2 seconds'
) on conflict (id) do nothing;

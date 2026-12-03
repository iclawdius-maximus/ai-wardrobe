-- Attempt 29b: TASK 2 Job B retry (with USE_HUB_KERNELS=0) + 2 fast mosaic root-cause diagnostics.
-- 1) 29b3: TASK 2 Job B = avatar + 3 garments, ref_mode='indices' (exact TASK 2 spec)
-- 2) 29d1: Diag 1 = avatar + 1 garment (tee), ref_mode='indices', lightning_scheduler=true (shift=3, shift_terminal=None)
-- 3) 29d2: Diag 2 = avatar + 1 garment (tee), ref_mode='indices', lora_off_40step=true (base 2511 40-step cfg=4.0 on 0.43)
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage, created_at)
values
(
  'c9ce9000-0000-4000-8000-0000000029b3',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v29b_c9b_3g_indices',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'ref_mode', 'indices',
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
  'c9ce9000-0000-4000-8000-0000000029d1',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v29b_c9d1_1g_indices_lsched',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'ref_mode', 'indices',
    'lightning_scheduler', true,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png')
    )
  ),
  'queued',
  now() + interval '2 seconds'
),
(
  'c9ce9000-0000-4000-8000-0000000029d2',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v29b_c9d2_1g_indices_40step',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'lora_off_40step', true,
    'letterbox_refs', true,
    'ref_mode', 'indices',
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png')
    )
  ),
  'queued',
  now() + interval '4 seconds'
) on conflict (id) do nothing;

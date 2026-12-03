-- Attempt 32b: mark orphaned OOM-killed 32a1 as failed and queue fresh Job A (32a2) on v32b
-- (v32b keeps track1_qwen resident across IP-4 retries and adds piecewise vertical shoulder/hip alignment).
update public.approach2_jobs
set status = 'failed', stage = 'failed', error = 'container OOM during retry reload on v32; superseded by 32a2 on v32b'
where id = 'cfffc000-0000-4000-8000-0000000032a1' and status = 'running';

insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage, created_at)
values
(
  'cfffc000-0000-4000-8000-0000000032a2',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v32b_neckA_vertical_qa',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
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
) on conflict (id) do nothing;

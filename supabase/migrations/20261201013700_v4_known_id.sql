-- v4 job inserted at 01:27 has not been claimed by a ready worker (6 min idle,
-- zero "Processing" logs). Re-anchor it under a KNOWN id so it can be polled
-- directly via /v2/jobs/{id}; mark the original as superseded.
update public.approach2_jobs
set status = 'failed', error = 'superseded by known-id requeue', updated_at = now()
where job_type = 'outfit_render'
  and outfit_id = 'out_o3_Jim_02_real_v4_lorafix'
  and status = 'pending';

insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage)
values (
  'e4a2b6c1-7d8e-4f90-9a1b-2c3d4e5f6a7b',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v4_lorafix',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'int8',
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','outerwear_closure','open','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 42,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g5_jeans','slot','bottom','z_index',10,'size','32x30','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/30f1139b-3c39-45df-80d7-646a1b687755/garment_cutout.png'),
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png'),
      jsonb_build_object('garment_id','g6_open_jacket','slot','outerwear','z_index',30,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/a515eb15-a278-474e-9ab8-67f16da7d444/garment_cutout.png')
    )
  ),
  'queued'
) on conflict (id) do nothing;

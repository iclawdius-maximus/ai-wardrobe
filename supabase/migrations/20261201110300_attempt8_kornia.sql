-- Attempt 7 (c1f2a3b4) died pre-pip on a fresh morning runtime (kornia missing).
-- Requeue it as attempt 8 under a fresh known ID now that kornia is installed
-- and Cell 2 (v12 worker) is running. Seed 43 + alpha-composite fix still set.
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage)
values (
  'd2e3f4a5-b6c7-48d9-80b1-2d3e4f5a6b7c',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v8_seed43',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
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
) on conflict (id) do nothing;

update public.approach2_jobs
set status = 'failed', error = 'superseded - kornia missing at claim time', updated_at = now()
where id = 'c1f2a3b4-d5e6-47f8-9a0b-1c2d3e4f5a6b' and status = 'pending';

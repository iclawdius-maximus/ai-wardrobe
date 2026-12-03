-- Attempt 29 (TASK 3 + 0.43 signature & pip-stall validation):
-- Avatar-only control WITH real avatar_uri and apply_lock_control=true on v28 + diffusers 0.43.
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage)
values
(
  'c9ce9000-0000-4000-8000-0000000029c3',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v28_c9c_avatar_lock_control',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'precision', 'nf4',
    'qwen_cfg', 1.0,
    'apply_lock_control', true,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'seed', 43,
    'layers', jsonb_build_array()
  ),
  'queued'
) on conflict (id) do nothing;

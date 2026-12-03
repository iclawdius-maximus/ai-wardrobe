-- Canary v4: post-session-kill verification. If THIS one sits pending for
-- 3+ minutes, the VM is truly dead and RunPod gets a clean claim window.
insert into public.approach2_jobs (id, job_type, payload, stage)
values (
  'a1b2c3d4-0000-0000-0000-000000000004',
  'garment_digitize',
  jsonb_build_object(
    'purpose', 'zombie-detection-canary-v4-final',
    'garment_id', 'g1_fitted_tee',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g1_fitted_tee_source.jpg',
    'slot', 'inner_top'
  ),
  'queued'
) on conflict (id) do nothing;

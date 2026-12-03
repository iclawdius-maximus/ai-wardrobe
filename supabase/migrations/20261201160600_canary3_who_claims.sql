-- Canary v3: determine WHO is claiming jobs if Colab is really disconnected.
-- Another digitize canary - if it sits pending, Colab is truly dead and my
-- earlier 'running' reading was stale. If it gets claimed again, something
-- unexpected is alive.
insert into public.approach2_jobs (id, job_type, payload, stage)
values (
  'a1b2c3d4-0000-0000-0000-000000000003',
  'garment_digitize',
  jsonb_build_object(
    'purpose', 'zombie-detection-canary-v3',
    'garment_id', 'g1_fitted_tee',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g1_fitted_tee_source.jpg',
    'slot', 'inner_top'
  ),
  'queued'
) on conflict (id) do nothing;

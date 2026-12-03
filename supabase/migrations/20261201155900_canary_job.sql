-- Canary v2: 'garment_digitize' is an allowed job_type; the zombie check only
-- needs SOMETHING claimable. Use a digitize re-run of g1 as the canary.
insert into public.approach2_jobs (id, job_type, payload, stage)
values (
  'a1b2c3d4-0000-0000-0000-000000000002',
  'garment_digitize',
  jsonb_build_object(
    'purpose', 'zombie-detection-canary',
    'garment_id', 'g1_fitted_tee',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g1_fitted_tee_source.jpg',
    'slot', 'inner_top'
  ),
  'queued'
) on conflict (id) do nothing;

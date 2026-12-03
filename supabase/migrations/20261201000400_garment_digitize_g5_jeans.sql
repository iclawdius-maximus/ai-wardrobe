-- Digitize G5: Levi's-class medium-wash jeans (retail model shot).
insert into public.approach2_jobs (job_type, payload, stage)
values (
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g5_jeans',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g5_jeans_source.jpg',
    'slot', 'bottom',
    'size_label', 'unknown',
    'tier', 2,
    'source', 'retail_listing_photo'
  ),
  'queued'
);

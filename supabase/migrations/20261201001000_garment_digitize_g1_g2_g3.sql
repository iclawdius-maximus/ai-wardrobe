-- Digitize G1 (fitted tee baseline), G2 (too-tight henley), G3 (oversized hoodie).
-- Full 6-garment test set now sourced.
insert into public.approach2_jobs (job_type, payload, stage)
values
(
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g1_fitted_tee',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g1_fitted_tee_source.jpg',
    'slot', 'inner_top',
    'size_label', 'true_size',
    'tier', 2,
    'source', 'retail_listing_photo',
    'notes', 'charcoal ribbed henley worn fitted - baseline O1 garment'
  ),
  'queued'
),
(
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g2_too_tight_shirt',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g2_too_tight_shirt_source.jpg',
    'slot', 'inner_top',
    'size_label', 'undersized',
    'tier', 2,
    'source', 'retail_listing_photo',
    'notes', 'grey ribbed henley 1-2 sizes small - must flag Too Tight in fit engine (O5 stress)'
  ),
  'queued'
),
(
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g3_oversized_hoodie',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g3_oversized_hoodie_source.jpg',
    'slot', 'outerwear',
    'size_label', 'oversized',
    'tier', 2,
    'source', 'retail_listing_photo',
    'notes', 'mineral-wash grey hoodie, dropped shoulders - must flag Oversized + add bulk loft (O5/O6 stress)'
  ),
  'queued'
);

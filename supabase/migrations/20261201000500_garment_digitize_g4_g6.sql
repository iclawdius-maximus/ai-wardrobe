-- Digitize G4 (graphic tee) + G6 (open sherpa jacket) from retail shots.
insert into public.approach2_jobs (job_type, payload, stage)
values
(
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g4_graphic_tee',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g4_graphic_tee_source.jpg',
    'slot', 'inner_top',
    'size_label', 'unknown',
    'tier', 2,
    'source', 'retail_listing_photo',
    'notes', 'black tee, yellow distressed smiley print - logo legibility test garment'
  ),
  'queued'
),
(
  'garment_digitize',
  jsonb_build_object(
    'garment_id', 'g6_open_jacket',
    'image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g6_open_jacket_source.jpg',
    'slot', 'outerwear',
    'size_label', 'unknown',
    'tier', 2,
    'source', 'retail_listing_photo',
    'notes', 'tan canvas trucker, sherpa collar+lining, worn OPEN - split-lapel occlusion test garment'
  ),
  'queued'
);

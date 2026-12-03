-- Re-digitize all 6 garments through the NEW garment-class cutout code (v5 worker).
insert into public.approach2_jobs (job_type, payload, stage)
values
('garment_digitize', jsonb_build_object('garment_id','g1_fitted_tee','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g1_fitted_tee_source.jpg','slot','inner_top','tier',2,'redigitize','v5'), 'queued'),
('garment_digitize', jsonb_build_object('garment_id','g2_too_tight_shirt','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g2_too_tight_shirt_source.jpg','slot','inner_top','tier',2,'redigitize','v5'), 'queued'),
('garment_digitize', jsonb_build_object('garment_id','g3_oversized_hoodie','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g3_oversized_hoodie_source.jpg','slot','outerwear','tier',2,'redigitize','v5'), 'queued'),
('garment_digitize', jsonb_build_object('garment_id','g4_graphic_tee','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g4_graphic_tee_source.jpg','slot','inner_top','tier',2,'redigitize','v5'), 'queued'),
('garment_digitize', jsonb_build_object('garment_id','g5_jeans','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g5_jeans_source.jpg','slot','bottom','tier',2,'redigitize','v5'), 'queued'),
('garment_digitize', jsonb_build_object('garment_id','g6_open_jacket','image_url','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/garments/g6_open_jacket_source.jpg','slot','outerwear','tier',2,'redigitize','v5'), 'queued');

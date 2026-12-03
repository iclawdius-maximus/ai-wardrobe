-- Avatar Mode 3A job with the REAL uploaded front capture (public URL),
-- replacing the file:// placeholder twins.
insert into public.approach2_jobs (job_type, payload, stage)
values (
  'avatar',
  jsonb_build_object(
    'front_image_url', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/captures/Jim_02/1796097723687_front.jpg',
    'mode', 'mode3a',
    'avatar_id', 'av_Jim_02_v2'
  ),
  'queued'
);

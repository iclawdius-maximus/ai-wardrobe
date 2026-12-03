-- Staged first-run flow: enable anon (mobile app) writes.
-- App (anon key) must: (a) upload captures to bucket approach2-artifacts under captures/*,
-- (b) enqueue approach2_jobs (avatar/garment_digitize/outfit_render), (c) SELECT jobs to poll.
-- No UPDATE/DELETE granted. Fixes Stage-2 403/401 hang reported 2026-12-02 23:31.

-- 1) Storage: anon INSERT under captures/* (Supabase storage RLS on storage.objects)
create policy "staged_anon_insert_captures"
on storage.objects for insert to anon
with check (bucket_id = 'approach2-artifacts' and (name like 'captures/%'));

-- 2) approach2_jobs: anon INSERT (enqueue)
create policy "staged_anon_insert_jobs"
on public.approach2_jobs for insert to anon with check (true);

-- 3) approach2_jobs: anon SELECT (poll own jobs)
create policy "staged_anon_select_jobs"
on public.approach2_jobs for select to anon using (true);

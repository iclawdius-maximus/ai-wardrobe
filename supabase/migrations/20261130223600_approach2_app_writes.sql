-- App-side write access for Approach 2 Lab (authenticated users):
-- insert & update on jobs (enqueue + poll), subjects (persist captures),
-- and storage write into approach2-artifacts bucket.

drop policy if exists "Authenticated insert approach2_jobs" on public.approach2_jobs;
create policy "Authenticated insert approach2_jobs"
  on public.approach2_jobs for insert
  to authenticated with check (true);

drop policy if exists "Authenticated update approach2_jobs" on public.approach2_jobs;
create policy "Authenticated update approach2_jobs"
  on public.approach2_jobs for update
  to authenticated using (true) with check (true);

drop policy if exists "Authenticated insert approach2_subjects" on public.approach2_subjects;
create policy "Authenticated insert approach2_subjects"
  on public.approach2_subjects for insert
  to authenticated with check (true);

drop policy if exists "Authenticated read approach2_subjects" on public.approach2_subjects;
create policy "Authenticated read approach2_subjects"
  on public.approach2_subjects for select
  to authenticated using (true);

drop policy if exists "Authenticated write approach2-artifacts" on storage.objects;
create policy "Authenticated write approach2-artifacts"
  on storage.objects for insert
  to authenticated
  with check (bucket_id = 'approach2-artifacts');

drop policy if exists "Authenticated update approach2-artifacts" on storage.objects;
create policy "Authenticated update approach2-artifacts"
  on storage.objects for update
  to authenticated
  using (bucket_id = 'approach2-artifacts') with check (bucket_id = 'approach2-artifacts');

drop policy if exists "Authenticated update approach2_subjects" on public.approach2_subjects;
create policy "Authenticated update approach2_subjects"
  on public.approach2_subjects for update
  to authenticated using (true) with check (true);

drop policy if exists "Public read approach2-artifacts update" on storage.objects;

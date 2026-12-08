-- Staged flow fresh-install fix (2026-12-08): uploadCaptureBundle upserts
-- approach2_subjects after storing captures. The 2026-12-02 anon hotfix
-- covered storage captures/* + approach2_jobs but missed subjects, so
-- logged-out installs (auth parked 2026-12-02) failed the body-capture
-- submit with RLS violation. Grant anon upsert+select on subjects only.
drop policy if exists "staged_anon_insert_subjects" on public.approach2_subjects;
create policy "staged_anon_insert_subjects"
on public.approach2_subjects for insert to anon with check (true);

drop policy if exists "staged_anon_update_subjects" on public.approach2_subjects;
create policy "staged_anon_update_subjects"
on public.approach2_subjects for update to anon using (true) with check (true);

drop policy if exists "staged_anon_select_subjects" on public.approach2_subjects;
create policy "staged_anon_select_subjects"
on public.approach2_subjects for select to anon using (true);

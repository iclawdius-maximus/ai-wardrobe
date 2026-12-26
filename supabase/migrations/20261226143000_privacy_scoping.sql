-- Privacy scoping (J directive 2026-12-26 14:30): everything scoped to the
-- account owner's authenticated Supabase user. This is PRIVATE data.
-- Account owner: vorousja@gmail.com → auth uid 6ee2c108-1d18-4b95-a1b5-89323407d1a4.

-- 2a. Re-key preference rows to the account owner's auth ref.
update user_hair_preferences
  set user_ref = 'auth_' || '6ee2c108-1d18-4b95-a1b5-89323407d1a4'
  where user_ref <> 'auth_6ee2c108-1d18-4b95-a1b5-89323407d1a4';

update user_style_preferences
  set user_ref = 'auth_' || '6ee2c108-1d18-4b95-a1b5-89323407d1a4'
  where user_ref <> 'auth_6ee2c108-1d18-4b95-a1b5-89323407d1a4';

-- 2b. approach2_subjects: account ownership column + backfill + insert default.
alter table public.approach2_subjects
  add column if not exists user_id uuid references auth.users(id);

update public.approach2_subjects
  set user_id = '6ee2c108-1d18-4b95-a1b5-89323407d1a4'
  where user_id is null;

-- Defaults new inserts to the signed-in user; service_role inserts may still
-- pass explicit null (allowed by design).
create or replace function public.a2_subjects_default_user_id()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  if new.user_id is null and auth.uid() is not null then
    new.user_id := auth.uid();
  end if;
  return new;
end;
$$;

drop trigger if exists a2_subjects_default_user_id_trg on public.approach2_subjects;
create trigger a2_subjects_default_user_id_trg
  before insert on public.approach2_subjects
  for each row execute function public.a2_subjects_default_user_id();

-- 3. storage RLS: cut the blanket public read on approach2-artifacts; hair
-- plates / avatar plates now REQUIRE an authenticated uid-path match.
-- captures/, jobs/, renders/, worker/, runpod-logs/ stay public-read:
-- pipeline machinery consumed via publicUrl (engine/worker use service_role
-- for writes; captures/<...>/headshot publicUrl is the pollable job input).
drop policy if exists "Public read approach2-artifacts" on storage.objects;

create policy "Authenticated read approach2 hair and avatar plates"
  on storage.objects for select to authenticated
  using (
    bucket_id = 'approach2-artifacts'
    and (
      (name like 'hair_plates/auth_6ee2c108-1d18-4b95-a1b5-89323407d1a4/%')
      or (name like 'plates/auth_6ee2c108-1d18-4b95-a1b5-89323407d1a4/%')
    )
  );

create policy "Public read approach2 pipeline paths"
  on storage.objects for select to public
  using (
    bucket_id = 'approach2-artifacts'
    and (
      name like 'captures/%'
      or name like 'jobs/%'
      or name like 'renders/%'
      or name like 'worker/%'
      or name like 'runpod-logs/%'
    )
  );

-- 3 (tables). Preference tables: reads require authentication + own row;
-- INSERT stays permissive (pre-login onboarding first-write); UPDATE/DELETE
-- authenticated-own-row only.
drop policy if exists hair_prefs_anon_select on user_hair_preferences;
drop policy if exists hair_prefs_anon_update on user_hair_preferences;
drop policy if exists hair_prefs_anon_delete on user_hair_preferences;
drop policy if exists hair_prefs_authenticated_select on user_hair_preferences;
drop policy if exists hair_prefs_authenticated_update on user_hair_preferences;
drop policy if exists hair_prefs_authenticated_delete on user_hair_preferences;

create policy hair_prefs_authenticated_select on user_hair_preferences
  for select to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);
create policy hair_prefs_authenticated_update on user_hair_preferences
  for update to authenticated
  using (user_ref = 'auth_' || auth.uid()::text)
  with check (user_ref = 'auth_' || auth.uid()::text);
create policy hair_prefs_authenticated_delete on user_hair_preferences
  for delete to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);
-- anon INSERT retained (matches existing hair_prefs_anon_insert).

drop policy if exists style_onboarding_anon_select on user_style_preferences;
drop policy if exists style_onboarding_anon_update on user_style_preferences;
drop policy if exists style_onboarding_anon_delete on user_style_preferences;
drop policy if exists style_onboarding_authenticated_select on user_style_preferences;
drop policy if exists style_onboarding_authenticated_update on user_style_preferences;
drop policy if exists style_onboarding_authenticated_delete on user_style_preferences;

create policy style_prefs_authenticated_select on user_style_preferences
  for select to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);
create policy style_prefs_authenticated_update on user_style_preferences
  for update to authenticated
  using (user_ref = 'auth_' || auth.uid()::text)
  with check (user_ref = 'auth_' || auth.uid()::text);
create policy style_prefs_authenticated_delete on user_style_preferences
  for delete to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);
-- anon INSERT retained (matches existing style_onboarding_anon_insert).

-- approach2_subjects RLS intentionally left as-is (phase-2 residual);
-- only the additive user_id column + trigger above are applied.

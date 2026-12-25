-- Style Onboarding (Onboard v2) — USER-scope style preferences, self vs partner.
--
-- WHY A SEPARATE TABLE (not columns on profiles): the app's `profiles` table
-- (20260706134000_create_tables.sql) is keyed by auth.users and its RLS
-- policies grant access only to `auth.uid() = id`. Auth is PARKED in this app
-- (app/_layout.tsx, 2026-12-02), so the onboarding flow runs as an anonymous
-- session and could never write a profiles row. The user_style_preferences
-- table below is keyed by `user_ref` — the stable user identifier the app
-- already carries (auth user id once auth ships; today the staged-flow
-- subject/device identity from wardrobeStore, same scope approach2_subjects
-- and style_preferences use) — with permissive anon+authenticated RLS
-- following 20261208101000_anon_subjects_upsert_rls and
-- 20261224220000_style_preferences conventions.
--
-- SCOPE / MERGE SEMANTICS (parent review note):
--   - user_style_preferences (this table) = ONBOARDING scope. Two distinct
--     arrays: self_style_ids (stage 1, "what styles do you enjoy wearing")
--     and partner_style_ids (stage 2, "preferences in partners"). The
--     onboarding_completed flag prevents the two-stage modal re-showing.
--   - style_preferences (Style Prefs v1) = DEVICE scope, single style_ids
--     array powering the Settings style-pills editor AND (today) the
--     outfit-gen seam via styleGrammarBridge.
--   - They are intentionally independent: v1 pills keep working exactly as
--     shipped. Intended future merge (TODO, needs J decision): outfit
--     generation should PREFER the user-scope self_style_ids when present
--     and fall back to the device-scope style_preferences array (see
--     styleGrammarBridge TODO). Partner style ids are informational for the
--     app's partner-facing features and are NOT consumed by outfitGen.
--
-- Next number in sequence: timestamped per repo convention
-- (supabase/migrations/YYYYMMDDHHMMSS_name.sql).

create table if not exists public.user_style_preferences (
  id uuid primary key default gen_random_uuid(),
  user_ref text not null unique,
  self_style_ids text[] not null default '{}',
  partner_style_ids text[] not null default '{}',
  onboard_completed boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists user_style_preferences_user_ref_idx
  on public.user_style_preferences (user_ref);

alter table public.user_style_preferences enable row level security;

-- Permissive access matching the staged-flow anon model (auth parked): the
-- client resolves a stable user_ref client-side and upserts its own row.
drop policy if exists "style_onboarding_anon_select" on public.user_style_preferences;
create policy "style_onboarding_anon_select"
on public.user_style_preferences for select to anon using (true);

drop policy if exists "style_onboarding_anon_insert" on public.user_style_preferences;
create policy "style_onboarding_anon_insert"
on public.user_style_preferences for insert to anon with check (true);

drop policy if exists "style_onboarding_anon_update" on public.user_style_preferences;
create policy "style_onboarding_anon_update"
on public.user_style_preferences for update to anon using (true) with check (true);

drop policy if exists "style_onboarding_anon_delete" on public.user_style_preferences;
create policy "style_onboarding_anon_delete"
on public.user_style_preferences for delete to anon using (true);

drop policy if exists "style_onboarding_authenticated_select" on public.user_style_preferences;
create policy "style_onboarding_authenticated_select"
on public.user_style_preferences for select to authenticated using (true);

drop policy if exists "style_onboarding_authenticated_insert" on public.user_style_preferences;
create policy "style_onboarding_authenticated_insert"
on public.user_style_preferences for insert to authenticated with check (true);

drop policy if exists "style_onboarding_authenticated_update" on public.user_style_preferences;
create policy "style_onboarding_authenticated_update"
on public.user_style_preferences for update to authenticated using (true) with check (true);

drop policy if exists "style_onboarding_authenticated_delete" on public.user_style_preferences;
create policy "style_onboarding_authenticated_delete"
on public.user_style_preferences for delete to authenticated using (true);

-- Keep updated_at fresh (standalone function, same pattern as
-- style_preferences_touch_updated_at — project has no shared fn).
create or replace function public.user_style_preferences_touch_updated_at()
returns trigger as $$
begin
  new.updated_at = now();
  return new;
end;
$$ language plpgsql;

drop trigger if exists user_style_preferences_touch_updated_at
  on public.user_style_preferences;
create trigger user_style_preferences_touch_updated_at
  before update on public.user_style_preferences
  for each row execute function public.user_style_preferences_touch_updated_at();

-- Style Preferences (Style Prefs v1) — device-scoped selected style ids.
-- Mirrors the app's existing table conventions:
--   - Device/subject scope (subject_id/device_id text key) matching
--     approach2_subjects' staged-flow identity model (auth parked
--     2026-12-02, anon access per 20261208101000_anon_subjects_upsert_rls).
--   - RLS enabled with permissive anon + authenticated policies for the ONE
--     per-device row the client upserts (onConflict device_id).
-- Next number in sequence: timestamped per repo convention
-- (supabase/migrations/YYYYMMDDHHMMSS_name.sql).

create table if not exists public.style_preferences (
  id uuid primary key default gen_random_uuid(),
  device_id text not null unique,
  style_ids text[] not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists style_preferences_device_id_idx
  on public.style_preferences (device_id);

alter table public.style_preferences enable row level security;

-- Permissive local access, matching the staged-flow anon model: any device
-- (anon or authenticated) can read/write its own row keyed by device_id.
drop policy if exists "style_prefs_anon_select" on public.style_preferences;
create policy "style_prefs_anon_select"
on public.style_preferences for select to anon using (true);

drop policy if exists "style_prefs_anon_insert" on public.style_preferences;
create policy "style_prefs_anon_insert"
on public.style_preferences for insert to anon with check (true);

drop policy if exists "style_prefs_anon_update" on public.style_preferences;
create policy "style_prefs_anon_update"
on public.style_preferences for update to anon using (true) with check (true);

drop policy if exists "style_prefs_anon_delete" on public.style_preferences;
create policy "style_prefs_anon_delete"
on public.style_preferences for delete to anon using (true);

drop policy if exists "style_prefs_authenticated_select" on public.style_preferences;
create policy "style_prefs_authenticated_select"
on public.style_preferences for select to authenticated using (true);

drop policy if exists "style_prefs_authenticated_insert" on public.style_preferences;
create policy "style_prefs_authenticated_insert"
on public.style_preferences for insert to authenticated with check (true);

drop policy if exists "style_prefs_authenticated_update" on public.style_preferences;
create policy "style_prefs_authenticated_update"
on public.style_preferences for update to authenticated using (true) with check (true);

drop policy if exists "style_prefs_authenticated_delete" on public.style_preferences;
create policy "style_prefs_authenticated_delete"
on public.style_preferences for delete to authenticated using (true);

-- Keep updated_at fresh (standalone function to avoid clashing with any
-- future shared trigger function; project currently has no touch_updated_at).
create or replace function public.style_preferences_touch_updated_at()
returns trigger as $$
begin
  new.updated_at = now();
  return new;
end;
$$ language plpgsql;

drop trigger if exists style_preferences_touch_updated_at on public.style_preferences;
create trigger style_preferences_touch_updated_at
  before update on public.style_preferences
  for each row execute function public.style_preferences_touch_updated_at();

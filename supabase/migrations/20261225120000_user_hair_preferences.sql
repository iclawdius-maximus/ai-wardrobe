-- user_hair_preferences (Hairstyles v1, Plan B — head/body composite).
--
-- Mirrors user_style_preferences (20261224230000): user_ref key, permissive
-- anon+authenticated RLS (auth parked per app/_layout.tsx), single-row
-- upsert on user_ref, standalone touch_updated_at trigger.
--
-- SCOPE: ONE row per user holding the ACTIVE look (hairstyle_id, hair_color
-- — empty strings until first Apply) + the favorites strip. Onboarding-
-- INDEPENDENT (never read/written by the onboarding flow) and NEVER
-- consumed by outfitGen/stagedPipeline: hair changes never touch outfit
-- renders (Plan B spec decision 2 — outfits render against the BODY PLATE
-- only; garment renders survive hair changes with zero invalidation).
-- Plate asset refs for the head/body split (head_plate_uri /
-- body_plate_uri, null until lazy segmentation) live on profiles via
-- 20261225120001_avatar_plate_columns.sql.
--
-- Next number in sequence: timestamped per repo convention
-- (supabase/migrations/YYYYMMDDHHMMSS_name.sql).

create table if not exists public.user_hair_preferences (
  id uuid primary key default gen_random_uuid(),
  user_ref text not null unique,
  hairstyle_id text not null default '',
  hair_color text not null default '',
  favorites text[] not null default '{}',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists user_hair_preferences_user_ref_idx
  on public.user_hair_preferences (user_ref);

alter table public.user_hair_preferences enable row level security;

-- Permissive access matching the staged-flow anon model: the client
-- resolves a stable user_ref client-side and upserts its own row
-- (resolveHairUserId in app/staged/services/hairPreferences.ts).
drop policy if exists "hair_prefs_anon_select" on public.user_hair_preferences;
create policy "hair_prefs_anon_select"
on public.user_hair_preferences for select to anon using (true);

drop policy if exists "hair_prefs_anon_insert" on public.user_hair_preferences;
create policy "hair_prefs_anon_insert"
on public.user_hair_preferences for insert to anon with check (true);

drop policy if exists "hair_prefs_anon_update" on public.user_hair_preferences;
create policy "hair_prefs_anon_update"
on public.user_hair_preferences for update to anon using (true) with check (true);

drop policy if exists "hair_prefs_anon_delete" on public.user_hair_preferences;
create policy "hair_prefs_anon_delete"
on public.user_hair_preferences for delete to anon using (true);

drop policy if exists "hair_prefs_authenticated_select" on public.user_hair_preferences;
create policy "hair_prefs_authenticated_select"
on public.user_hair_preferences for select to authenticated using (true);

drop policy if exists "hair_prefs_authenticated_insert" on public.user_hair_preferences;
create policy "hair_prefs_authenticated_insert"
on public.user_hair_preferences for insert to authenticated with check (true);

drop policy if exists "hair_prefs_authenticated_update" on public.user_hair_preferences;
create policy "hair_prefs_authenticated_update"
on public.user_hair_preferences for update to authenticated using (true) with check (true);

drop policy if exists "hair_prefs_authenticated_delete" on public.user_hair_preferences;
create policy "hair_prefs_authenticated_delete"
on public.user_hair_preferences for delete to authenticated using (true);

-- Keep updated_at fresh (standalone function, same pattern as
-- user_style_preferences_touch_updated_at — project has no shared fn).
create or replace function public.user_hair_preferences_touch_updated_at()
returns trigger as $$
begin
  new.updated_at = now();
  return new;
end;
$$ language plpgsql;

drop trigger if exists user_hair_preferences_touch_updated_at
  on public.user_hair_preferences;
create trigger user_hair_preferences_touch_updated_at
  before update on public.user_hair_preferences
  for each row execute function public.user_hair_preferences_touch_updated_at();

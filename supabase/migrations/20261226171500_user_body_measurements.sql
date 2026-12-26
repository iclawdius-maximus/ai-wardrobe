-- user_body_measurements (Body Measurements v1).
--
-- Mirrors user_hair_preferences post-privacy-lockdown (20261226143000):
--   - Keyed by user_ref TEXT PRIMARY KEY (auth_<uid> when signed in; device
--     subjectId / anon ref fallback pre-login).
--   - Stores the six measurement/profile fields in US imperial units
--     (shoulders, hips, waist, height in inches; weight in pounds) plus
--     gender ('female' | 'male').
--   - RLS: NO public/anon SELECT, UPDATE, or DELETE. Authenticated users may
--     SELECT/INSERT/UPDATE/DELETE only their own row
--     (user_ref = 'auth_' || auth.uid()::text). Anon INSERT remains permissive
--     for pre-login first-write, matching user_hair_preferences post-lockdown.

create table if not exists public.user_body_measurements (
  user_ref text primary key,
  shoulders numeric check (shoulders is null or shoulders > 0),
  hips numeric check (hips is null or hips > 0),
  waist numeric check (waist is null or waist > 0),
  height numeric check (height is null or height > 0),
  weight numeric check (weight is null or weight > 0),
  gender text check (gender is null or gender in ('female', 'male')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

alter table public.user_body_measurements enable row level security;

-- Privacy lockdown: authenticated users read/write/delete ONLY their own row.
-- No anon SELECT/UPDATE/DELETE policies exist (private user body data).
drop policy if exists "body_meas_authenticated_select" on public.user_body_measurements;
create policy "body_meas_authenticated_select"
  on public.user_body_measurements
  for select to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);

drop policy if exists "body_meas_authenticated_insert" on public.user_body_measurements;
create policy "body_meas_authenticated_insert"
  on public.user_body_measurements
  for insert to authenticated
  with check (user_ref = 'auth_' || auth.uid()::text);

drop policy if exists "body_meas_authenticated_update" on public.user_body_measurements;
create policy "body_meas_authenticated_update"
  on public.user_body_measurements
  for update to authenticated
  using (user_ref = 'auth_' || auth.uid()::text)
  with check (user_ref = 'auth_' || auth.uid()::text);

drop policy if exists "body_meas_authenticated_delete" on public.user_body_measurements;
create policy "body_meas_authenticated_delete"
  on public.user_body_measurements
  for delete to authenticated
  using (user_ref = 'auth_' || auth.uid()::text);

-- Pre-login first-write INSERT policy (matches user_hair_preferences post-lockdown).
drop policy if exists "body_meas_anon_insert" on public.user_body_measurements;
create policy "body_meas_anon_insert"
  on public.user_body_measurements
  for insert to anon
  with check (true);

create or replace function public.user_body_measurements_touch_updated_at()
returns trigger as $$
begin
  new.updated_at = now();
  return new;
end;
$$ language plpgsql;

drop trigger if exists user_body_measurements_touch_updated_at
  on public.user_body_measurements;
create trigger user_body_measurements_touch_updated_at
  before update on public.user_body_measurements
  for each row execute function public.user_body_measurements_touch_updated_at();

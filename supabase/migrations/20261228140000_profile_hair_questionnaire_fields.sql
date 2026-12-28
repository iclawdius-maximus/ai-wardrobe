-- Hairstyle intro questionnaire profile fields (Q1 hair_color, Q2 hair_texture, Q3 face_shape).
--
-- Adds questionnaire columns to public.profiles and ensures strict own-row RLS
-- (auth.uid() = id) for select, insert, and update so authenticated users can
-- persist and read only their own hair questionnaire answers.
--
-- Migration file only — do NOT apply automatically to production.

alter table public.profiles
  add column if not exists hair_color text;

alter table public.profiles
  add column if not exists hair_texture text
  check (hair_texture is null or hair_texture in ('straight', 'wavy', 'curly'));

alter table public.profiles
  add column if not exists face_shape text
  check (
    face_shape is null
    or face_shape in ('oval', 'square', 'oblong', 'triangular', 'round', 'diamond', 'heart')
  );

alter table public.profiles enable row level security;

drop policy if exists "Users can view own profile" on public.profiles;
create policy "Users can view own profile"
  on public.profiles for select
  to authenticated
  using (auth.uid() = id);

drop policy if exists "Users can insert own profile" on public.profiles;
create policy "Users can insert own profile"
  on public.profiles for insert
  to authenticated
  with check (auth.uid() = id);

drop policy if exists "Users can update own profile" on public.profiles;
create policy "Users can update own profile"
  on public.profiles for update
  to authenticated
  using (auth.uid() = id)
  with check (auth.uid() = id);

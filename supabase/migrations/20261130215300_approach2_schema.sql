-- Approach 2 (V2 Outfit-First) Supabase Schema Migration
-- Standalone tables — does NOT modify production tables or frozen spike_jobs/spike_gates.
-- Apply via Supabase SQL Editor or `supabase db push`.

-- 1. Subjects (body measurement profiles & canonical photo twins)
create table if not exists public.approach2_subjects (
  subject_id text primary key,
  mode text not null default 'M-Blind' check (mode in ('M-Blind', 'M-Calibrated')),
  measurements_cm jsonb not null default '{}'::jsonb,
  measurements_in jsonb not null default '{}'::jsonb,
  px_per_cm double precision,
  qa_flags jsonb not null default '[]'::jsonb,
  avatar_id text,
  avatar_preview_uri text,
  avatar_mode text default 'mode3a' check (avatar_mode in ('mode3a', 'mode3b')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- 2. Digitized Garments (Tier 1/2/3 specs + transparent cutouts)
create table if not exists public.approach2_garments (
  garment_id text primary key,
  name text not null,
  slot text not null check (slot in ('bottom', 'inner_top', 'mid_layer', 'outerwear', 'one_piece')),
  size_label text not null default 'M',
  category text not null default '',
  fabric_stretch text not null default 'medium' check (fabric_stretch in ('rigid', 'low', 'medium', 'high')),
  cutout_uri text not null,
  specs_cm jsonb not null default '{}'::jsonb,
  spec_tier integer not null default 3 check (spec_tier in (1, 2, 3)),
  confidence double precision not null default 0.6,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- 3. Persisted Outfit Specs (first-class multi-garment entity)
create table if not exists public.approach2_outfits (
  outfit_id text primary key,
  avatar_id text not null,
  cache_key text not null,
  styling jsonb not null default '{}'::jsonb,
  layers jsonb not null default '[]'::jsonb,
  compiled_plan jsonb not null default '{}'::jsonb,
  fit_report jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_approach2_outfits_cache_key
  on public.approach2_outfits (cache_key);

-- 4. Deterministic Render Cache (instant <400ms hits per cache_key + engine)
create table if not exists public.approach2_render_cache (
  cache_key text not null,
  engine text not null,
  outfit_id text not null,
  render_uri text not null,
  inter_pass_qa jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (cache_key, engine)
);

create index if not exists idx_approach2_render_cache_outfit
  on public.approach2_render_cache (outfit_id);

-- 5. Headless Colab L4 GPU Job Queue (`approach2_jobs`)
create table if not exists public.approach2_jobs (
  id uuid primary key default gen_random_uuid(),
  job_type text not null check (
    job_type in ('measure', 'avatar', 'garment_digitize', 'outfit_render', 'vlm_audit')
  ),
  status text not null default 'pending' check (
    status in ('pending', 'running', 'complete', 'failed')
  ),
  stage text not null default 'queued',
  engine text,
  outfit_id text,
  payload jsonb not null default '{}'::jsonb,
  render_uri text,
  inter_pass_qa jsonb not null default '{}'::jsonb,
  result jsonb not null default '{}'::jsonb,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_approach2_jobs_status_created
  on public.approach2_jobs (status, created_at asc);

create index if not exists idx_approach2_jobs_outfit
  on public.approach2_jobs (outfit_id, created_at desc);

-- 6. Automatic updated_at trigger
create or replace function public.set_approach2_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists trg_approach2_subjects_updated_at on public.approach2_subjects;
create trigger trg_approach2_subjects_updated_at
  before update on public.approach2_subjects
  for each row execute function public.set_approach2_updated_at();

drop trigger if exists trg_approach2_garments_updated_at on public.approach2_garments;
create trigger trg_approach2_garments_updated_at
  before update on public.approach2_garments
  for each row execute function public.set_approach2_updated_at();

drop trigger if exists trg_approach2_outfits_updated_at on public.approach2_outfits;
create trigger trg_approach2_outfits_updated_at
  before update on public.approach2_outfits
  for each row execute function public.set_approach2_updated_at();

drop trigger if exists trg_approach2_render_cache_updated_at on public.approach2_render_cache;
create trigger trg_approach2_render_cache_updated_at
  before update on public.approach2_render_cache
  for each row execute function public.set_approach2_updated_at();

drop trigger if exists trg_approach2_jobs_updated_at on public.approach2_jobs;
create trigger trg_approach2_jobs_updated_at
  before update on public.approach2_jobs
  for each row execute function public.set_approach2_updated_at();

-- 7. Row Level Security (Engine Server & Colab Worker use service_role key which bypasses RLS)
alter table public.approach2_subjects enable row level security;
alter table public.approach2_garments enable row level security;
alter table public.approach2_outfits enable row level security;
alter table public.approach2_render_cache enable row level security;
alter table public.approach2_jobs enable row level security;

drop policy if exists "Authenticated read approach2_jobs" on public.approach2_jobs;
create policy "Authenticated read approach2_jobs"
  on public.approach2_jobs for select to authenticated using (true);

drop policy if exists "Authenticated read approach2_outfits" on public.approach2_outfits;
create policy "Authenticated read approach2_outfits"
  on public.approach2_outfits for select to authenticated using (true);

drop policy if exists "Authenticated read approach2_render_cache" on public.approach2_render_cache;
create policy "Authenticated read approach2_render_cache"
  on public.approach2_render_cache for select to authenticated using (true);

-- 8. Storage bucket 'approach2-artifacts' for photo twins, garment cutouts & cached outfit renders
insert into storage.buckets (id, name, public)
values ('approach2-artifacts', 'approach2-artifacts', true)
on conflict (id) do update set public = true;

drop policy if exists "Public read approach2-artifacts" on storage.objects;
create policy "Public read approach2-artifacts"
  on storage.objects for select
  to public
  using (bucket_id = 'approach2-artifacts');

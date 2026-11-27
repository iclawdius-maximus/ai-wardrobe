-- AI Wardrobe Feasibility Spike: Headless Colab GPU Job Queue & In-App Gate Confirmation
-- Standalone dev/spike migration — does NOT modify production tables (profiles, garments, outfits, render_cache).
--
-- Apply via Supabase SQL Editor or `supabase db push` / `psql`.

-- 1. Job queue table polled by spike/worker.py in Google Colab
create table if not exists public.spike_jobs (
  id uuid primary key default gen_random_uuid(),
  subject_id text not null,
  gate text not null check (
    gate in (
      'M0a', 'M0b', 'M0c',
      'M1a', 'M1b',
      'M2a', 'M2b',
      'M3a', 'M3b',
      'M4a', 'M4b',
      'M5'
    )
  ),
  status text not null default 'pending' check (
    status in ('pending', 'running', 'complete', 'failed')
  ),
  photo_url text,
  measurements jsonb not null default '{}'::jsonb,
  artifact_urls jsonb not null default '{}'::jsonb,
  progress_message text,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists idx_spike_jobs_status_created
  on public.spike_jobs (status, created_at asc);

create index if not exists idx_spike_jobs_gate_created
  on public.spike_jobs (gate, created_at desc);

-- 2. Gate confirmation table backing the in-app GateDashboardScreen
create table if not exists public.spike_gates (
  gate text primary key check (
    gate in (
      'M0a', 'M0b', 'M0c',
      'M1a', 'M1b',
      'M2a', 'M2b',
      'M3a', 'M3b',
      'M4a', 'M4b',
      'M5'
    )
  ),
  status text not null default 'pending' check (
    status in ('pending', 'ready_for_review', 'confirmed', 'failed')
  ),
  latest_job_id uuid references public.spike_jobs(id) on delete set null,
  artifact_urls jsonb not null default '{}'::jsonb,
  metrics jsonb not null default '{}'::jsonb,
  summary text,
  confirmed_by uuid references auth.users(id) on delete set null,
  confirmed_at timestamptz,
  notes text,
  updated_at timestamptz not null default now()
);

-- Seed all MVP-PLAN.md sub-gates idempotently
insert into public.spike_gates (gate)
values
  ('M0a'), ('M0b'), ('M0c'),
  ('M1a'), ('M1b'),
  ('M2a'), ('M2b'),
  ('M3a'), ('M3b'),
  ('M4a'), ('M4b'),
  ('M5')
on conflict (gate) do nothing;

-- 3. Automatic updated_at trigger
create or replace function public.set_spike_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists trg_spike_jobs_updated_at on public.spike_jobs;
create trigger trg_spike_jobs_updated_at
  before update on public.spike_jobs
  for each row
  execute function public.set_spike_updated_at();

drop trigger if exists trg_spike_gates_updated_at on public.spike_gates;
create trigger trg_spike_gates_updated_at
  before update on public.spike_gates
  for each row
  execute function public.set_spike_updated_at();

-- 4. Row Level Security (dev spike: authenticated users can read all rows, insert jobs, confirm gates)
--    The Colab worker uses SUPABASE_SERVICE_ROLE_KEY which bypasses RLS.
alter table public.spike_jobs enable row level security;
alter table public.spike_gates enable row level security;

drop policy if exists "Authenticated users can read spike_jobs" on public.spike_jobs;
create policy "Authenticated users can read spike_jobs"
  on public.spike_jobs for select
  to authenticated
  using (true);

drop policy if exists "Authenticated users can insert spike_jobs" on public.spike_jobs;
create policy "Authenticated users can insert spike_jobs"
  on public.spike_jobs for insert
  to authenticated
  with check (true);

drop policy if exists "Authenticated users can update spike_jobs" on public.spike_jobs;
create policy "Authenticated users can update spike_jobs"
  on public.spike_jobs for update
  to authenticated
  using (true)
  with check (true);

drop policy if exists "Authenticated users can read spike_gates" on public.spike_gates;
create policy "Authenticated users can read spike_gates"
  on public.spike_gates for select
  to authenticated
  using (true);

drop policy if exists "Authenticated users can insert spike_gates" on public.spike_gates;
create policy "Authenticated users can insert spike_gates"
  on public.spike_gates for insert
  to authenticated
  with check (true);

drop policy if exists "Authenticated users can update spike_gates" on public.spike_gates;
create policy "Authenticated users can update spike_gates"
  on public.spike_gates for update
  to authenticated
  using (true)
  with check (true);

-- 5. Storage bucket 'spike-artifacts' for input photos, .glb meshes, overlay PNGs, and measurement JSON
insert into storage.buckets (id, name, public)
values ('spike-artifacts', 'spike-artifacts', true)
on conflict (id) do update set public = true;

drop policy if exists "Public read spike-artifacts" on storage.objects;
create policy "Public read spike-artifacts"
  on storage.objects for select
  to public
  using (bucket_id = 'spike-artifacts');

drop policy if exists "Authenticated upload spike-artifacts" on storage.objects;
create policy "Authenticated upload spike-artifacts"
  on storage.objects for insert
  to authenticated
  with check (bucket_id = 'spike-artifacts');

drop policy if exists "Authenticated update spike-artifacts" on storage.objects;
create policy "Authenticated update spike-artifacts"
  on storage.objects for update
  to authenticated
  using (bucket_id = 'spike-artifacts')
  with check (bucket_id = 'spike-artifacts');

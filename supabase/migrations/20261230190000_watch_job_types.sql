-- Watches v1 (2026-12-30): expand approach2_jobs job_type enum with the two
-- engine watch handlers:
--   watch_plate_segmentation — user watch photo -> clean transparent RGBA plate
--   watch_render             — plated watch onto posed avatar wrist (Track-1 edit)
-- Additive-only, exact pattern of 20261225151000_hair_job_types.sql.

alter table public.approach2_jobs
  drop constraint if exists approach2_jobs_job_type_check;

alter table public.approach2_jobs
  add constraint approach2_jobs_job_type_check
  check (
    job_type in (
      'measure',
      'avatar',
      'avatar_pose',
      'garment_digitize',
      'garment_pose_render',
      'outfit_render',
      'vlm_audit',
      'avatar_plate_segmentation',
      'head_render',
      'watch_plate_segmentation',
      'watch_render'
    )
  );

-- Fast idempotent admission lookup for active watch jobs (mirrors idx_approach2_jobs_pose_lookup)
create index if not exists idx_approach2_jobs_watch_lookup
  on public.approach2_jobs (
    job_type,
    status,
    (payload->>'user_ref'),
    (payload->>'watch_id'),
    (payload->>'pose_id'),
    (payload->>'wrist')
  )
  where job_type in ('watch_plate_segmentation', 'watch_render');

-- Additive cache/metadata table for plated watch assets and pose-scoped watch renders
create table if not exists public.user_watch_assets (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  user_ref text not null check (user_ref like 'auth_%'),
  watch_id text not null,
  avatar_id text,
  pose_id text not null default 'wrist_show',
  wrist text not null default 'left' check (wrist in ('left', 'right')),
  watch_style_id text not null default 'custom_upload',
  case_mm numeric(4,1) not null default 40.0,
  source_image_uri text,
  watch_plate_uri text,
  watch_render_uri text,
  watch_layer_uri text,
  cache_marker_key text unique,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create unique index if not exists idx_user_watch_assets_unique_render
  on public.user_watch_assets (user_ref, watch_id, pose_id, wrist);

alter table public.user_watch_assets enable row level security;

create policy "Users manage own watch assets"
  on public.user_watch_assets
  for all
  using (auth.uid() = user_id)
  with check (auth.uid() = user_id);

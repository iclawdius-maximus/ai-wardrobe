-- Addendum A: Proactive garment-pose fan-out + Garment Queue
-- Additive-only migration (no new tables; expands approach2_jobs job_type enum).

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
      'vlm_audit'
    )
  );

create index if not exists idx_approach2_jobs_subject_updated
  on public.approach2_jobs ((payload->>'subject_id'), updated_at desc);

create index if not exists idx_approach2_jobs_pose_lookup
  on public.approach2_jobs (job_type, status, (payload->>'avatar_id'), (payload->>'pose_id'));

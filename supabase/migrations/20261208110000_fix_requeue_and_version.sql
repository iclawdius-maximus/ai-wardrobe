-- 2026-12-08: requeue ALL pose_requires_l40 failures (GPU supply outage) and
-- repair the supabase_migrations ledger for a colliding version row.
delete from supabase_migrations.schema_migrations where version = '20261208103000';

update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where job_type = 'avatar_pose'
  and status = 'failed'
  and error like '%pose_requires_l40%';

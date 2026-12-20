-- Requeue pose-twin jobs failed 2026-12-08 02:17Z with pose_requires_l40
-- (GPU supply constraint during the 4090-dry window + hard-fuse pod loss).
-- Not a user/capture error; reset to pending so the GPU ladder retries.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id in (
  'c9bce118-fee8-4d93-a23e-7ffc2115b8aa',
  '9bb07ca3-7dcf-4165-a9bd-2950b5b82b7a'
)
and status = 'failed';

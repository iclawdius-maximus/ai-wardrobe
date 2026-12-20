-- Auto-heal helper (2026-12-08): GPU supply outages mark pose jobs failed with
-- pose_requires_l40. SECURITY DEFINER fn requeues ONLY those failures —
-- idempotent, no other statuses touched. Exposed via RPC for the healing loop.
create or replace function public.requeue_l40_pose_jobs()
returns int
language plpgsql
security definer
set search_path = public
as $$
declare
  requeued int;
begin
  update public.approach2_jobs
  set status = 'pending', stage = 'queued', error = null, updated_at = now()
  where job_type = 'avatar_pose'
    and status = 'failed'
    and error like '%pose_requires_l40%';
  get diagnostics requeued = row_count;
  return requeued;
end; $$;

grant execute on function public.requeue_l40_pose_jobs() to anon, authenticated;

-- The v5 worker claimed the v3 bf16 job, then was interrupted mid-render,
-- leaving it stuck in 'running'. Requeue it for the v7 worker.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null
where job_type = 'outfit_render'
  and status = 'running'
  and outfit_id = 'out_o3_Jim_02_real_v3_bf16';

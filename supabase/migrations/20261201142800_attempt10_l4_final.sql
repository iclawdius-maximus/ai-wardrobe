-- deps installed (kornia + bitsandbytes) on restored L4; Cell 2 live.
-- Requeue attempt 10 (alpha-fix, seed 43) for the hot worker.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'f7a8b9c0-d1e2-4f3a-8b4c-5d6e7f8a9b0c';

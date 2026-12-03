-- Attempt 10 OOM'd twice because the CLAIMING worker was still v13 (Drive
-- cache clobbered the preflight install on every Cell-1 restart). The Drive
-- cache is now overwritten with v14d and version-bannered. Requeue.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'f7a8b9c0-d1e2-4f3a-8b4c-5d6e7f8a9b0c';

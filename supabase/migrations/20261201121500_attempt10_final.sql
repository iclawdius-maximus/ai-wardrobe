-- v13 zombie (old Cell 2 process alive during swap) claimed the 12:05
-- requeue and OOM'd at 768 res (9.51GiB signature = v13 code). v14d is now
-- the only live worker. Final requeue.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'f7a8b9c0-d1e2-4f3a-8b4c-5d6e7f8a9b0c';

-- Attempt 10 was claimed by the v13 worker (pre-v14 boot) and OOM'd at
-- 768x1024 as predicted. v14 worker (512x680 + fp16 + allocator fix) is now
-- confirmed up - requeue.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'f7a8b9c0-d1e2-4f3a-8b4c-5d6e7f8a9b0c';

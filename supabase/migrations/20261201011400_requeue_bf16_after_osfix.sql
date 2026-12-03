-- The v3 bf16 render failed on a worker-side NameError (missing 'os' import,
-- fixed in v8). Requeue it for the v8 worker.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null
where id = '0f977d7c-293b-45f9-a0bf-f618a2766c9a';

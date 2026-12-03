-- v7 worker re-claimed between OS-fix requeue and Cell-2 restart, NameError'd
-- again. v8 (with import os) is now running - requeue for final attempt.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = '0f977d7c-293b-45f9-a0bf-f618a2766c9a';

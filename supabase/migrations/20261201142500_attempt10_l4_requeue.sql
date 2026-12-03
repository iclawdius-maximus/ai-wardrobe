-- L4 runtime restored + v14d worker ready (per J 14:24). Old row is a stale
-- T4-era failure. Requeue for L4 claim.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'f7a8b9c0-d1e2-4f3a-8b4c-5d6e7f8a9b0c';

-- One-time synthetic smoke job to verify approach2 worker queue plumbing.
-- Safe to keep in history: worker marks it complete; row is inert afterwards.
insert into public.approach2_jobs (job_type, payload, stage)
values ('measure', '{"synthetic_smoke": true, "engine": "smoke"}'::jsonb, 'queued')
on conflict do nothing;

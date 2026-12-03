-- Attempt 7 failed on missing 'kornia' dep in fresh Colab runtime (J installed
-- v12 during the morning session; cell 2 now running again with pip deps done).
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'c1f2a3b4-d5e6-47f8-9a0b-1c2d3e4f5a6b';

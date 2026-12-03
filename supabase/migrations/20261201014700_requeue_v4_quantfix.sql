-- v4 attempt died on PipelineQuantizationConfig validation (empty quant_kwargs).
-- Fixed in v11 (load_in_8bit kwarg added). Requeue known-id job for v11 worker.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now()
where id = 'e4a2b6c1-7d8e-4f90-9a1b-2c3d4e5f6a7b';

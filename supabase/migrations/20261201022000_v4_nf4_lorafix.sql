-- int8 load OOMs on L4 (bnb on-the-fly quantize needs more headroom than
-- loading leaves). The LoRA diagnosis doesn't need int8: NF4 loads reliably.
-- v11 worker has the hardened LoRA logging. Switch job to nf4 and requeue.
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now(),
    payload = jsonb_set(payload, '{precision}', '"nf4"')
where id = 'd7ec5ec6-f579-4c10-a9ac-4ecef04bc7f3';

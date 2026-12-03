-- BF16 OOM'd on L4 (22GB peak during transformer forward). Switch job to
-- int8 8-bit quantization (middle rung: fits, better fidelity than NF4).
update public.approach2_jobs
set status = 'pending', stage = 'queued', error = null, updated_at = now(),
    payload = jsonb_set(payload, '{precision}', '"int8"')
where id = '0f977d7c-293b-45f9-a0bf-f618a2766c9a';

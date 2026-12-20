-- 2026-12-08: the prewarm endpoint spawns RTX-4090 pods; 4090 workers claim
-- pending pose jobs and fail fast with pose_requires_l40 (24GB < L50 int8 floor).
-- Mosaic-free set explicitly includes nf8 (track1_synth POSMosaicFreeQuantModes),
-- and the worker honors payload quant_mode override. Stamp his queued pose jobs
-- quant_mode=nf8 so ANY available GPU (4090 or L40) processes them mosaic-free.
update public.approach2_jobs
set payload = jsonb_set(coalesce(payload, '{}'::jsonb), '{quant_mode}', '"nf8"'),
    updated_at = now()
where job_type = 'avatar_pose'
  and status = 'pending'
  and stage = 'queued'
  and payload->>'subject_id' = 'subj_mxe1toc9_e2oa5jyd';

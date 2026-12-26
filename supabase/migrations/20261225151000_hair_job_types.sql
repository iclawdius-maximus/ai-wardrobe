-- Hair v1.2 (2026-12-25): expand approach2_jobs job_type enum with the two
-- engine hair handlers (workers shipped in a2_worker_bundle_v102):
--   avatar_plate_segmentation  — head/body plate split (birefnet+segformer)
--   head_render                — user headshot x hairstyle x colorway (Track-1 edit)
-- Additive-only, same pattern as 20261205140000_approach2_pose_fanout_job_types.sql.

alter table public.approach2_jobs
  drop constraint if exists approach2_jobs_job_type_check;

alter table public.approach2_jobs
  add constraint approach2_jobs_job_type_check
  check (
    job_type in (
      'measure',
      'avatar',
      'avatar_pose',
      'garment_digitize',
      'garment_pose_render',
      'outfit_render',
      'vlm_audit',
      'avatar_plate_segmentation',
      'head_render'
    )
  );

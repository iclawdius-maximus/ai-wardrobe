-- Avatar plate columns (Hairstyles v1, Plan B — head/body composite).
--
-- The avatar splits into a BODY PLATE (neck-down; ALL outfit vton renders
-- run against this — stagedPipeline track2_vton) and a HEAD PLATE
-- (neck-up, incl. hair). Garments never see hair, so outfit renders
-- survive hair changes forever with zero invalidation (spec decision 2).
--
-- Columns are NULL until the one-time lazy segmentation runs (first hair-
-- picker open queues an approach2_jobs entry `avatar_plate_segmentation`
-- via enqueueAvatarPlateSegmentationJob in hairSegmentation.ts). The
-- profile row is written by the same JS client that already updates
-- profiles (wardrobeStore graduated flows); no new worker write-path.
--
-- Going forward, avatar builds (S2) emit both plates at build time; these
-- columns are their home on the client-side profile record either way.
--
-- Next number in sequence: timestamped per repo convention.

alter table public.profiles
  add column if not exists head_plate_uri text;
alter table public.profiles
  add column if not exists body_plate_uri text;
alter table public.profiles
  add column if not exists plates_segmented boolean not null default false;
alter table public.profiles
  add column if not exists plates_segmented_at timestamptz;

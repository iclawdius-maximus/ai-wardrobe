-- 2026-12-07: approach2_outfits predates engine row shape — post_outfits 500s
-- with PGRST204 (no 'accessories' column). Engine also writes pose_id.
alter table public.approach2_outfits add column if not exists accessories jsonb not null default '[]'::jsonb;
alter table public.approach2_outfits add column if not exists pose_id text not null default 'neutral_standing';

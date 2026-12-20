-- 2026-12-07: slot check predates shoes/legwear/accessories support — every
-- digitize for those slots 500s on save_garment (J bug: shoes not visible,
-- mosaic renders). Align constraint with engine GarmentSlot literal.
alter table public.approach2_garments drop constraint if exists approach2_garments_slot_check;
alter table public.approach2_garments add constraint approach2_garments_slot_check
  check (slot in ('shoes', 'bottom', 'legwear', 'base_layer', 'inner_top', 'mid_layer', 'outerwear', 'one_piece', 'accessories'));

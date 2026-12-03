-- Attempt 34b Job B2 (nf8 INT8 on L40-48GB): 4090-24GB hit CUDA OOM during simultaneous transformer(19.62GiB)+text_encoder(5.29GiB) load before cpu_offload; L40-48GB ($0.82/hr) has 46GiB VRAM.
insert into public.approach2_jobs (id, job_type, engine, outfit_id, payload, stage, created_at)
values
(
  'd1ffe100-0000-4000-8000-0000000029b3',
  'outfit_render',
  'track1_qwen',
  'out_o3_Jim_02_real_v34b_jobB2_nf8_int8_l40',
  jsonb_build_object(
    'engine', 'track1_qwen',
    'quant_mode', 'nf8',
    'qwen_cfg', 1.0,
    'letterbox_refs', true,
    'ref_mode', 'indices',
    'ref_scale', 'calibrated',
    'fit_mode', 'keyed',
    'aspect_fix', true,
    'vertical_qa', true,
    'upload_debug_images', true,
    'avatar_uri', 'https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/aef8cc62-e42a-4614-a0c9-7f641f31493f/avatar_twin.png',
    'styling', jsonb_build_object('tuck_mode','untucked','outerwear_closure','open','sleeve_style','full'),
    'px_per_cm', 4.8,
    'seed', 43,
    'layers', jsonb_build_array(
      jsonb_build_object('garment_id','g5_jeans','slot','bottom','z_index',10,'size','32x30','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/30f1139b-3c39-45df-80d7-646a1b687755/garment_cutout.png'),
      jsonb_build_object('garment_id','g4_graphic_tee','slot','inner_top','z_index',20,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/ddfa7728-f7eb-452b-9eac-afe3e03ca4dd/garment_cutout.png'),
      jsonb_build_object('garment_id','g6_open_jacket','slot','outerwear','z_index',30,'size','M','image_uri','https://tmcfiscdluwwpkcaeyky.supabase.co/storage/v1/object/public/approach2-artifacts/jobs/a515eb15-a278-474e-9ab8-67f16da7d444/garment_cutout.png')
    )
  ),
  'queued',
  now()
) on conflict (id) do nothing;

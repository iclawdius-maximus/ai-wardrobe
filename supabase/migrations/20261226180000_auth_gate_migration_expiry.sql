-- Auth Gate v1: Account scoping for garments/outfits/subjects, anonymous-to-account
-- claim RPC, auth-scoped storage RLS, and 7-day anonymous data expiry via pg_cron.
--
-- Privacy lockdown preserved:
--   - Bucket `approach2-artifacts` stays non-public (public = false).
--   - Authenticated users may SELECT/INSERT/UPDATE/DELETE ONLY their own rows
--     (user_id = auth.uid()).
--   - Anon INSERT stays permissive (with check user_id is null) for pre-login
--     onboarding first-writes; NO anon SELECT/UPDATE/DELETE on user data.
--   - Pre-existing owner rows are backfilled to account owner UUID
--     6ee2c108-1d18-4b95-a1b5-89323407d1a4 (matching 20261226143000_privacy_scoping.sql)
--     so the 7-day anonymous expiry job never touches existing account data.

-- ============================================================================
-- 1. Account ownership columns + backfill + insert triggers
-- ============================================================================

create index if not exists idx_approach2_subjects_user_id
  on public.approach2_subjects (user_id);

create index if not exists idx_approach2_subjects_anon_created
  on public.approach2_subjects (created_at)
  where user_id is null;

alter table public.approach2_garments
  add column if not exists subject_id text,
  add column if not exists user_id uuid references auth.users(id);

create index if not exists idx_approach2_garments_user_id
  on public.approach2_garments (user_id);

create index if not exists idx_approach2_garments_subject_id
  on public.approach2_garments (subject_id);

create index if not exists idx_approach2_garments_anon_created
  on public.approach2_garments (created_at)
  where user_id is null;

update public.approach2_garments
  set user_id = '6ee2c108-1d18-4b95-a1b5-89323407d1a4'
  where user_id is null;

create or replace function public.a2_garments_default_user_id()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  if new.user_id is null and auth.uid() is not null then
    new.user_id := auth.uid();
  end if;
  return new;
end;
$$;

drop trigger if exists a2_garments_default_user_id_trg on public.approach2_garments;
create trigger a2_garments_default_user_id_trg
  before insert on public.approach2_garments
  for each row execute function public.a2_garments_default_user_id();

alter table public.approach2_outfits
  add column if not exists subject_id text,
  add column if not exists user_id uuid references auth.users(id);

create index if not exists idx_approach2_outfits_user_id
  on public.approach2_outfits (user_id);

create index if not exists idx_approach2_outfits_anon_created
  on public.approach2_outfits (created_at)
  where user_id is null;

update public.approach2_outfits
  set user_id = '6ee2c108-1d18-4b95-a1b5-89323407d1a4'
  where user_id is null;

create or replace function public.a2_outfits_default_user_id()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  if new.user_id is null and auth.uid() is not null then
    new.user_id := auth.uid();
  end if;
  return new;
end;
$$;

drop trigger if exists a2_outfits_default_user_id_trg on public.approach2_outfits;
create trigger a2_outfits_default_user_id_trg
  before insert on public.approach2_outfits
  for each row execute function public.a2_outfits_default_user_id();

-- ============================================================================
-- 2. Strict own-row RLS for subjects, garments, outfits, and storage objects
-- ============================================================================

-- 2a. approach2_subjects: close anon SELECT/UPDATE; own-row authenticated CRUD;
--     anon INSERT permissive (user_id must remain null).
drop policy if exists "staged_anon_select_subjects" on public.approach2_subjects;
drop policy if exists "staged_anon_update_subjects" on public.approach2_subjects;
drop policy if exists "staged_anon_insert_subjects" on public.approach2_subjects;
drop policy if exists "Authenticated read approach2_subjects" on public.approach2_subjects;
drop policy if exists "Authenticated insert approach2_subjects" on public.approach2_subjects;
drop policy if exists "a2_subjects_anon_insert" on public.approach2_subjects;
drop policy if exists "a2_subjects_authenticated_select" on public.approach2_subjects;
drop policy if exists "a2_subjects_authenticated_insert" on public.approach2_subjects;
drop policy if exists "a2_subjects_authenticated_update" on public.approach2_subjects;
drop policy if exists "a2_subjects_authenticated_delete" on public.approach2_subjects;

create policy "a2_subjects_anon_insert"
  on public.approach2_subjects
  for insert to anon
  with check (user_id is null);

create policy "a2_subjects_authenticated_select"
  on public.approach2_subjects
  for select to authenticated
  using (user_id = auth.uid());

create policy "a2_subjects_authenticated_insert"
  on public.approach2_subjects
  for insert to authenticated
  with check (user_id is null or user_id = auth.uid());

create policy "a2_subjects_authenticated_update"
  on public.approach2_subjects
  for update to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

create policy "a2_subjects_authenticated_delete"
  on public.approach2_subjects
  for delete to authenticated
  using (user_id = auth.uid());

-- 2b. approach2_garments: own-row authenticated CRUD; anon INSERT (user_id null).
drop policy if exists "a2_garments_anon_insert" on public.approach2_garments;
drop policy if exists "a2_garments_authenticated_select" on public.approach2_garments;
drop policy if exists "a2_garments_authenticated_insert" on public.approach2_garments;
drop policy if exists "a2_garments_authenticated_update" on public.approach2_garments;
drop policy if exists "a2_garments_authenticated_delete" on public.approach2_garments;

create policy "a2_garments_anon_insert"
  on public.approach2_garments
  for insert to anon
  with check (user_id is null);

create policy "a2_garments_authenticated_select"
  on public.approach2_garments
  for select to authenticated
  using (user_id = auth.uid());

create policy "a2_garments_authenticated_insert"
  on public.approach2_garments
  for insert to authenticated
  with check (user_id is null or user_id = auth.uid());

create policy "a2_garments_authenticated_update"
  on public.approach2_garments
  for update to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

create policy "a2_garments_authenticated_delete"
  on public.approach2_garments
  for delete to authenticated
  using (user_id = auth.uid());

-- 2c. approach2_outfits: own-row authenticated CRUD; anon INSERT (user_id null).
drop policy if exists "Authenticated read approach2_outfits" on public.approach2_outfits;
drop policy if exists "a2_outfits_anon_insert" on public.approach2_outfits;
drop policy if exists "a2_outfits_authenticated_select" on public.approach2_outfits;
drop policy if exists "a2_outfits_authenticated_insert" on public.approach2_outfits;
drop policy if exists "a2_outfits_authenticated_update" on public.approach2_outfits;
drop policy if exists "a2_outfits_authenticated_delete" on public.approach2_outfits;

create policy "a2_outfits_anon_insert"
  on public.approach2_outfits
  for insert to anon
  with check (user_id is null);

create policy "a2_outfits_authenticated_select"
  on public.approach2_outfits
  for select to authenticated
  using (user_id = auth.uid());

create policy "a2_outfits_authenticated_insert"
  on public.approach2_outfits
  for insert to authenticated
  with check (user_id is null or user_id = auth.uid());

create policy "a2_outfits_authenticated_update"
  on public.approach2_outfits
  for update to authenticated
  using (user_id = auth.uid())
  with check (user_id = auth.uid());

create policy "a2_outfits_authenticated_delete"
  on public.approach2_outfits
  for delete to authenticated
  using (user_id = auth.uid());

-- 2d. storage.objects: extend authenticated own-uid SELECT policy to include
--     migrated garments/auth_<uid>/%, outfits/auth_<uid>/%, captures/auth_<uid>/%
--     alongside hair_plates/auth_<uid>/% and plates/auth_<uid>/%.
--     Bucket `approach2-artifacts` remains non-public (public = false).
drop policy if exists "Authenticated read approach2 hair and avatar plates" on storage.objects;

create policy "Authenticated read approach2 hair and avatar plates"
  on storage.objects for select to authenticated
  using (
    bucket_id = 'approach2-artifacts'
    and (
      name like ('hair_plates/auth_' || auth.uid()::text || '/%')
      or name like ('plates/auth_' || auth.uid()::text || '/%')
      or name like ('garments/auth_' || auth.uid()::text || '/%')
      or name like ('outfits/auth_' || auth.uid()::text || '/%')
      or name like ('captures/auth_' || auth.uid()::text || '/%')
    )
  );

-- ============================================================================
-- 3. SECURITY DEFINER RPC: claim_anonymous_data(...)
--    Atomically re-keys anonymous rows (user_id IS NULL) into auth.uid().
--    Never touches rows already owned by a different user_id.
-- ============================================================================

create or replace function public.claim_anonymous_data(
  p_anon_subject_id text,
  p_garment_ids text[] default '{}'::text[],
  p_avatar jsonb default null,
  p_garments jsonb default null,
  p_rewritten_uris jsonb default '{}'::jsonb
)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  v_uid uuid := auth.uid();
  v_auth_ref text;
  v_anon_sid text := nullif(trim(coalesce(p_anon_subject_id, '')), '');
  v_subjects_claimed integer := 0;
  v_garments_claimed integer := 0;
  v_outfits_claimed integer := 0;
  v_prefs_migrated integer := 0;
  v_avatar_id text;
  v_avatar_uri text;
  v_rewritten_avatar_uri text;
  v_g jsonb;
  v_gid text;
  v_cutout text;
  v_slot text;
  v_row_count integer := 0;
begin
  if v_uid is null then
    raise exception 'Authentication required to claim anonymous data';
  end if;

  v_auth_ref := 'auth_' || v_uid::text;

  -- 3a. Claim existing anonymous subject row (only where user_id IS NULL)
  if v_anon_sid is not null then
    update public.approach2_subjects
       set user_id = v_uid,
           avatar_preview_uri = coalesce(
             nullif(p_rewritten_uris ->> avatar_preview_uri, ''),
             avatar_preview_uri
           ),
           updated_at = now()
     where subject_id = v_anon_sid
       and user_id is null;
    get diagnostics v_row_count = row_count;
    v_subjects_claimed := v_subjects_claimed + v_row_count;
  end if;

  -- Upsert client-provided avatar snapshot if no subject row existed yet
  if p_avatar is not null and jsonb_typeof(p_avatar) = 'object' then
    v_avatar_id := nullif(trim(coalesce(p_avatar ->> 'avatarId', '')), '');
    v_avatar_uri := nullif(trim(coalesce(p_avatar ->> 'avatarUri', p_avatar ->> 'frontImageUrl', '')), '');
    v_rewritten_avatar_uri := coalesce(
      nullif(p_rewritten_uris ->> v_avatar_uri, ''),
      v_avatar_uri
    );

    if v_anon_sid is not null then
      insert into public.approach2_subjects (
        subject_id,
        user_id,
        avatar_id,
        avatar_preview_uri,
        px_per_cm,
        measurements_cm,
        updated_at
      )
      values (
        v_anon_sid,
        v_uid,
        coalesce(v_avatar_id, 'av_' || v_anon_sid || '_mode3a'),
        v_rewritten_avatar_uri,
        nullif((p_avatar ->> 'pxPerCm')::double precision, 0),
        coalesce(p_avatar -> 'measurementsCm', '{}'::jsonb),
        now()
      )
      on conflict (subject_id) do update
        set user_id = v_uid,
            avatar_id = coalesce(excluded.avatar_id, public.approach2_subjects.avatar_id),
            avatar_preview_uri = coalesce(excluded.avatar_preview_uri, public.approach2_subjects.avatar_preview_uri),
            updated_at = now()
      where public.approach2_subjects.user_id is null
         or public.approach2_subjects.user_id = v_uid;
      get diagnostics v_row_count = row_count;
      if v_subjects_claimed = 0 and v_row_count > 0 then
        v_subjects_claimed := v_row_count;
      end if;
    end if;
  end if;

  -- 3b. Claim existing anonymous garment rows (user_id IS NULL)
  if v_anon_sid is not null or coalesce(array_length(p_garment_ids, 1), 0) > 0 then
    update public.approach2_garments
       set user_id = v_uid,
           subject_id = coalesce(subject_id, v_anon_sid),
           cutout_uri = coalesce(
             nullif(p_rewritten_uris ->> cutout_uri, ''),
             cutout_uri
           ),
           updated_at = now()
     where user_id is null
       and (
         (v_anon_sid is not null and subject_id = v_anon_sid)
         or (coalesce(array_length(p_garment_ids, 1), 0) > 0 and garment_id = any(p_garment_ids))
       );
    get diagnostics v_row_count = row_count;
    v_garments_claimed := v_garments_claimed + v_row_count;
  end if;

  -- Upsert client-provided garments that were only stored locally / pending sync
  if p_garments is not null and jsonb_typeof(p_garments) = 'array' then
    for v_g in select * from jsonb_array_elements(p_garments)
    loop
      v_gid := nullif(trim(coalesce(v_g ->> 'garmentId', '')), '');
      v_cutout := nullif(trim(coalesce(v_g ->> 'cutoutUri', v_g ->> 'originalImageUri', '')), '');
      v_slot := nullif(trim(coalesce(v_g ->> 'slot', '')), '');
      if v_gid is null or v_cutout is null then
        continue;
      end if;
      if v_slot not in ('shoes', 'bottom', 'legwear', 'base_layer', 'inner_top', 'mid_layer', 'outerwear', 'one_piece', 'accessories') then
        v_slot := 'inner_top';
      end if;
      v_cutout := coalesce(nullif(p_rewritten_uris ->> v_cutout, ''), v_cutout);

      insert into public.approach2_garments (
        garment_id,
        subject_id,
        user_id,
        name,
        slot,
        size_label,
        category,
        cutout_uri,
        specs_cm,
        updated_at
      )
      values (
        v_gid,
        v_anon_sid,
        v_uid,
        coalesce(nullif(trim(v_g ->> 'name'), ''), v_slot),
        v_slot,
        coalesce(nullif(trim(v_g ->> 'size'), ''), 'M'),
        coalesce(trim(v_g ->> 'category'), ''),
        v_cutout,
        coalesce(v_g -> 'specsCm', '{}'::jsonb),
        now()
      )
      on conflict (garment_id) do update
        set user_id = v_uid,
            subject_id = coalesce(excluded.subject_id, public.approach2_garments.subject_id),
            cutout_uri = coalesce(excluded.cutout_uri, public.approach2_garments.cutout_uri),
            updated_at = now()
      where public.approach2_garments.user_id is null
         or public.approach2_garments.user_id = v_uid;
      get diagnostics v_row_count = row_count;
      if v_row_count > 0 then
        v_garments_claimed := v_garments_claimed + 1;
      end if;
    end loop;
  end if;

  -- 3c. Claim anonymous outfits tied to the anon subject / avatar
  if v_anon_sid is not null then
    update public.approach2_outfits
       set user_id = v_uid,
           subject_id = coalesce(subject_id, v_anon_sid),
           updated_at = now()
     where user_id is null
       and (
         subject_id = v_anon_sid
         or avatar_id = coalesce(v_avatar_id, 'av_' || v_anon_sid || '_mode3a')
       );
    get diagnostics v_row_count = row_count;
    v_outfits_claimed := v_outfits_claimed + v_row_count;
  end if;

  -- 3d. Re-key anonymous preference rows to auth_<uid> (without clobbering existing auth rows)
  if v_anon_sid is not null and v_anon_sid <> v_auth_ref then
    if exists (select 1 from public.user_hair_preferences where user_ref = v_anon_sid) then
      if not exists (select 1 from public.user_hair_preferences where user_ref = v_auth_ref) then
        update public.user_hair_preferences
           set user_ref = v_auth_ref, updated_at = now()
         where user_ref = v_anon_sid;
        v_prefs_migrated := v_prefs_migrated + 1;
      else
        delete from public.user_hair_preferences where user_ref = v_anon_sid;
      end if;
    end if;

    if exists (select 1 from public.user_style_preferences where user_ref = v_anon_sid) then
      if not exists (select 1 from public.user_style_preferences where user_ref = v_auth_ref) then
        update public.user_style_preferences
           set user_ref = v_auth_ref, updated_at = now()
         where user_ref = v_anon_sid;
        v_prefs_migrated := v_prefs_migrated + 1;
      else
        delete from public.user_style_preferences where user_ref = v_anon_sid;
      end if;
    end if;

    if exists (select 1 from public.user_body_measurements where user_ref = v_anon_sid) then
      if not exists (select 1 from public.user_body_measurements where user_ref = v_auth_ref) then
        update public.user_body_measurements
           set user_ref = v_auth_ref, updated_at = now()
         where user_ref = v_anon_sid;
        v_prefs_migrated := v_prefs_migrated + 1;
      else
        delete from public.user_body_measurements where user_ref = v_anon_sid;
      end if;
    end if;
  end if;

  return jsonb_build_object(
    'user_id', v_uid,
    'auth_ref', v_auth_ref,
    'anon_subject_id', v_anon_sid,
    'subjects_claimed', v_subjects_claimed,
    'garments_claimed', v_garments_claimed,
    'outfits_claimed', v_outfits_claimed,
    'prefs_migrated', v_prefs_migrated
  );
end;
$$;

revoke all on function public.claim_anonymous_data(text, text[], jsonb, jsonb, jsonb) from public;
grant execute on function public.claim_anonymous_data(text, text[], jsonb, jsonb, jsonb) to authenticated;

-- ============================================================================
-- 4. 7-day Anonymous Data Expiry via pg_cron + storage purge queue
--    Supabase Storage blocks direct SQL DELETE on storage.objects via
--    storage.protect_delete(), so pg_cron deletes expired anonymous DB rows
--    AND records their storage prefixes in public.anon_storage_purge_queue
--    for the engine StorageGC sweep (Storage API DELETE).
-- ============================================================================

create table if not exists public.anon_storage_purge_queue (
  id bigserial primary key,
  bucket_id text not null default 'approach2-artifacts',
  object_prefix text not null,
  subject_id text,
  queued_at timestamptz not null default now(),
  purged_at timestamptz
);

create index if not exists idx_anon_storage_purge_queue_pending
  on public.anon_storage_purge_queue (queued_at)
  where purged_at is null;

alter table public.anon_storage_purge_queue enable row level security;
-- No anon/authenticated policies: service_role / postgres only.

create or replace function public.purge_expired_anonymous_data(
  p_retention interval default interval '7 days'
)
returns jsonb
language plpgsql
security definer
set search_path = public
as $$
declare
  v_cutoff timestamptz := now() - p_retention;
  v_expired_subjects text[];
  v_expired_avatars text[];
  v_subjects_deleted integer := 0;
  v_garments_deleted integer := 0;
  v_outfits_deleted integer := 0;
  v_prefs_deleted integer := 0;
  v_prefixes_queued integer := 0;
  v_cnt integer := 0;
  v_sid text;
begin
  -- Identify anonymous subjects (user_id IS NULL) older than retention window.
  -- Claimed/registered accounts have user_id IS NOT NULL and are NEVER touched.
  select
    coalesce(array_agg(subject_id), '{}'::text[]),
    coalesce(array_agg(avatar_id) filter (where avatar_id is not null), '{}'::text[])
  into v_expired_subjects, v_expired_avatars
  from public.approach2_subjects
  where user_id is null
    and created_at < v_cutoff;

  -- Queue orphaned anonymous storage prefixes for Storage API deletion.
  if coalesce(array_length(v_expired_subjects, 1), 0) > 0 then
    foreach v_sid in array v_expired_subjects
    loop
      insert into public.anon_storage_purge_queue (bucket_id, object_prefix, subject_id)
      values
        ('approach2-artifacts', 'captures/' || v_sid || '/', v_sid),
        ('approach2-artifacts', 'plates/' || v_sid || '/', v_sid),
        ('approach2-artifacts', 'hair_plates/' || v_sid || '/', v_sid),
        ('approach2-artifacts', 'garments/' || v_sid || '/', v_sid);
      v_prefixes_queued := v_prefixes_queued + 4;
    end loop;
  end if;

  -- Delete expired anonymous garments (user_id IS NULL)
  delete from public.approach2_garments
  where user_id is null
    and (
      created_at < v_cutoff
      or (coalesce(array_length(v_expired_subjects, 1), 0) > 0 and subject_id = any(v_expired_subjects))
    );
  get diagnostics v_garments_deleted = row_count;

  -- Delete expired anonymous outfits (user_id IS NULL)
  delete from public.approach2_outfits
  where user_id is null
    and (
      created_at < v_cutoff
      or (coalesce(array_length(v_expired_subjects, 1), 0) > 0 and subject_id = any(v_expired_subjects))
      or (coalesce(array_length(v_expired_avatars, 1), 0) > 0 and avatar_id = any(v_expired_avatars))
    );
  get diagnostics v_outfits_deleted = row_count;

  -- Delete expired anonymous subjects (user_id IS NULL)
  delete from public.approach2_subjects
  where user_id is null
    and created_at < v_cutoff;
  get diagnostics v_subjects_deleted = row_count;

  -- Delete expired anonymous preference rows (never touches auth_<uid> rows)
  delete from public.user_hair_preferences
  where user_ref not like 'auth_%'
    and (
      created_at < v_cutoff
      or (coalesce(array_length(v_expired_subjects, 1), 0) > 0 and user_ref = any(v_expired_subjects))
    );
  get diagnostics v_cnt = row_count;
  v_prefs_deleted := v_prefs_deleted + v_cnt;

  delete from public.user_style_preferences
  where user_ref not like 'auth_%'
    and (
      created_at < v_cutoff
      or (coalesce(array_length(v_expired_subjects, 1), 0) > 0 and user_ref = any(v_expired_subjects))
    );
  get diagnostics v_cnt = row_count;
  v_prefs_deleted := v_prefs_deleted + v_cnt;

  delete from public.user_body_measurements
  where user_ref not like 'auth_%'
    and (
      created_at < v_cutoff
      or (coalesce(array_length(v_expired_subjects, 1), 0) > 0 and user_ref = any(v_expired_subjects))
    );
  get diagnostics v_cnt = row_count;
  v_prefs_deleted := v_prefs_deleted + v_cnt;

  return jsonb_build_object(
    'retention', p_retention::text,
    'cutoff', v_cutoff,
    'expired_subjects', v_subjects_deleted,
    'expired_garments', v_garments_deleted,
    'expired_outfits', v_outfits_deleted,
    'expired_prefs', v_prefs_deleted,
    'queued_storage_prefixes', v_prefixes_queued,
    'ran_at', now()
  );
end;
$$;

revoke all on function public.purge_expired_anonymous_data(interval) from public;

-- Enable pg_cron and schedule daily 7-day anonymous data expiry sweep (03:15 UTC)
create extension if not exists pg_cron;

do $$
declare
  v_jobid bigint;
begin
  select jobid into v_jobid
  from cron.job
  where jobname = 'purge-expired-anon-data-daily'
  limit 1;

  if v_jobid is not null then
    perform cron.unschedule(v_jobid);
  end if;

  perform cron.schedule(
    'purge-expired-anon-data-daily',
    '15 3 * * *',
    $cron$select public.purge_expired_anonymous_data(interval '7 days');$cron$
  );
end;
$$;

-- Fix storage.objects SELECT RLS policy for hair_plates/ and plates/
-- (follow-up to 20261226143000_privacy_scoping.sql).
--
-- Previously the policy hardcoded the owner's UUID literal instead of
-- `auth.uid()`, which had two defects:
--   1. Privacy leak: any other authenticated user passed the predicate and
--      could sign/read the owner's private plates.
--   2. Multi-user failure: any other authenticated user (including test
--      accounts) was denied reading their own hair_plates/auth_<uid>/%.
--
-- Replacing the literal with `auth.uid()::text` scopes every authenticated
-- account strictly to its own hair_plates/auth_<uid>/% and plates/auth_<uid>/%
-- prefixes while keeping anon completely denied.

drop policy if exists "Authenticated read approach2 hair and avatar plates" on storage.objects;

create policy "Authenticated read approach2 hair and avatar plates"
  on storage.objects for select to authenticated
  using (
    bucket_id = 'approach2-artifacts'
    and (
      name like ('hair_plates/auth_' || auth.uid()::text || '/%')
      or name like ('plates/auth_' || auth.uid()::text || '/%')
    )
  );

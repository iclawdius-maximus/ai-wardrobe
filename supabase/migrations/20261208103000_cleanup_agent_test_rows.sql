-- Remove agent test pollution from prod (2026-12-08 ~02:03-02:06Z):
-- probe jobs/subjects created while verifying the anon-RLS fix. These
-- surfaced in the device-side queue/history and read as user failures.
delete from public.approach2_jobs
where id = 'b489bae4-f99e-4a38-baa9-eaf5d48cf9c0'
   or (payload::text like '%"probe":true%' and created_at > '2026-12-08T02:00:00Z');

delete from public.approach2_subjects
where subject_id like 'probe-%' or subject_id like 'chain-probe-%';

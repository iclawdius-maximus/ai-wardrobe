/**
 * Server-receivable client tracing for the body-upload flow (J directive 2026-12-23).
 *
 * Events are tiny JSON objects uploaded to `approach2-artifacts` under
 * `captures/<subjectId>/trace_*.json` — the anon RLS policy already permits
 * storage inserts under captures/%, so no migration is needed, and the weekly
 * GC orphan sweep (48h grace) retires them automatically.
 *
 * Fire-and-forget with a raw-REST fallback: if the primary supabase-js upload
 * fails, a direct fetch retry runs — tracing itself must never be blind, and
 * it must never break the flow it observes.
 */
import { supabase } from '../supabase';

export async function traceEvent(
  subjectId: string,
  event: string,
  data?: Record<string, unknown>,
): Promise<void> {
  // Trace-upload failures must never interrupt app code — no rethrows ever.
  try {
    const sid =
      String(subjectId || 'unknown')
        .replace(/[^A-Za-z0-9_-]/g, '')
        .slice(0, 64) || 'unknown';
    const safeEvent = event.replace(/[^a-z0-9_]/gi, '_').slice(0, 48);
    const path = `captures/${sid}/trace_${Date.now()}_${safeEvent}.json`;
    const body = JSON.stringify({
      event: safeEvent,
      data: data ?? {},
      at: new Date().toISOString(),
    });
    try {
      await supabase.storage
        .from('approach2-artifacts')
        .upload(path, body, { contentType: 'application/json', upsert: false });
    } catch {
      // Fallback: raw REST upload (same anon RLS path), bypassing supabase-js.
      const urlBase = process.env.EXPO_PUBLIC_SUPABASE_URL;
      const anon = process.env.EXPO_PUBLIC_SUPABASE_ANON_KEY;
      if (urlBase && anon) {
        await fetch(`${urlBase.replace(/\/+$/, '')}/storage/v1/object/approach2-artifacts/${path}`, {
          method: 'POST',
          headers: { apikey: anon, Authorization: `Bearer ${anon}`, 'Content-Type': 'application/json' },
          body,
        });
      }
    }
  } catch {
    // swallowed by contract
  }
}

/**
 * Server-receivable client tracing for the body-upload flow (J directive 2026-12-23).
 *
 * Events are tiny JSON objects uploaded to `approach2-artifacts` under
 * `captures/<subjectId>/trace_*.json` — the anon RLS policy already permits
 * storage inserts under captures/%, so no migration is needed, and the weekly
 * GC orphan sweep (48h grace) retires them automatically.
 *
 * Fire-and-forget: trace failures are ALWAYS swallowed — tracing must never
 * break the flow it is observing.
 */
import { supabase } from '../supabase';

export async function traceEvent(
  subjectId: string,
  event: string,
  data?: Record<string, unknown>,
): Promise<void> {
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
    await supabase.storage
      .from('approach2-artifacts')
      .upload(path, body, { contentType: 'application/json', upsert: false });
  } catch {
    // tracing must never break the flow — swallow everything
  }
}

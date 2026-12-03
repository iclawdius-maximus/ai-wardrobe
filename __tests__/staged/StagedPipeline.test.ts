import {
  ENGINE_BASE_URL,
  POLL_INTERVAL_MS,
  STAGE_JOB_TIMEOUT_MS,
} from '../../app/staged/services/stagedPipeline';
import { SLOT_DISPLAY_LABEL, SLOT_Z_INDEX } from '../../app/staged/types';
import { STUDIO } from '../../app/staged/theme';

describe('Staged First-Run UI contracts (plan v1)', () => {
  it('uses the verified Fly engine base URL and 10s polling interval', () => {
    expect(ENGINE_BASE_URL).toContain('ai-wardrobe-approach2-engine.fly.dev');
    expect(POLL_INTERVAL_MS).toBe(10_000);
    expect(STAGE_JOB_TIMEOUT_MS).toBe(300_000);
  });

  it('uses #EEF0F3 studio-grey backdrop continuity', () => {
    expect(STUDIO.bg).toBe('#EEF0F3');
  });

  it('maps garment slots and z-index layering order accurately', () => {
    expect(SLOT_DISPLAY_LABEL.inner_top).toBe('Top');
    expect(SLOT_DISPLAY_LABEL.bottom).toBe('Bottom');
    expect(SLOT_DISPLAY_LABEL.outerwear).toBe('Outerwear');
    expect(SLOT_Z_INDEX.bottom).toBeLessThan(SLOT_Z_INDEX.inner_top);
    expect(SLOT_Z_INDEX.inner_top).toBeLessThan(SLOT_Z_INDEX.outerwear);
  });
});

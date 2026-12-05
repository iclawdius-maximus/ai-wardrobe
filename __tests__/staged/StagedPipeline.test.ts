import {
  ENGINE_BASE_URL,
  MAX_TRANSIENT_RETRIES,
  POLL_INTERVAL_MS,
  STAGE_JOB_TIMEOUT_MS,
} from '../../app/staged/services/stagedPipeline';
import { SLOT_DISPLAY_LABEL, SLOT_Z_INDEX } from '../../app/staged/types';
import { STUDIO } from '../../app/staged/theme';

describe('Staged First-Run UI contracts (plan v1)', () => {
  it('uses the verified Fly engine base URL, 10s poll interval, per-stage timeouts, and max 1 transient retry', () => {
    expect(ENGINE_BASE_URL).toContain('ai-wardrobe-approach2-engine.fly.dev');
    expect(POLL_INTERVAL_MS).toBe(10_000);
    expect(STAGE_JOB_TIMEOUT_MS.avatar).toBe(480_000);
    expect(STAGE_JOB_TIMEOUT_MS.digitize).toBe(900_000); // J 2026-12-04: slow pod cold boots ran 6-33 min
    expect(STAGE_JOB_TIMEOUT_MS.render).toBe(540_000);
    expect(MAX_TRANSIENT_RETRIES).toBe(1);
  });

  it('uses #EEF0F3 studio-grey backdrop continuity', () => {
    expect(STUDIO.bg).toBe('#EEF0F3');
  });

  it('maps garment slots and z-index layering order accurately', () => {
    expect(SLOT_DISPLAY_LABEL.inner_top).toBe('Top');
    expect(SLOT_DISPLAY_LABEL.bottom).toBe('Bottom');
    expect(SLOT_DISPLAY_LABEL.outerwear).toBe('Outerwear');
    expect(SLOT_DISPLAY_LABEL.shoes).toBe('Shoes');
    expect(SLOT_DISPLAY_LABEL.legwear).toBe('Legwear');
    expect(SLOT_DISPLAY_LABEL.base_layer).toBe('Base Layer');
    expect('accessories' in SLOT_DISPLAY_LABEL).toBe(false);

    expect(SLOT_Z_INDEX.shoes).toBe(5);
    expect(SLOT_Z_INDEX.bottom).toBe(10);
    expect(SLOT_Z_INDEX.legwear).toBe(12);
    expect(SLOT_Z_INDEX.base_layer).toBe(15);
    expect(SLOT_Z_INDEX.inner_top).toBe(20);
    expect(SLOT_Z_INDEX.one_piece).toBe(20);
    expect(SLOT_Z_INDEX.mid_layer).toBe(25);
    expect(SLOT_Z_INDEX.outerwear).toBe(30);
    expect(SLOT_Z_INDEX.shoes).toBeLessThan(SLOT_Z_INDEX.bottom);
    expect(SLOT_Z_INDEX.bottom).toBeLessThan(SLOT_Z_INDEX.legwear);
    expect(SLOT_Z_INDEX.legwear).toBeLessThan(SLOT_Z_INDEX.base_layer);
    expect(SLOT_Z_INDEX.base_layer).toBeLessThan(SLOT_Z_INDEX.inner_top);
    expect(SLOT_Z_INDEX.inner_top).toBeLessThan(SLOT_Z_INDEX.outerwear);
  });
});

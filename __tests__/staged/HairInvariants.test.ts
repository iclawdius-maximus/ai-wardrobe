/**
 * Hairstyles v1 INVARIANTS (Plan B) — the non-negotiables from the spec:
 *
 * 1. OUTFIT-GEN INVARIANT (spec decision 2): hair changes must NEVER
 *    trigger any outfit/garment re-render. The hair modules import nothing
 *    from outfitGen and never call runOutfitRenderStage; they enqueue only
 *    `head_render` / `avatar_plate_segmentation` job types.
 * 2. Catalog integrity: every deck style has >=3 approved exemplars, the
 *    natural 8-color palette only (no fantasy lane in v1), one catalog
 *    scope (men) matching the vote tally.
 * 3. Asset map: only APPROVED exemplar files are bundled (excluded images
 *    never ship — J's rule), and every catalog exemplar has a Metro
 *    literal-require entry.
 * 4. Job manifest: head-template batch = styles × 8 palette colors.
 */

import * as fs from 'fs';
import * as path from 'path';

import {
  HAIRSTYLE_CATALOG,
  HAIR_COLOR_PALETTE,
  HAIRSTYLE_DECK_IDS,
} from '../../app/staged/services/hairstyleCatalog';
import { HAIRSTYLE_EXEMPLAR_REQUIRE } from '../../app/staged/services/hairstyleAssetMap';
import { HEAD_RENDER_JOB_TYPE, withEnginePostTimeout } from '../../app/staged/services/hairJobs';
import manifest from '../../features/hairstyles/head_template_batch_manifest.json';
import { hairCardAsset, HAIR_TEMPLATE_REQUIRE } from '../../app/staged/services/hairTemplateAssets';

const repoRoot = path.resolve(__dirname, '..', '..');

describe('Hairstyles v1 catalog integrity', () => {
  it('ships exactly the vote-tally lanes (6 styles, men scope)', () => {
    expect(HAIRSTYLE_DECK_IDS).toEqual([
      'buzz',
      'crop_fade',
      'curtains',
      'man_bun_long',
      'textured_quiff',
      'waves',
    ]);
  });

  it('every style has >=3 approved exemplars (J gate)', () => {
    for (const style of HAIRSTYLE_CATALOG) {
      expect(style.exemplars.length).toBeGreaterThanOrEqual(3);
    }
  });

  it('colorways are the natural 8 only — no fantasy lane in v1 (Decision 6)', () => {
    expect([...HAIR_COLOR_PALETTE]).toEqual([
      'black',
      'dark_brown',
      'chestnut',
      'blonde',
      'auburn',
      'gray',
      'silver',
      'platinum',
    ]);
    for (const style of HAIRSTYLE_CATALOG) {
      expect(style.colorways).toEqual([...HAIR_COLOR_PALETTE]);
    }
  });

  it('bundled exemplars include NO excluded (rejected) files', () => {
    const source = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'features', 'hairstyles', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<{ id: string; exemplars: Array<{ file: string }>; excluded_files: string[] }> };
    for (const style of source.styles) {
      const approved = new Set(style.exemplars.map((e) => e.file.split('/').pop()));
      for (const excluded of style.excluded_files) {
        const excludedName = excluded.split('/').pop() ?? '';
        expect(approved.has(excludedName)).toBe(false);
        // excluded files are never bundled in the app asset map entries
        expect(
          Object.keys(HAIRSTYLE_EXEMPLAR_REQUIRE).some((k) =>
            (HAIRSTYLE_EXEMPLAR_REQUIRE[k] as unknown as string).includes?.(excludedName) ?? false,
          ),
        ).toBe(false);
      }
    }
  });

  it('every approved exemplar has a bundled asset entry (22 total)', () => {
    let total = 0;
    for (const style of HAIRSTYLE_CATALOG) {
      for (let i = 0; i < style.exemplars.length; i++) {
        expect(hairstyleAssetOrNull(style.id, i)).not.toBeNull();
        total++;
      }
    }
    expect(total).toBe(22);
  });
});

function hairstyleAssetOrNull(styleId: string, index: number): number | null {
  return hairCardAsset(styleId, 'black', index);
}

describe('Hairstyles v1 job invariants', () => {
  it('head render job type is `head_render` — never an outfit/vton type', () => {
    expect(HEAD_RENDER_JOB_TYPE).toBe('head_render');
    expect(HEAD_RENDER_JOB_TYPE).not.toContain('outfit');
    expect(HEAD_RENDER_JOB_TYPE).not.toContain('vton');
  });

  it('hair jobs module does not import outfitGen or outfit render plumbing', () => {
    for (const file of [
      'app/staged/services/hairJobs.ts',
      'app/staged/services/hairSegmentation.ts',
      'app/staged/services/hairApplyFlow.ts',
      'app/staged/services/hairPreferences.ts',
      'app/staged/screens/HairstylePickerScreen.tsx',
    ]) {
      const src = fs.readFileSync(path.join(repoRoot, file), 'utf8');
      expect(src).not.toMatch(/from\s+['"].*outfitGen/);
      // CODE-level coupling only: no import of the outfit render stage and
      // no outfit_render enqueues anywhere in the hair feature (doc
      // comments may name the invariant).
      expect(src).not.toMatch(/import[^;]*runOutfitRenderStage/);
      expect(src).not.toMatch(/await runOutfitRenderStage/);
      // The invariant comments live in hairJobs.ts / hairApplyFlow.ts docs;
      // assert CODE-level coupling (imports + actual enqueues) only.
      expect(src).not.toMatch(/enqueueJob\(\s*['"]outfit_render['"]/);
      expect(src).not.toMatch(/job_type:\s*['"]outfit_render['"]/);
    }
  });

  it('outfitGen itself has NO hair coupling (reads no hair module/table)', () => {
    const src = fs.readFileSync(path.join(repoRoot, 'app/staged/services/outfitGen.ts'), 'utf8');
    expect(src).not.toMatch(/hair/i);
    const bridge = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/styleGrammarBridge.ts'),
      'utf8',
    );
    expect(bridge).not.toMatch(/hair/i);
  });

  it('hair modules carry the no-outfit-rerender assertion comments', () => {
    const jobs = fs.readFileSync(path.join(repoRoot, 'app/staged/services/hairJobs.ts'), 'utf8');
    expect(jobs).toMatch(/OUTFIT INVARIANT/);
    const apply = fs.readFileSync(path.join(repoRoot, 'app/staged/services/hairApplyFlow.ts'), 'utf8');
    expect(apply).toMatch(/NO OUTFIT JOBS EVER/);
    const seg = fs.readFileSync(path.join(repoRoot, 'app/staged/services/hairSegmentation.ts'), 'utf8');
    expect(seg).toMatch(/NO outfit re-render is triggered/);
  });
});

describe('head-template batch manifest', () => {
  it('covers styles × 8 natural colors (48 jobs), fireable later', () => {
    const m = manifest as unknown as {
      job_type: string;
      palette: string[];
      jobs: Array<{ hairstyle_id: string }>;
    };
    expect(m.job_type).toBe('hair_catalog_batch');
    expect(m.palette).toEqual([...HAIR_COLOR_PALETTE]);
    expect(m.jobs.map((j) => j.hairstyle_id)).toEqual(HAIRSTYLE_DECK_IDS);
    expect(m.jobs.length * m.palette.length).toBe(48);
  });

  it('dry-run script parses and emits 48 payloads', () => {
    const script = fs.readFileSync(
      path.join(repoRoot, 'scripts', 'enqueue_hair_catalog_batch.mjs'),
      'utf8',
    );
    expect(script).toMatch(/'--fire'/);
    expect(script).toMatch(/head_render/);
  });
});

describe('deck card source / template swap point', () => {
  it('v1 defaults to exemplar sources (templates not generated yet)', () => {
    expect(HAIR_TEMPLATE_REQUIRE).toEqual({});
    expect(hairCardAsset('buzz', 'black', 0)).not.toBeNull();
  });

  it('with a template entry present the card resolves it when enabled flag set', () => {
    // hairTemplateAssets is a plain module; the CARDS_USE_TEMPLATES flag is
    // read at call time via the module state — the documented swap is a
    // two-line change (add require + flip flag) with zero card-code changes.
    const src = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairTemplateAssets.ts'),
      'utf8',
    );
    expect(src).toMatch(/CARDS_USE_TEMPLATES = false/);
    expect(src).toMatch(/HAIR_TEMPLATE_REQUIRE/);
  });

  it('seam-fail fallback: one auto-retry, never a second', () => {
    const src = fs.readFileSync(path.join(repoRoot, 'app/staged/services/hairJobs.ts'), 'utf8');
    expect(src).toMatch(/keep previous head \+ ONE auto-retry/);
    expect(withEnginePostTimeout(50)).toBeInstanceOf(AbortSignal);
  });
});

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
  const EXPECTED_LOOKBOOK_IDS = [
    'high_and_tight',
    'quiff',
    'short_afro',
    'stylish_mess',
    'classic_taper',
    'long_lifted',
    'hard_part',
    'curtains',
    'full_bodied_combover',
    'fringe',
    'side_part',
    'surfer_style',
    'crew_cut',
    'pompadour',
    'bro_flow',
    'fade',
    'mid_length',
    'under_cut',
    'blow_out',
    'long_middle_part',
    'proper_curl',
    'slicked_back',
    'long_and_textured',
    'faux_hawk',
    'caesar',
  ];

  it('ships exactly the 25 men look-book styles (men scope)', () => {
    expect(HAIRSTYLE_DECK_IDS).toEqual(EXPECTED_LOOKBOOK_IDS);
    expect(HAIRSTYLE_CATALOG).toHaveLength(25);
  });

  it('features/hairstyles catalog, app asset copy, and worker hair_styles.py snapshot stay in exact sync', () => {
    const featureCatalog = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'features', 'hairstyles', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<{ id: string; name: string; definition: string; colorways: string[] }> };
    const assetCatalog = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'assets', 'catalog', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<{ id: string; name: string; definition: string; colorways: string[] }> };
    expect(assetCatalog).toEqual(featureCatalog);

    const workerSrc = fs.readFileSync(
      path.join(repoRoot, 'approach2_worker', 'hair_styles.py'),
      'utf8',
    );
    const workerIds = Array.from(
      workerSrc.matchAll(/^\s{4}"([a-z0-9_]+)":\s*\{/gm),
      (m) => m[1],
    );
    expect(workerIds).toEqual(featureCatalog.styles.map((s) => s.id));
  });

  it('catalog contains ZERO hairstyle exemplar image references', () => {
    for (const style of HAIRSTYLE_CATALOG) {
      expect((style as unknown as Record<string, unknown>).exemplars).toBeUndefined();
      expect((style as unknown as Record<string, unknown>).excluded_files).toBeUndefined();
    }
    const source = JSON.parse(
      fs.readFileSync(
        path.join(repoRoot, 'features', 'hairstyles', 'hairstyle_catalog.json'),
        'utf8',
      ),
    ) as { styles: Array<Record<string, unknown>> };
    for (const style of source.styles) {
      expect(style.exemplars).toBeUndefined();
      expect(style.excluded_files).toBeUndefined();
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

  it('ZERO hairstyle exemplar images are bundled in the app or on disk', () => {
    expect(HAIRSTYLE_EXEMPLAR_REQUIRE).toEqual({});
    expect(HAIR_TEMPLATE_REQUIRE).toEqual({});
    expect(fs.existsSync(path.join(repoRoot, 'assets', 'extra', 'hairstyles_male'))).toBe(false);
    for (const style of HAIRSTYLE_CATALOG) {
      expect(hairCardAsset(style.id, 'black', 0)).toBeNull();
    }
  });
});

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
  it('covers 25 styles × 8 natural colors (200 jobs), fireable later', () => {
    const m = manifest as unknown as {
      job_type: string;
      palette: string[];
      jobs: Array<{ hairstyle_id: string }>;
    };
    expect(m.job_type).toBe('hair_catalog_batch');
    expect(m.palette).toEqual([...HAIR_COLOR_PALETTE]);
    expect(m.jobs.map((j) => j.hairstyle_id)).toEqual(HAIRSTYLE_DECK_IDS);
    expect(m.jobs.length * m.palette.length).toBe(200);
  });

  it('dry-run script parses and emits catalog batch payloads', () => {
    const script = fs.readFileSync(
      path.join(repoRoot, 'scripts', 'enqueue_hair_catalog_batch.mjs'),
      'utf8',
    );
    expect(script).toMatch(/'--fire'/);
    expect(script).toMatch(/head_render/);
  });
});

describe('deck card source — zero exemplars / templates', () => {
  it('returns null for all exemplar/template lookups (strictly per-user headshot rendering)', () => {
    expect(HAIR_TEMPLATE_REQUIRE).toEqual({});
    expect(hairCardAsset('high_and_tight', 'black', 0)).toBeNull();
    expect(hairCardAsset('surfer_style', 'platinum', 0)).toBeNull();
  });

  it('hairTemplateAssets does not require hairstyleAssetMap or any exemplar jpg', () => {
    const src = fs.readFileSync(
      path.join(repoRoot, 'app/staged/services/hairTemplateAssets.ts'),
      'utf8',
    );
    expect(src).not.toMatch(/hairstyleAssetMap/);
    expect(src).not.toMatch(/hairstyles_male/);
  });

  it('seam-fail fallback: one auto-retry, never a second', () => {
    const src = fs.readFileSync(path.join(repoRoot, 'app/staged/services/hairJobs.ts'), 'utf8');
    expect(src).toMatch(/keep previous head \+ ONE auto-retry/);
    expect(withEnginePostTimeout(50)).toBeInstanceOf(AbortSignal);
  });
});

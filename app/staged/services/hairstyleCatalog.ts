/**
 * Hairstyle catalog service (Hairstyles v1, Plan B).
 *
 * Loads the curated men hairstyle catalog (copy of
 * features/hairstyles/hairstyle_catalog.json into app assets, mirroring the
 * style_catalog convention). Rules baked into the catalog by J:
 *   - >=3 curator-approved exemplars per lane (excluded images never ship)
 *   - deck = ONE-FACE design: every card is the same generic neutral head,
 *     front-facing, neck-up; the only variable across cards is hair
 *   - colorways = the natural 8 (black..platinum; fantasy lane deferred)
 */

import catalog from '../../../assets/catalog/hairstyle_catalog.json';

export const HAIR_COLOR_PALETTE = [
  'black',
  'dark_brown',
  'chestnut',
  'blonde',
  'auburn',
  'gray',
  'silver',
  'platinum',
] as const;

export type HairColor = (typeof HAIR_COLOR_PALETTE)[number];

export interface HairstyleCatalogEntry {
  id: string;
  name: string;
  definition: string;
  exemplars: Array<{ file: string; source_url: string }>;
  colorways: string[];
}

const typed = catalog as unknown as {
  version: number;
  palette: string[];
  styles: HairstyleCatalogEntry[];
};

export const HAIRSTYLE_CATALOG: HairstyleCatalogEntry[] = typed.styles;

const byId = new Map(HAIRSTYLE_CATALOG.map((s) => [s.id, s]));

/** Look up a hairstyle by id (undefined on catalog drift — callers guard). */
export function hairstyleById(id: string): HairstyleCatalogEntry | undefined {
  return byId.get(id);
}

/** Ordered deck entries (catalog order = vote-tally ship order). */
export const HAIRSTYLE_DECK_IDS = HAIRSTYLE_CATALOG.map((s) => s.id);

/** Human label for a colorway id (chips show these). */
export function hairColorLabel(color: string): string {
  const labels: Record<string, string> = {
    black: 'Black',
    dark_brown: 'Dark Brown',
    chestnut: 'Chestnut',
    blonde: 'Blonde',
    auburn: 'Auburn',
    gray: 'Gray',
    silver: 'Silver',
    platinum: 'Platinum',
  };
  return labels[color] ?? color;
}

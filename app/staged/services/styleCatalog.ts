/**
 * Style catalog service — loads the compiled 33-style catalog (copy of
 * workspace-compiled catalog; source of truth curated by J, rule: a style
 * ships only with >=3 curator-approved images).
 *
 * Tab membership comes from the catalog's `gender_tab` list: the Men tab
 * shows exactly style_catalog.gender_tab.men, Women tab shows
 * gender_tab.women. Unisex styles appear in BOTH tabs (the catalog drives
 * duplication; we never filter it client-side).
 */

import catalog from '../../../compiled/style_catalog.json';

export interface StyleExemplarRecord {
  file: string;
  url: string;
  caption: string;
  curator_vote: string | null;
}

export interface UnratedExemplarRecord {
  file: string;
  caption?: string;
  curator_vote?: string | null;
}

export interface StyleCatalogEntry {
  id: string;
  name: string;
  gender: 'men' | 'women' | 'unisex';
  identity: string;
  cues: string[];
  nots: string[];
  exemplars: StyleExemplarRecord[];
  /** Curator-unrated fallback exemplars (used when approved list < 2). */
  unrated?: UnratedExemplarRecord[];
}

const typed = catalog as unknown as {
  version: number;
  gender_tab: { men: string[]; women: string[] };
  styles: StyleCatalogEntry[];
};

export const STYLE_CATALOG: StyleCatalogEntry[] = typed.styles;

/** Men tab = exactly the catalog's gender_tab.men ids, in catalog order. */
export const MEN_TAB_IDS: string[] = typed.gender_tab.men;

/** Women tab = exactly the catalog's gender_tab.women ids, in catalog order. */
export const WOMEN_TAB_IDS: string[] = typed.gender_tab.women;

const byId = new Map(STYLE_CATALOG.map((s) => [s.id, s]));

/** Look up a style by id (undefined if the catalog drifts — callers guard). */
export function styleById(id: string): StyleCatalogEntry | undefined {
  return byId.get(id);
}

/** Ordered pill entries for a tab, resolved against the catalog. */
export function stylesForTab(tab: 'men' | 'women'): StyleCatalogEntry[] {
  const order = tab === 'men' ? MEN_TAB_IDS : WOMEN_TAB_IDS;
  return order.map((id) => byId.get(id)).filter((s): s is StyleCatalogEntry => Boolean(s));
}

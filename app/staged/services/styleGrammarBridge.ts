/**
 * styleGrammarBridge — read side of Style Preferences for outfit generation.
 *
 * STYLE INTEGRATION SEAM (outfitGen.ts): generateOutfitFromGarment() accepts
 * an optional `styleGrammar` param, "an extra re-weighting pass on top of the
 * base attribute scoring" (see its header, lines ~1-20 and ~130-145).
 *
 * This bridge loads the user's selected style ids + catalog entries adjacent
 * to the outfit-generation call site and folds them into a StyleGrammar list,
 * formality-centered from the catalog, so the preference data is READY at the
 * call site (GeneratedOutfitScreen.runGeneration).
 *
 * TODO (full grammar mapping — next step, not this ship): the catalog's
 * identity/cues/nots fields are qualitative; a quantitative per-style spec
 * (slot weights, push_in/push_out attribute maps per styles/catalog/styles/*.yaml)
 * is needed before outfitGen can act on individual rules. Interim v1 bridge:
 *  - styleIds + entries supplied verbatim (the full preference data),
 *  - formalityCenter inferred from the catalog's exemplar cues as a coarse
 *    signal so a grammar consumer can already nudge band scoring,
 *  - pushIn/pushOut remain undefined until the quantitative spec lands.
 */

import type { StyleGrammar } from '../types';
import { styleById, type StyleCatalogEntry } from './styleCatalog';
import { loadStylePrefs } from './stylePreferences';

/** Coarse formality center inference from catalog cues/exemplars (v1). */
function inferFormalityCenter(entry: StyleCatalogEntry): number | undefined {
  const text = `${entry.identity} ${(entry.cues ?? []).join(' ')} ${(entry.exemplars ?? []).join(' ')}`.toLowerCase();
  const has = (words: string[]) => words.some((w) => text.includes(w));
  if (has(['tailoring', 'tuxedo', 'black tie', 'evening wear', 'formal'])) return 4;
  if (has(['blazer', 'office', 'business', 'polished'])) return 3;
  if (has(['streetwear', 'athleisure', 'skate', 'punk', 'grunge', 'casual'])) return 1;
  if (has(['relaxed', 'laid-back', 'boho', 'coastal', 'weekend'])) return 2;
  return 2; // neutral band
}

/**
 * Load the user's selected styles and map them to the outfitGen seam format.
 * Returns `styleGrammars` (undefined when none selected — call site passes
 * it straight into generateOutfitFromGarment's options, base behavior
 * unchanged when the user has no preferences).
 */
export async function loadStyleGrammarForGeneration(
  deviceSubjectId?: string | null,
): Promise<{ styleIds: string[]; styleGrammars: StyleGrammar[] | undefined }> {
  const styleIds = await loadStylePrefs(deviceSubjectId);
  if (styleIds.length === 0) return { styleIds, styleGrammars: undefined };
  const grammars: StyleGrammar[] = [];
  for (const id of styleIds) {
    const entry = styleById(id);
    if (!entry) continue; // catalog drift guard
    grammars.push({
      styleId: id,
      formalityCenter: inferFormalityCenter(entry),
      // pushIn / pushOut intentionally undefined in v1 — TODO above.
    });
  }
  return { styleIds, styleGrammars: grammars.length > 0 ? grammars : undefined };
}

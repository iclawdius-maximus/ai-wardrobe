import assert from 'node:assert/strict';
import {
  MEN_TAB_IDS,
  WOMEN_TAB_IDS,
  STYLE_CATALOG,
  stylesForTab,
  styleById,
} from '../app/staged/services/styleCatalog';
import { loadStyleGrammarForGeneration } from '../app/staged/services/styleGrammarBridge';
import { loadStylePrefs } from '../app/staged/services/stylePreferences';

jest.mock('../app/staged/services/stylePreferences', () => ({
  ...jest.requireActual('../app/staged/services/stylePreferences'),
  loadStylePrefs: jest.fn(),
}));

const mockLoadStylePrefs = loadStylePrefs as jest.MockedFunction<
  typeof loadStylePrefs
>;

describe('StyleCatalog service', () => {
  it('loads the full 33-style catalog with men/women/unisex genders', () => {
    assert.equal(STYLE_CATALOG.length, 33);
    const genders = new Set(STYLE_CATALOG.map((s) => s.gender));
    assert.ok(genders.has('men'));
    assert.ok(genders.has('women'));
    assert.ok(genders.has('unisex'));
  });

  it('men/women tab id lists resolve to catalog entries in catalog order', () => {
    const men = stylesForTab('men');
    assert.equal(men.length, MEN_TAB_IDS.length);
    men.forEach((entry, i) => assert.equal(entry.id, MEN_TAB_IDS[i]));
    const women = stylesForTab('women');
    assert.equal(women.length, WOMEN_TAB_IDS.length);
    women.forEach((entry, i) => assert.equal(entry.id, WOMEN_TAB_IDS[i]));
  });

  it('unisex styles appear in both tabs (catalog drives duplication)', () => {
    const unisex = STYLE_CATALOG.filter((s) => s.gender === 'unisex').map((s) => s.id);
    assert.ok(unisex.length > 0);
    for (const id of unisex) {
      assert.ok(MEN_TAB_IDS.includes(id), `${id} expected in Men tab`);
      assert.ok(WOMEN_TAB_IDS.includes(id), `${id} expected in Women tab`);
    }
  });

  it('styleById round-trips known ids and guards unknown ids', () => {
    assert.equal(styleById('minimalist')?.id, 'minimalist');
    assert.equal(styleById('not_a_real_style'), undefined);
  });
});

describe('styleGrammarBridge (outfitGen read side)', () => {
  it('returns undefined grammars when no preferences selected', async () => {
    mockLoadStylePrefs.mockResolvedValue([]);
    const { styleIds, styleGrammars } = await loadStyleGrammarForGeneration('subj_test');
    assert.deepEqual(styleIds, []);
    assert.equal(styleGrammars, undefined);
  });

  it('maps selected ids to StyleGrammar entries with styleId present', async () => {
    mockLoadStylePrefs.mockResolvedValue(['minimalist']);
    const { styleGrammars } = await loadStyleGrammarForGeneration('subj_test');
    assert.ok(Array.isArray(styleGrammars));
    assert.equal(styleGrammars![0].styleId, 'minimalist');
    assert.equal(typeof styleGrammars![0].formalityCenter, 'number');
  });
});

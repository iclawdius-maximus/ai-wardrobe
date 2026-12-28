/**
 * unit tests — Hairstyles v1 persistence + notification guards (jest).
 *
 * Mirrors the stylePreferences/outfitNotifications test approach: the
 * Supabase client and AsyncStorage are mocked; the notification module
 * must resolve to a no-op without expo-notifications (current OTA builds).
 * The production-CRUD verification against the real user_hair_preferences
 * table is run separately via supabase migration push + SQL (documented in
 * the feature report) — unit tests here assert the client behavior.
 */

jest.mock('../../lib/supabase', () => ({
  supabase: {
    auth: {
      getSession: jest.fn().mockResolvedValue({ data: { session: null }, error: null }),
      getUser: jest.fn().mockResolvedValue({ data: { user: null }, error: null }),
    },
    from: jest.fn(),
  },
}));

jest.mock('@react-native-async-storage/async-storage', () => ({
  getItem: jest.fn().mockResolvedValue(null),
  setItem: jest.fn().mockResolvedValue(undefined),
}));

jest.mock('../../lib/approach2/queue', () => ({
  enqueueJob: jest.fn().mockResolvedValue('job-123'),
}));

import { supabase } from '../../lib/supabase';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {
  resolveHairUserId,
  loadHairPrefs,
  applyHairChoice,
  toggleHairFavorite,
} from '../../app/staged/services/hairPreferences';
import { scheduleHairReadyNotification } from '../../app/staged/services/hairNotifications';

type Chain = {
  select: jest.Mock;
  eq: jest.Mock;
  maybeSingle: jest.Mock;
  upsert: jest.Mock;
};

function chainResult(data: unknown, error: unknown = null): Chain {
  const maybeSingle = jest.fn().mockResolvedValue({ data, error });
  const eq = jest.fn().mockReturnValue({ maybeSingle });
  const select = jest.fn().mockReturnValue({ eq });
  const upsert = jest.fn().mockResolvedValue({ error: null });
  (supabase.from as jest.Mock).mockReturnValue({ select, upsert });
  return { select, eq, maybeSingle, upsert };
}

beforeEach(() => {
  (supabase.from as jest.Mock).mockClear();
  (supabase.auth.getSession as jest.Mock).mockClear().mockResolvedValue({ data: { session: null }, error: null });
  (supabase.auth.getUser as jest.Mock).mockClear().mockResolvedValue({ data: { user: null }, error: null });
  (AsyncStorage.getItem as jest.Mock).mockClear().mockResolvedValue(null);
  (AsyncStorage.setItem as jest.Mock).mockClear().mockResolvedValue(undefined);
});

describe('hairPreferences (user_hair_preferences client)', () => {
  it('resolveHairUserId prefers auth_<uid> from active Supabase session over subjectId', async () => {
    (supabase.auth.getSession as jest.Mock).mockResolvedValueOnce({
      data: { session: { user: { id: 'uid-abc-123' } } },
      error: null,
    });
    expect(await resolveHairUserId('subj_42')).toBe('auth_uid-abc-123');
  });

  it('resolveHairUserId uses the staged subjectId when given', async () => {
    expect(await resolveHairUserId('subj_42')).toBe('subj_42');
  });

  it('bootstraps a stable anonymous user_ref when no subject exists', async () => {
    let stored: string | null = null;
    (AsyncStorage.getItem as jest.Mock).mockImplementation(async () => stored);
    (AsyncStorage.setItem as jest.Mock).mockImplementation(async (_k, v) => {
      stored = v;
    });
    const a = await resolveHairUserId(null);
    const b = await resolveHairUserId(undefined);
    expect(a).toBe(b);
    expect(a).toMatch(/^anon_/);
  });

  it('loadHairPrefs maps the server row (EMPTY record when absent)', async () => {
    const c = chainResult(null); // no row yet
    expect(await loadHairPrefs('s1')).toEqual({ hairstyleId: '', hairColor: '', favorites: [] });
    expect(c.select).toHaveBeenCalledWith('hairstyle_id, hair_color, favorites');

    chainResult({ hairstyle_id: 'high_and_tight', hair_color: 'blonde', favorites: ['high_and_tight@blonde'] });
    expect(await loadHairPrefs('s1')).toEqual({
      hairstyleId: 'high_and_tight',
      hairColor: 'blonde',
      favorites: ['high_and_tight@blonde'],
    });
  });

  it('applyHairChoice upserts onConflict user_ref and mirrors locally', async () => {
    chainResult(null);
    const c = chainResult(null);
    const next = await applyHairChoice('fade', 'silver', 's1');
    expect(next).toEqual({ hairstyleId: 'fade', hairColor: 'silver', favorites: [] });
    expect(c.upsert).toHaveBeenCalledWith(
      expect.objectContaining({
        user_ref: 's1',
        hairstyle_id: 'fade',
        hair_color: 'silver',
      }),
      { onConflict: 'user_ref' },
    );
  });

  it('toggleHairFavorite adds then removes a styleId@color key', async () => {
    // Seed: server has high_and_tight@black already favorited (loadHairPrefs read).
    chainResult({ hairstyle_id: '', hair_color: '', favorites: ['high_and_tight@black'] });
    const cRemove = chainResult({ hairstyle_id: '', hair_color: '', favorites: ['high_and_tight@black'] });
    let favs = await toggleHairFavorite('high_and_tight@black', 's1');
    expect(favs).toEqual([]);
    expect(cRemove.upsert).toHaveBeenCalledWith(
      expect.objectContaining({ user_ref: 's1', favorites: [] }),
      { onConflict: 'user_ref' },
    );

    const cAdd = chainResult(null); // no row → toggle adds fresh
    favs = await toggleHairFavorite('high_and_tight@black', 's1');
    expect(favs).toEqual(['high_and_tight@black']);
    expect(cAdd.upsert).toHaveBeenCalledWith(
      expect.objectContaining({ user_ref: 's1', favorites: ['high_and_tight@black'] }),
      { onConflict: 'user_ref' },
    );
  });

  it('server failures fall back to the AsyncStorage mirror', async () => {
    (supabase.from as jest.Mock).mockImplementation(() => {
      throw new Error('network down');
    });
    const mirror = JSON.stringify({ hairstyleId: 'surfer_style', hairColor: 'auburn', favorites: [] });
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(mirror);
    expect(await loadHairPrefs('s1')).toEqual({
      hairstyleId: 'surfer_style',
      hairColor: 'auburn',
      favorites: [],
    });
  });
});

describe('hairNotifications (outfitNotifications pattern, guarded no-op)', () => {
  it('resolves to null without the expo-notifications native module', async () => {
    await expect(scheduleHairReadyNotification('high_and_tight')).resolves.toBeNull();
  });
});

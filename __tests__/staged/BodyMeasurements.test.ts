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

import AsyncStorage from '@react-native-async-storage/async-storage';
import { supabase } from '../../lib/supabase';
import {
  EMPTY_BODY_MEASUREMENTS,
  formatBodyMeasurementsSummary,
  loadBodyMeasurements,
  resolveBodyMeasurementsUserId,
  saveBodyMeasurements,
} from '../../app/staged/services/bodyMeasurements';

function chainResult(data: unknown, error: unknown = null) {
  const maybeSingle = jest.fn().mockResolvedValue({ data, error });
  const eq = jest.fn().mockReturnValue({ maybeSingle });
  const select = jest.fn().mockReturnValue({ eq });
  const upsert = jest.fn().mockResolvedValue({ error: null });
  (supabase.from as jest.Mock).mockReturnValue({ select, upsert });
  return { select, eq, maybeSingle, upsert };
}

beforeEach(() => {
  (supabase.from as jest.Mock).mockClear();
  (supabase.auth.getSession as jest.Mock)
    .mockClear()
    .mockResolvedValue({ data: { session: null }, error: null });
  (supabase.auth.getUser as jest.Mock)
    .mockClear()
    .mockResolvedValue({ data: { user: null }, error: null });
  (AsyncStorage.getItem as jest.Mock).mockClear().mockResolvedValue(null);
  (AsyncStorage.setItem as jest.Mock).mockClear().mockResolvedValue(undefined);
});

describe('bodyMeasurements (user_body_measurements client)', () => {
  it('prefers auth_<uid> from active Supabase session over subjectId', async () => {
    (supabase.auth.getSession as jest.Mock).mockResolvedValueOnce({
      data: { session: { user: { id: 'uid-body-99' } } },
      error: null,
    });
    expect(await resolveBodyMeasurementsUserId('subj_42')).toBe('auth_uid-body-99');
  });

  it('uses subjectId when unauthenticated, else stable anon ref', async () => {
    expect(await resolveBodyMeasurementsUserId('subj_42')).toBe('subj_42');

    let stored: string | null = null;
    (AsyncStorage.getItem as jest.Mock).mockImplementation(async () => stored);
    (AsyncStorage.setItem as jest.Mock).mockImplementation(async (_k, v) => {
      stored = v;
    });
    const a = await resolveBodyMeasurementsUserId(null);
    const b = await resolveBodyMeasurementsUserId(undefined);
    expect(a).toBe(b);
    expect(a).toMatch(/^anon_/);
  });

  it('loadBodyMeasurements maps Supabase row and refreshes local mirror', async () => {
    const c = chainResult({
      shoulders: '38',
      hips: 38,
      waist: 26,
      height: 65,
      weight: 132,
      gender: 'female',
    });
    const loaded = await loadBodyMeasurements('subj_1');
    expect(supabase.from).toHaveBeenCalledWith('user_body_measurements');
    expect(c.select).toHaveBeenCalledWith(
      'shoulders, hips, waist, height, weight, gender',
    );
    expect(loaded).toEqual({
      shoulders: 38,
      hips: 38,
      waist: 26,
      height: 65,
      weight: 132,
      gender: 'female',
    });
    expect(AsyncStorage.setItem).toHaveBeenCalled();
  });

  it('saveBodyMeasurements mirrors locally and upserts onConflict user_ref', async () => {
    const c = chainResult(null);
    const saved = await saveBodyMeasurements(
      {
        shoulders: 45,
        hips: 40,
        waist: 36,
        height: 71,
        weight: 185,
        gender: 'male',
      },
      'subj_1',
    );
    expect(saved).toEqual({
      shoulders: 45,
      hips: 40,
      waist: 36,
      height: 71,
      weight: 185,
      gender: 'male',
    });
    expect(c.upsert).toHaveBeenCalledWith(
      {
        user_ref: 'subj_1',
        shoulders: 45,
        hips: 40,
        waist: 36,
        height: 71,
        weight: 185,
        gender: 'male',
      },
      { onConflict: 'user_ref' },
    );
  });

  it('falls back to AsyncStorage mirror when Supabase read fails or returns null', async () => {
    (supabase.from as jest.Mock).mockImplementation(() => {
      throw new Error('offline');
    });
    (AsyncStorage.getItem as jest.Mock).mockResolvedValue(
      JSON.stringify({
        shoulders: 35,
        hips: 41,
        waist: 28,
        height: 64,
        weight: 130,
        gender: 'female',
      }),
    );
    expect(await loadBodyMeasurements('subj_1')).toEqual({
      shoulders: 35,
      hips: 41,
      waist: 28,
      height: 64,
      weight: 130,
      gender: 'female',
    });
  });

  it('formats compact Settings subtitle summary', () => {
    expect(formatBodyMeasurementsSummary(EMPTY_BODY_MEASUREMENTS)).toBe('');
    expect(
      formatBodyMeasurementsSummary({
        shoulders: 38,
        hips: 38,
        waist: 26,
        height: 65,
        weight: 132,
        gender: 'female',
      }),
    ).toBe('Female · Hourglass');
    expect(
      formatBodyMeasurementsSummary({
        shoulders: null,
        hips: null,
        waist: null,
        height: 70,
        weight: 175,
        gender: 'male',
      }),
    ).toBe('Male · 70 in · 175 lb');
  });
});

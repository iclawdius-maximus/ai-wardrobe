import {
  BODY_TYPE_LABELS,
  computeBmiImperial,
  deriveBodyType,
  formatBodyTypeLabel,
  parseMeasurementInput,
  type FemaleBodyType,
  type MaleBodyType,
} from '../../app/staged/services/bodyTypeLogic';

describe('bodyTypeLogic — all 10 descriptors reachable + edge cases', () => {
  describe('female descriptors (all 5)', () => {
    it('classifies female hourglass (balanced shoulders/hips, defined waist)', () => {
      const result = deriveBodyType({
        gender: 'female',
        shoulders: 38,
        hips: 38,
        waist: 26,
      });
      expect(result).toBe<FemaleBodyType>('hourglass');
      expect(formatBodyTypeLabel(result)).toBe('Hourglass');
    });

    it('classifies female pear (hips noticeably wider than shoulders)', () => {
      const result = deriveBodyType({
        gender: 'female',
        shoulders: 35,
        hips: 41,
        waist: 28,
      });
      expect(result).toBe<FemaleBodyType>('pear');
      expect(formatBodyTypeLabel(result)).toBe('Pear');
    });

    it('classifies female inverted_triangle (shoulders noticeably wider than hips)', () => {
      const result = deriveBodyType({
        gender: 'female',
        shoulders: 41,
        hips: 35,
        waist: 30,
      });
      expect(result).toBe<FemaleBodyType>('inverted_triangle');
      expect(formatBodyTypeLabel(result)).toBe('Inverted Triangle');
    });

    it('classifies female apple (full midsection relative to shoulders & hips)', () => {
      const result = deriveBodyType({
        gender: 'female',
        shoulders: 39,
        hips: 38,
        waist: 36,
      });
      expect(result).toBe<FemaleBodyType>('apple');
      expect(formatBodyTypeLabel(result)).toBe('Apple');
    });

    it('classifies female rectangle (balanced shoulders/hips without deep waist curve)', () => {
      const result = deriveBodyType({
        gender: 'female',
        shoulders: 36,
        hips: 36,
        waist: 30,
      });
      expect(result).toBe<FemaleBodyType>('rectangle');
      expect(formatBodyTypeLabel(result)).toBe('Rectangle');
    });

    it('uses height/weight BMI gently as context for borderline female apple', () => {
      // W/H = 31/36.5 = 0.849, W/S = 31/37 = 0.838 (borderline: rectangle without BMI, apple with high BMI)
      expect(
        deriveBodyType({
          gender: 'female',
          shoulders: 37,
          hips: 36.5,
          waist: 31,
        }),
      ).toBe('rectangle');

      expect(
        deriveBodyType({
          gender: 'female',
          shoulders: 37,
          hips: 36.5,
          waist: 31,
          height: 64,
          weight: 175, // BMI ~30.0
        }),
      ).toBe('apple');
    });
  });

  describe('male descriptors (all 5)', () => {
    it('classifies male trapezoid (classic athletic V-taper)', () => {
      const result = deriveBodyType({
        gender: 'male',
        shoulders: 45,
        hips: 40,
        waist: 36,
      });
      expect(result).toBe<MaleBodyType>('trapezoid');
      expect(formatBodyTypeLabel(result)).toBe('Trapezoid');
    });

    it('classifies male inverted_triangle (pronounced broad-shoulder V-taper)', () => {
      const result = deriveBodyType({
        gender: 'male',
        shoulders: 48,
        hips: 38,
        waist: 33,
      });
      expect(result).toBe<MaleBodyType>('inverted_triangle');
      expect(formatBodyTypeLabel(result)).toBe('Inverted Triangle');
    });

    it('classifies male triangle (hips wider than shoulders)', () => {
      const result = deriveBodyType({
        gender: 'male',
        shoulders: 40,
        hips: 43,
        waist: 36,
      });
      expect(result).toBe<MaleBodyType>('triangle');
      expect(formatBodyTypeLabel(result)).toBe('Triangle');
    });

    it('classifies male oval (waist prominent relative to shoulders & hips)', () => {
      const result = deriveBodyType({
        gender: 'male',
        shoulders: 43,
        hips: 41,
        waist: 42,
      });
      expect(result).toBe<MaleBodyType>('oval');
      expect(formatBodyTypeLabel(result)).toBe('Oval');
    });

    it('classifies male rectangle (aligned shoulders, waist, and hips)', () => {
      const result = deriveBodyType({
        gender: 'male',
        shoulders: 41,
        hips: 40,
        waist: 36,
      });
      expect(result).toBe<MaleBodyType>('rectangle');
      expect(formatBodyTypeLabel(result)).toBe('Rectangle');
    });

    it('uses height/weight BMI gently as context for borderline male oval', () => {
      // W/S = 38/42.5 = 0.894, W/H = 38/40 = 0.95 (rectangle without BMI, oval with BMI >= 30)
      expect(
        deriveBodyType({
          gender: 'male',
          shoulders: 42.5,
          hips: 40,
          waist: 38,
        }),
      ).toBe('rectangle');

      expect(
        deriveBodyType({
          gender: 'male',
          shoulders: 42.5,
          hips: 40,
          waist: 38,
          height: 69,
          weight: 215, // BMI ~31.7
        }),
      ).toBe('oval');
    });
  });

  describe('insufficient / invalid inputs and helpers', () => {
    it('returns null and "—" when gender or any core measurement is missing or <= 0', () => {
      expect(
        deriveBodyType({ gender: null, shoulders: 38, hips: 38, waist: 26 }),
      ).toBeNull();
      expect(
        deriveBodyType({ gender: 'female', shoulders: null, hips: 38, waist: 26 }),
      ).toBeNull();
      expect(
        deriveBodyType({ gender: 'female', shoulders: 0, hips: 38, waist: 26 }),
      ).toBeNull();
      expect(
        deriveBodyType({ gender: 'male', shoulders: 44, hips: -10, waist: 34 }),
      ).toBeNull();
      expect(
        deriveBodyType({ gender: 'male', shoulders: 44, hips: 40, waist: Number.NaN }),
      ).toBeNull();
      expect(formatBodyTypeLabel(null)).toBe('—');
    });

    it('parseMeasurementInput validates empty, positive, zero, negative, and garbage text', () => {
      expect(parseMeasurementInput('')).toEqual({ value: null, error: null });
      expect(parseMeasurementInput('   ')).toEqual({ value: null, error: null });
      expect(parseMeasurementInput('38.5')).toEqual({ value: 38.5, error: null });
      expect(parseMeasurementInput('0')).toEqual({
        value: null,
        error: 'Must be greater than 0',
      });
      expect(parseMeasurementInput('-12')).toEqual({
        value: null,
        error: 'Must be greater than 0',
      });
      expect(parseMeasurementInput('abc')).toEqual({
        value: null,
        error: 'Enter a valid number',
      });
    });

    it('computeBmiImperial calculates US imperial BMI or returns null when invalid', () => {
      expect(computeBmiImperial(70, 175)).toBeCloseTo(25.107, 2);
      expect(computeBmiImperial(0, 175)).toBeNull();
      expect(computeBmiImperial(70, null)).toBeNull();
    });

    it('BODY_TYPE_LABELS covers all unique descriptor keys', () => {
      expect(Object.keys(BODY_TYPE_LABELS).sort()).toEqual([
        'apple',
        'hourglass',
        'inverted_triangle',
        'oval',
        'pear',
        'rectangle',
        'trapezoid',
        'triangle',
      ]);
    });
  });
});

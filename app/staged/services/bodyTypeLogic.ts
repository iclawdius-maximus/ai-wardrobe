/**
 * Pure body-type classification logic (Body Measurements v1).
 *
 * Units:
 *   - Shoulders, hips, waist, and height are entered in inches (`in`).
 *   - Weight is entered in pounds (`lb`).
 *   - Core classification uses dimensionless ratios of (shoulders, hips, waist),
 *     so shoulder/hip/waist comparisons are scale-invariant as long as all three
 *     use the same unit. Height (`in`) and weight (`lb`) are used ONLY as gentle
 *     BMI context for borderline midsection fullness (Apple / Oval).
 *
 * All three core measurements (shoulders, hips, waist) must be finite numbers > 0
 * and gender must be 'female' or 'male'. Otherwise returns `null` (display "—").
 *
 * ---------------------------------------------------------------------------
 * Classification Formulas
 * ---------------------------------------------------------------------------
 * Let S = shoulders, H = hips, W = waist (all > 0).
 * Optional BMI (when height > 0 and weight > 0):
 *   bmi = (weight / (height * height)) * 703
 *
 * FEMALE (5 descriptors: apple, pear, inverted_triangle, hourglass, rectangle)
 *   1. apple (full midsection / round):
 *        (W / H >= 0.88 && W / S >= 0.85)
 *        OR (bmi !== null && bmi >= 28 && W / H >= 0.84 && W / S >= 0.82)
 *   2. pear (triangle — hips noticeably broader than shoulders):
 *        H / S >= 1.05
 *   3. inverted_triangle (shoulders noticeably broader than hips):
 *        S / H >= 1.05
 *   4. hourglass (balanced shoulders & hips within ±5% + defined waist):
 *        W / S <= 0.75 && W / H <= 0.75
 *   5. rectangle (balanced shoulders & hips with straight/athletic waist):
 *        fallback
 *
 * MALE (5 descriptors: oval, triangle, inverted_triangle, trapezoid, rectangle)
 *   1. oval (full midsection — waist prominent relative to shoulders & hips):
 *        W / S >= 0.95
 *        OR (W / S >= 0.90 && W / H >= 0.98)
 *        OR (bmi !== null && bmi >= 30 && W / S >= 0.88 && W / H >= 0.94)
 *   2. triangle (lower frame / hips broader than shoulders):
 *        H / S >= 1.05
 *        OR (W / S >= 0.88 && H / S >= 1.02)
 *   3. inverted_triangle (pronounced athletic V-taper):
 *        S / W >= 1.32 && S / H >= 1.12
 *   4. trapezoid (classic balanced V-taper — shoulders moderately broader than
 *      waist & hips):
 *        S / W >= 1.15 && S / H >= 1.04
 *   5. rectangle (straight torso — shoulders, waist, and hips relatively aligned):
 *        fallback
 */

export type MeasurementGender = 'female' | 'male';

export type FemaleBodyType =
  | 'apple'
  | 'pear'
  | 'inverted_triangle'
  | 'hourglass'
  | 'rectangle';

export type MaleBodyType =
  | 'rectangle'
  | 'triangle'
  | 'inverted_triangle'
  | 'trapezoid'
  | 'oval';

export type BodyTypeDescriptor = FemaleBodyType | MaleBodyType;

export interface BodyTypeInput {
  gender: MeasurementGender | null | undefined;
  shoulders: number | null | undefined;
  hips: number | null | undefined;
  waist: number | null | undefined;
  height?: number | null | undefined;
  weight?: number | null | undefined;
}

export const BODY_TYPE_LABELS: Record<BodyTypeDescriptor, string> = {
  apple: 'Apple',
  pear: 'Pear',
  inverted_triangle: 'Inverted Triangle',
  hourglass: 'Hourglass',
  rectangle: 'Rectangle',
  triangle: 'Triangle',
  trapezoid: 'Trapezoid',
  oval: 'Oval',
};

export function isPositiveNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

/**
 * Parse a user-entered numeric string into a positive finite number, or null.
 * Empty / whitespace-only strings return `{ value: null, error: null }`.
 * Non-numeric or <= 0 values return `{ value: null, error: string }`.
 */
export function parseMeasurementInput(raw: string): {
  value: number | null;
  error: string | null;
} {
  const trimmed = raw.trim();
  if (!trimmed) {
    return { value: null, error: null };
  }
  const parsed = Number(trimmed);
  if (!Number.isFinite(parsed)) {
    return { value: null, error: 'Enter a valid number' };
  }
  if (parsed <= 0) {
    return { value: null, error: 'Must be greater than 0' };
  }
  return { value: parsed, error: null };
}

/** Compute US imperial BMI (lb / in^2 * 703) when both height & weight are valid > 0. */
export function computeBmiImperial(
  heightIn?: number | null,
  weightLb?: number | null,
): number | null {
  if (!isPositiveNumber(heightIn) || !isPositiveNumber(weightLb)) {
    return null;
  }
  return (weightLb / (heightIn * heightIn)) * 703;
}

/**
 * Derive a body-type descriptor from shoulders, hips, waist, and gender
 * (with height & weight as optional BMI context).
 * Returns `null` when required inputs are missing or <= 0.
 */
export function deriveBodyType(input: BodyTypeInput): BodyTypeDescriptor | null {
  const { gender, shoulders, hips, waist, height, weight } = input;
  if (gender !== 'female' && gender !== 'male') {
    return null;
  }
  if (
    !isPositiveNumber(shoulders) ||
    !isPositiveNumber(hips) ||
    !isPositiveNumber(waist)
  ) {
    return null;
  }

  const bmi = computeBmiImperial(height, weight);
  const wToH = waist / hips;
  const wToS = waist / shoulders;
  const sToH = shoulders / hips;
  const hToS = hips / shoulders;
  const sToW = shoulders / waist;

  if (gender === 'female') {
    if (
      (wToH >= 0.88 && wToS >= 0.85) ||
      (bmi !== null && bmi >= 28 && wToH >= 0.84 && wToS >= 0.82)
    ) {
      return 'apple';
    }
    if (hToS >= 1.05) {
      return 'pear';
    }
    if (sToH >= 1.05) {
      return 'inverted_triangle';
    }
    if (wToS <= 0.75 && wToH <= 0.75) {
      return 'hourglass';
    }
    return 'rectangle';
  }

  // Male heuristics
  if (
    wToS >= 0.95 ||
    (wToS >= 0.90 && wToH >= 0.98) ||
    (bmi !== null && bmi >= 30 && wToS >= 0.88 && wToH >= 0.94)
  ) {
    return 'oval';
  }
  if (hToS >= 1.05 || (wToS >= 0.88 && hToS >= 1.02)) {
    return 'triangle';
  }
  if (sToW >= 1.32 && sToH >= 1.12) {
    return 'inverted_triangle';
  }
  if (sToW >= 1.15 && sToH >= 1.04) {
    return 'trapezoid';
  }
  return 'rectangle';
}

/** Human-readable display label ("Hourglass", "Inverted Triangle", or "—"). */
export function formatBodyTypeLabel(descriptor: BodyTypeDescriptor | null): string {
  if (!descriptor) return '—';
  return BODY_TYPE_LABELS[descriptor];
}

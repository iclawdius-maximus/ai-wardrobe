import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Keyboard,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { ICON_CHEVRON_LEFT_INK } from '../components/StudioIcons';
import {
  deriveBodyType,
  formatBodyTypeLabel,
  parseMeasurementInput,
  type MeasurementGender,
} from '../services/bodyTypeLogic';
import {
  loadBodyMeasurements,
  saveBodyMeasurements,
  type BodyMeasurementsRecord,
} from '../services/bodyMeasurements';
import { MONO_TEXT, RADIUS, SPACING, STUDIO } from '../theme';

/** Visible OTA delivery marker (same convention as Hair v1.2). */
export const BODY_MEASUREMENTS_MARKER = 'Body Meas v1';

export interface BodyMeasurementsScreenProps {
  onBack: () => void;
  /** Staged-flow subject id (fallback scope when signed out). */
  subjectId?: string | null;
  /** Optional initial hydrated measurements from wardrobeStore. */
  initialRecord?: BodyMeasurementsRecord;
  /** Optional callback so parent / store updates Settings row summary live. */
  onSaved?: (record: BodyMeasurementsRecord) => void;
}

interface FieldDraft {
  shoulders: string;
  hips: string;
  waist: string;
  height: string;
  weight: string;
}

function numToDraft(n: number | null | undefined): string {
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? String(n) : '';
}

function recordToDraft(record?: BodyMeasurementsRecord): FieldDraft {
  return {
    shoulders: numToDraft(record?.shoulders),
    hips: numToDraft(record?.hips),
    waist: numToDraft(record?.waist),
    height: numToDraft(record?.height),
    weight: numToDraft(record?.weight),
  };
}

/**
 * Body Measurements screen (Body Meas v1):
 * - Reached from Settings -> "Body measurements".
 * - "Body Type" section: Shoulders, Hips, Waist numeric inputs (in) + dynamic
 *   read-only body-type descriptor chip ("Body type: Hourglass" or "Body type: —").
 * - "Profile" section: Gender segmented control (Female / Male), Height (in),
 *   and Weight (lb).
 * - Persists all six fields to Supabase `user_body_measurements` + AsyncStorage
 *   mirror (same pattern as user_hair_preferences post-privacy-lockdown).
 */
export function BodyMeasurementsScreen({
  onBack,
  subjectId,
  initialRecord,
  onSaved,
}: BodyMeasurementsScreenProps) {
  const [draft, setDraft] = useState<FieldDraft>(() => recordToDraft(initialRecord));
  const [gender, setGender] = useState<MeasurementGender | null>(
    initialRecord?.gender ?? null,
  );
  const [loading, setLoading] = useState(!initialRecord);
  const [saving, setSaving] = useState(false);
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const loaded = await loadBodyMeasurements(subjectId);
        if (!mounted) return;
        setDraft(recordToDraft(loaded));
        setGender(loaded.gender);
        onSaved?.(loaded);
      } catch (err) {
        console.warn('[bodyMeasurements] load failed:', err);
      } finally {
        if (mounted) setLoading(false);
      }
    })();
    return () => {
      mounted = false;
    };
    // load once per mount / subject change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [subjectId]);

  const parsed = useMemo(() => {
    const shoulders = parseMeasurementInput(draft.shoulders);
    const hips = parseMeasurementInput(draft.hips);
    const waist = parseMeasurementInput(draft.waist);
    const height = parseMeasurementInput(draft.height);
    const weight = parseMeasurementInput(draft.weight);
    return { shoulders, hips, waist, height, weight };
  }, [draft]);

  const hasValidationError = Boolean(
    parsed.shoulders.error ||
      parsed.hips.error ||
      parsed.waist.error ||
      parsed.height.error ||
      parsed.weight.error,
  );

  const bodyTypeDescriptor = useMemo(
    () =>
      deriveBodyType({
        gender,
        shoulders: parsed.shoulders.value,
        hips: parsed.hips.value,
        waist: parsed.waist.value,
        height: parsed.height.value,
        weight: parsed.weight.value,
      }),
    [
      gender,
      parsed.shoulders.value,
      parsed.hips.value,
      parsed.waist.value,
      parsed.height.value,
      parsed.weight.value,
    ],
  );

  const bodyTypeLabel = formatBodyTypeLabel(bodyTypeDescriptor);

  const updateField = useCallback((key: keyof FieldDraft, text: string) => {
    // Allow digits and at most one decimal point while typing
    const cleaned = text.replace(/[^0-9.\-]/g, '');
    setDraft((prev) => ({ ...prev, [key]: cleaned }));
    setSaveFeedback(null);
  }, []);

  const handleSelectGender = useCallback((next: MeasurementGender) => {
    setGender(next);
    setSaveFeedback(null);
  }, []);

  const handleSave = useCallback(async () => {
    if (hasValidationError || saving) return;
    Keyboard.dismiss();
    setSaving(true);
    setSaveFeedback(null);
    const nextRecord: BodyMeasurementsRecord = {
      shoulders: parsed.shoulders.value,
      hips: parsed.hips.value,
      waist: parsed.waist.value,
      height: parsed.height.value,
      weight: parsed.weight.value,
      gender,
    };
    try {
      const saved = await saveBodyMeasurements(nextRecord, subjectId);
      onSaved?.(saved);
      setSaveFeedback('Saved');
    } catch (err) {
      console.warn('[bodyMeasurements] save failed:', err);
      setSaveFeedback('Saved locally');
    } finally {
      setSaving(false);
    }
  }, [hasValidationError, saving, parsed, gender, subjectId, onSaved]);

  return (
    <KeyboardAvoidingView
      style={styles.root}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
      testID="body-measurements-screen"
    >
      {/* Header */}
      <View style={styles.header}>
        <TouchableOpacity
          testID="body-measurements-back-btn"
          style={styles.backBtn}
          onPress={onBack}
          accessibilityRole="button"
          accessibilityLabel="Back to Settings"
          hitSlop={{ top: 8, right: 8, bottom: 8, left: 8 }}
        >
          <Image
            source={{ uri: ICON_CHEVRON_LEFT_INK }}
            style={styles.backIcon}
            contentFit="contain"
          />
        </TouchableOpacity>
        <Text style={styles.headerTitle}>Body measurements</Text>
        <View style={styles.headerSpacer} />
      </View>

      {loading ? (
        <View style={styles.loadingWrap}>
          <ActivityIndicator size="small" color={STUDIO.ink} />
        </View>
      ) : (
        <ScrollView
          contentContainerStyle={styles.scrollContent}
          showsVerticalScrollIndicator={false}
          keyboardShouldPersistTaps="handled"
        >
          {/* Derived Body Type Descriptor Chip */}
          <View
            testID="body-type-chip"
            style={[
              styles.descriptorCard,
              bodyTypeDescriptor && styles.descriptorCardActive,
            ]}
          >
            <View style={styles.descriptorRow}>
              <Text
                testID="body-type-value"
                style={[
                  styles.descriptorText,
                  bodyTypeDescriptor && styles.descriptorTextActive,
                ]}
              >
                Body type: {bodyTypeLabel}
              </Text>
              {gender && (
                <View style={styles.genderPill}>
                  <Text style={styles.genderPillText}>
                    {gender === 'female' ? 'FEMALE' : 'MALE'}
                  </Text>
                </View>
              )}
            </View>
            <Text style={styles.descriptorHint}>
              {bodyTypeDescriptor
                ? 'Derived from shoulders, hips, and waist proportions'
                : 'Enter shoulders, hips, waist, and gender to derive'}
            </Text>
          </View>

          {/* Body Type Section */}
          <View style={styles.sectionHeaderRow}>
            <Text style={styles.sectionLabel}>BODY TYPE</Text>
            <Text style={styles.sectionUnitHint}>INCHES (IN)</Text>
          </View>
          <View style={styles.cardGroup}>
            <MeasurementRow
              label="Shoulders"
              unit="in"
              placeholder="e.g. 38"
              value={draft.shoulders}
              error={parsed.shoulders.error}
              testID="input-shoulders"
              onChangeText={(t) => updateField('shoulders', t)}
            />
            <View style={styles.rowDivider} />
            <MeasurementRow
              label="Hips"
              unit="in"
              placeholder="e.g. 38"
              value={draft.hips}
              error={parsed.hips.error}
              testID="input-hips"
              onChangeText={(t) => updateField('hips', t)}
            />
            <View style={styles.rowDivider} />
            <MeasurementRow
              label="Waist"
              unit="in"
              placeholder="e.g. 26"
              value={draft.waist}
              error={parsed.waist.error}
              testID="input-waist"
              onChangeText={(t) => updateField('waist', t)}
            />
          </View>

          {/* Additional Profile Inputs: Gender, Height, Weight */}
          <View style={styles.sectionHeaderRow}>
            <Text style={styles.sectionLabel}>PROFILE</Text>
            <Text style={styles.sectionUnitHint}>IN / LB</Text>
          </View>

          {/* Gender Segmented Control */}
          <View style={styles.genderTrack} testID="gender-segmented-control">
            {(['female', 'male'] as MeasurementGender[]).map((option) => {
              const selected = gender === option;
              return (
                <TouchableOpacity
                  key={option}
                  testID={`gender-${option}-btn`}
                  style={[styles.genderTab, selected && styles.genderTabActive]}
                  onPress={() => handleSelectGender(option)}
                  activeOpacity={0.8}
                  accessibilityRole="button"
                  accessibilityState={{ selected }}
                  accessibilityLabel={option === 'female' ? 'Female' : 'Male'}
                >
                  <Text
                    style={[
                      styles.genderTabText,
                      selected && styles.genderTabTextActive,
                    ]}
                  >
                    {option === 'female' ? 'Female' : 'Male'}
                  </Text>
                </TouchableOpacity>
              );
            })}
          </View>

          <View style={styles.cardGroup}>
            <MeasurementRow
              label="Height"
              unit="in"
              placeholder="e.g. 66"
              value={draft.height}
              error={parsed.height.error}
              testID="input-height"
              onChangeText={(t) => updateField('height', t)}
            />
            <View style={styles.rowDivider} />
            <MeasurementRow
              label="Weight"
              unit="lb"
              placeholder="e.g. 140"
              value={draft.weight}
              error={parsed.weight.error}
              testID="input-weight"
              onChangeText={(t) => updateField('weight', t)}
            />
          </View>

          {/* Save CTA */}
          <TouchableOpacity
            testID="body-measurements-save-btn"
            style={[
              styles.saveBtn,
              (hasValidationError || saving) && styles.saveBtnDisabled,
            ]}
            onPress={() => void handleSave()}
            disabled={hasValidationError || saving}
            activeOpacity={0.85}
            accessibilityRole="button"
            accessibilityLabel="Save measurements"
            accessibilityState={{ disabled: hasValidationError || saving }}
          >
            {saving ? (
              <ActivityIndicator size="small" color={STUDIO.ctaText} />
            ) : (
              <Text
                style={[
                  styles.saveBtnText,
                  hasValidationError && styles.saveBtnTextDisabled,
                ]}
              >
                {saveFeedback ? `${saveFeedback} ✓` : 'Save measurements'}
              </Text>
            )}
          </TouchableOpacity>

          <Text style={styles.markerText} testID="body-measurements-marker">
            {BODY_MEASUREMENTS_MARKER}
          </Text>
        </ScrollView>
      )}
    </KeyboardAvoidingView>
  );
}

interface MeasurementRowProps {
  label: string;
  unit: string;
  placeholder: string;
  value: string;
  error: string | null;
  testID: string;
  onChangeText: (text: string) => void;
}

function MeasurementRow({
  label,
  unit,
  placeholder,
  value,
  error,
  testID,
  onChangeText,
}: MeasurementRowProps) {
  return (
    <View style={styles.inputRowWrap}>
      <View style={styles.inputRow}>
        <Text style={styles.inputLabel}>{label}</Text>
        <View style={styles.inputRight}>
          <TextInput
            testID={testID}
            style={[styles.textInput, error && styles.textInputError]}
            value={value}
            onChangeText={onChangeText}
            placeholder={placeholder}
            placeholderTextColor={STUDIO.inkMuted}
            keyboardType="decimal-pad"
            returnKeyType="done"
            accessibilityLabel={label}
            maxLength={7}
          />
          <Text style={styles.unitLabel}>{unit}</Text>
        </View>
      </View>
      {error && (
        <Text style={styles.errorText} testID={`${testID}-error`}>
          {error}
        </Text>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: STUDIO.bg,
    paddingTop: 58,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.md,
  },
  backBtn: {
    width: 38,
    height: 38,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    alignItems: 'center',
    justifyContent: 'center',
  },
  backIcon: {
    width: 18,
    height: 18,
  },
  headerTitle: {
    fontSize: 20,
    fontWeight: '700',
    letterSpacing: -0.5,
    color: STUDIO.ink,
  },
  headerSpacer: {
    width: 38,
  },
  loadingWrap: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  scrollContent: {
    paddingHorizontal: SPACING.page,
    paddingBottom: SPACING.xl,
  },
  descriptorCard: {
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    paddingHorizontal: SPACING.md,
    paddingVertical: 14,
    marginBottom: SPACING.xs,
    gap: 4,
  },
  descriptorCardActive: {
    backgroundColor: STUDIO.accentSoft,
    borderColor: STUDIO.accentBorder,
  },
  descriptorRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: SPACING.sm,
  },
  descriptorText: {
    fontSize: 16,
    fontWeight: '700',
    letterSpacing: -0.3,
    color: STUDIO.inkSecondary,
  },
  descriptorTextActive: {
    color: STUDIO.ink,
  },
  descriptorHint: {
    fontSize: 12,
    color: STUDIO.inkSecondary,
  },
  genderPill: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  genderPillText: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '700',
    letterSpacing: 0.7,
    color: STUDIO.ink,
  },
  sectionHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: SPACING.md,
    marginBottom: SPACING.xs,
    paddingHorizontal: SPACING.xxs,
  },
  sectionLabel: {
    ...MONO_TEXT,
    fontSize: 11,
    fontWeight: '700',
    letterSpacing: 1.0,
    color: STUDIO.inkMuted,
  },
  sectionUnitHint: {
    ...MONO_TEXT,
    fontSize: 10,
    fontWeight: '600',
    letterSpacing: 0.7,
    color: STUDIO.inkMuted,
  },
  cardGroup: {
    backgroundColor: STUDIO.surface,
    borderRadius: RADIUS.card,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    overflow: 'hidden',
  },
  inputRowWrap: {
    paddingHorizontal: SPACING.md,
    paddingVertical: 11,
  },
  inputRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: SPACING.md,
  },
  inputLabel: {
    fontSize: 15,
    fontWeight: '600',
    letterSpacing: -0.2,
    color: STUDIO.ink,
  },
  inputRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  textInput: {
    ...MONO_TEXT,
    minWidth: 88,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: RADIUS.sm,
    backgroundColor: STUDIO.backdropPlasterLight,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    fontSize: 15,
    fontWeight: '600',
    color: STUDIO.ink,
    textAlign: 'right',
  },
  textInputError: {
    borderColor: STUDIO.danger,
    backgroundColor: STUDIO.dangerBg,
  },
  unitLabel: {
    ...MONO_TEXT,
    width: 22,
    fontSize: 12,
    fontWeight: '600',
    color: STUDIO.inkMuted,
  },
  errorText: {
    fontSize: 11.5,
    color: STUDIO.danger,
    marginTop: 4,
    textAlign: 'right',
  },
  rowDivider: {
    height: 1,
    backgroundColor: STUDIO.borderHairline,
    marginLeft: SPACING.md,
  },
  genderTrack: {
    flexDirection: 'row',
    gap: SPACING.xs,
    padding: 4,
    marginBottom: SPACING.sm,
    backgroundColor: STUDIO.surfaceSubtle,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  genderTab: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: RADIUS.pill,
    alignItems: 'center',
    justifyContent: 'center',
  },
  genderTabActive: {
    backgroundColor: STUDIO.surface,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
  },
  genderTabText: {
    fontSize: 14,
    fontWeight: '600',
    color: STUDIO.inkSecondary,
    letterSpacing: 0.2,
  },
  genderTabTextActive: {
    color: STUDIO.ink,
    fontWeight: '700',
  },
  saveBtn: {
    marginTop: SPACING.lg,
    paddingVertical: 14,
    borderRadius: RADIUS.pill,
    backgroundColor: STUDIO.ctaBg,
    borderWidth: 1,
    borderColor: STUDIO.ctaBorder,
    alignItems: 'center',
    justifyContent: 'center',
  },
  saveBtnDisabled: {
    backgroundColor: STUDIO.ctaDisabledBg,
    borderColor: STUDIO.borderHairline,
  },
  saveBtnText: {
    fontSize: 15,
    fontWeight: '700',
    color: STUDIO.ctaText,
  },
  saveBtnTextDisabled: {
    color: STUDIO.ctaDisabledText,
  },
  markerText: {
    ...MONO_TEXT,
    fontSize: 10,
    color: STUDIO.inkMuted,
    textAlign: 'center',
    marginTop: SPACING.md,
  },
});

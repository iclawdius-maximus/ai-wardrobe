import React from 'react';
import { StyleSheet, TouchableOpacity, View } from 'react-native';
import { RADIUS, STUDIO } from '../theme';
import type { OnboardingStageIndex } from '../types';

interface StageDotsProps {
  currentStage: OnboardingStageIndex;
  maxUnlockedStage: OnboardingStageIndex;
  onSelectStage?: (index: OnboardingStageIndex) => void;
  /** Frosted plaster capsule sits cleanly over both dark viewfinders (S1/S3) and light stages. */
  overCamera?: boolean;
}

const STAGES: OnboardingStageIndex[] = [0, 1, 2, 3, 4];

/**
 * Top-center 5-stage progress indicator (Monolith Studio):
 * - Completed: 7×7pt solid ink circle
 * - Active: 22×7pt elongated Safety Lime pill (#C8FF2E) with subtle stroke
 * - Locked/Upcoming: 7×7pt hollow circle
 */
export function StageDots({
  currentStage,
  maxUnlockedStage,
  onSelectStage,
  overCamera = false,
}: StageDotsProps) {
  return (
    <View
      style={[styles.row, overCamera ? styles.rowOverCamera : styles.rowOnPlaster]}
      accessibilityRole="progressbar"
      accessibilityValue={{ min: 1, max: 5, now: currentStage + 1 }}
    >
      {STAGES.map((idx) => {
        const isComplete = idx < currentStage;
        const isCurrent = idx === currentStage;
        const isLocked = idx > maxUnlockedStage;

        const dot = (
          <View
            style={[
              styles.dotBase,
              isComplete && styles.dotComplete,
              isCurrent && styles.dotCurrent,
              !isComplete && !isCurrent && styles.dotLocked,
            ]}
          />
        );

        if (!onSelectStage || isLocked || isCurrent) {
          return (
            <View key={idx} style={styles.hit}>
              {dot}
            </View>
          );
        }

        return (
          <TouchableOpacity
            key={idx}
            style={styles.hit}
            onPress={() => onSelectStage(idx)}
            accessibilityLabel={`Go to step ${idx + 1}`}
          >
            {dot}
          </TouchableOpacity>
        );
      })}
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 5,
    paddingHorizontal: 13,
    paddingVertical: 7,
    borderRadius: RADIUS.pill,
    borderWidth: 1,
    borderColor: STUDIO.borderHairline,
    shadowColor: STUDIO.shadowColor,
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.06,
    shadowRadius: 8,
    elevation: 2,
  },
  rowOverCamera: {
    backgroundColor: STUDIO.cameraGlassBg,
  },
  rowOnPlaster: {
    backgroundColor: STUDIO.surface,
  },
  hit: {
    padding: 2,
  },
  dotBase: {
    width: 7,
    height: 7,
    borderRadius: RADIUS.pill,
    borderWidth: 1.5,
  },
  dotComplete: {
    backgroundColor: STUDIO.ink,
    borderColor: STUDIO.ink,
  },
  dotCurrent: {
    width: 22,
    height: 7,
    borderWidth: 1,
    backgroundColor: STUDIO.accentLime,
    borderColor: STUDIO.accentStroke,
  },
  dotLocked: {
    borderColor: STUDIO.inkMuted,
    backgroundColor: 'transparent',
    opacity: 0.65,
  },
});

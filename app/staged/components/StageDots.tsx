import React from 'react';
import { StyleSheet, TouchableOpacity, View } from 'react-native';
import { STUDIO } from '../theme';
import type { OnboardingStageIndex } from '../types';

interface StageDotsProps {
  currentStage: OnboardingStageIndex;
  maxUnlockedStage: OnboardingStageIndex;
  onSelectStage?: (index: OnboardingStageIndex) => void;
  /** Light variant sits cleanly over dark camera viewfinders (S1/S3). */
  overCamera?: boolean;
}

const STAGES: OnboardingStageIndex[] = [0, 1, 2, 3, 4];

/**
 * Top-center 5-stage progress indicator: `●○○○○`
 * Filled = complete, Ring = current, Hollow = locked (plan v1 Global Design Rules).
 */
export function StageDots({
  currentStage,
  maxUnlockedStage,
  onSelectStage,
  overCamera = false,
}: StageDotsProps) {
  const activeColor = overCamera ? '#FFFFFF' : STUDIO.ink;
  const mutedBorder = overCamera ? 'rgba(255,255,255,0.45)' : STUDIO.inkMuted;

  return (
    <View
      style={[styles.row, overCamera && styles.rowOverCamera]}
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
              isComplete && { backgroundColor: activeColor, borderColor: activeColor },
              isCurrent && [
                styles.dotCurrent,
                {
                  borderColor: activeColor,
                  backgroundColor: overCamera ? 'rgba(255,255,255,0.22)' : STUDIO.bg,
                },
              ],
              !isComplete && !isCurrent && {
                borderColor: mutedBorder,
                backgroundColor: 'transparent',
              },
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
    gap: 8,
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 999,
  },
  rowOverCamera: {
    backgroundColor: 'rgba(21, 25, 32, 0.38)',
  },
  hit: {
    padding: 3,
  },
  dotBase: {
    width: 9,
    height: 9,
    borderRadius: 999,
    borderWidth: 1.5,
  },
  dotCurrent: {
    width: 11,
    height: 11,
    borderWidth: 2.2,
  },
});

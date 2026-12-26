import React from 'react';
import { act, fireEvent, render, within } from '@testing-library/react-native';
import {
  BODY_MEASUREMENTS_MARKER,
  BodyMeasurementsScreen,
} from '../../app/staged/screens/BodyMeasurementsScreen';
import { UserSettingsScreen } from '../../app/staged/screens/UserSettingsScreen';
import {
  EMPTY_BODY_MEASUREMENTS,
  loadBodyMeasurements,
  saveBodyMeasurements,
} from '../../app/staged/services/bodyMeasurements';

jest.mock('../../app/staged/services/bodyMeasurements', () => {
  const actual = jest.requireActual('../../app/staged/services/bodyMeasurements');
  return {
    ...actual,
    loadBodyMeasurements: jest.fn(),
    saveBodyMeasurements: jest.fn(),
  };
});

const mockLoad = loadBodyMeasurements as jest.MockedFunction<
  typeof loadBodyMeasurements
>;
const mockSave = saveBodyMeasurements as jest.MockedFunction<
  typeof saveBodyMeasurements
>;

beforeEach(() => {
  jest.clearAllMocks();
  mockLoad.mockResolvedValue({ ...EMPTY_BODY_MEASUREMENTS });
  mockSave.mockImplementation(async (rec) => rec);
});

describe('BodyMeasurementsScreen & Settings row', () => {
  it('renders Body measurements row in UserSettingsScreen and fires callback', async () => {
    const onOpenBodyMeasurements = jest.fn();
    const screen = await render(
      <UserSettingsScreen
        onBack={jest.fn()}
        onAvatarUpload={jest.fn()}
        onOpenGarmentQueue={jest.fn()}
        onOpenBodyMeasurements={onOpenBodyMeasurements}
        bodyMeasurementsLabel="Female · Hourglass"
      />,
    );
    const row = screen.getByTestId('settings-body-measurements-row');
    expect(within(row).getByText('Body measurements')).toBeTruthy();
    expect(within(row).getByText('Female · Hourglass')).toBeTruthy();
    await fireEvent.press(row);
    expect(onOpenBodyMeasurements).toHaveBeenCalledTimes(1);
  });

  it('shows "Body type: —" when empty and dynamically updates for female hourglass, female pear, and male trapezoid', async () => {
    const onBack = jest.fn();
    const onSaved = jest.fn();
    const screen = await render(
      <BodyMeasurementsScreen
        onBack={onBack}
        subjectId="subj_test"
        onSaved={onSaved}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    expect(screen.getByTestId('body-measurements-screen')).toBeTruthy();
    expect(screen.getByTestId('body-measurements-marker').props.children).toBe(
      BODY_MEASUREMENTS_MARKER,
    );
    expect(screen.getByText('Body type: —')).toBeTruthy();

    // (a) Female hourglass
    await fireEvent.press(screen.getByTestId('gender-female-btn'));
    await fireEvent.changeText(screen.getByTestId('input-shoulders'), '38');
    await fireEvent.changeText(screen.getByTestId('input-hips'), '38');
    await fireEvent.changeText(screen.getByTestId('input-waist'), '26');
    await fireEvent.changeText(screen.getByTestId('input-height'), '65');
    await fireEvent.changeText(screen.getByTestId('input-weight'), '130');
    expect(screen.getByText('Body type: Hourglass')).toBeTruthy();

    // (b) Female pear
    await fireEvent.changeText(screen.getByTestId('input-shoulders'), '35');
    await fireEvent.changeText(screen.getByTestId('input-hips'), '41');
    await fireEvent.changeText(screen.getByTestId('input-waist'), '28');
    expect(screen.getByText('Body type: Pear')).toBeTruthy();

    // (c) Male trapezoid
    await fireEvent.press(screen.getByTestId('gender-male-btn'));
    await fireEvent.changeText(screen.getByTestId('input-shoulders'), '45');
    await fireEvent.changeText(screen.getByTestId('input-hips'), '40');
    await fireEvent.changeText(screen.getByTestId('input-waist'), '36');
    await fireEvent.changeText(screen.getByTestId('input-height'), '71');
    await fireEvent.changeText(screen.getByTestId('input-weight'), '185');
    expect(screen.getByText('Body type: Trapezoid')).toBeTruthy();

    // Save persists all 6 fields
    await act(async () => {
      fireEvent.press(screen.getByTestId('body-measurements-save-btn'));
      await Promise.resolve();
    });
    expect(mockSave).toHaveBeenCalledWith(
      {
        shoulders: 45,
        hips: 40,
        waist: 36,
        height: 71,
        weight: 185,
        gender: 'male',
      },
      'subj_test',
    );
    expect(onSaved).toHaveBeenLastCalledWith({
      shoulders: 45,
      hips: 40,
      waist: 36,
      height: 71,
      weight: 185,
      gender: 'male',
    });

    // Back button returns to Settings
    await fireEvent.press(screen.getByTestId('body-measurements-back-btn'));
    expect(onBack).toHaveBeenCalledTimes(1);
  });

  it('validates positive numeric input and disables save on 0 or negative values', async () => {
    const screen = await render(
      <BodyMeasurementsScreen onBack={jest.fn()} subjectId="subj_test" />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    await fireEvent.changeText(screen.getByTestId('input-waist'), '0');
    expect(screen.getByTestId('input-waist-error')).toBeTruthy();
    expect(
      screen.getByTestId('body-measurements-save-btn').props.accessibilityState,
    ).toEqual({ disabled: true });
  });
});

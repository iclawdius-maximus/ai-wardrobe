import React from 'react';
import BodyScanScreen from '../BodyScanScreen';
import { supabase } from '../../../lib/supabase';

const TestRenderer = require('react-test-renderer');
const { act } = TestRenderer;

const mockNavigate = jest.fn();

jest.mock('../../../lib/supabase', () => ({
  supabase: {
    from: jest.fn(),
    storage: {
      from: jest.fn(),
    },
  },
}));

const mockSession = { user: { id: 'user-1' } };

jest.mock('../../../lib/authContext', () => ({
  useAuth: () => ({
    session: mockSession,
  }),
}));

jest.mock('@react-navigation/native', () => ({
  useNavigation: () => ({
    navigate: mockNavigate,
  }),
}));

jest.mock('expo-camera', () => ({
  CameraView: 'CameraView',
  useCameraPermissions: () => [{ granted: true }, jest.fn()],
}));

jest.mock('expo-file-system/legacy', () => ({
  readAsStringAsync: jest.fn(),
  EncodingType: { Base64: 'base64' },
}));

describe('BodyScanScreen escape hatch', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('detects an existing valid body photo on file and offers "Keep Existing Photo" to skip re-capture', async () => {
    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          single: async () => ({
            data: {
              model_photo_url: 'https://cdn.example.com/user-1/model-photo.jpg',
              body_scan_photos: [],
              body_scan_status: 'complete',
            },
            error: null,
          }),
        }),
      }),
    });

    let renderer: any;
    await act(async () => {
      renderer = TestRenderer.create(<BodyScanScreen />);
    });

    const keepBtn = renderer.root.findByProps({ testID: 'keep-existing-photo-btn' });
    expect(keepBtn).toBeTruthy();

    await act(async () => {
      keepBtn.props.onPress();
    });

    expect(mockNavigate).toHaveBeenCalledWith('MainTabs');

    await act(async () => {
      renderer.unmount();
    });
  });

  it('also detects an existing image in body_scan_photos when model_photo_url is null', async () => {
    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          single: async () => ({
            data: {
              model_photo_url: null,
              body_scan_photos: ['https://cdn.example.com/user-1/body-front.jpg'],
              body_scan_status: 'not_started',
            },
            error: null,
          }),
        }),
      }),
    });

    let renderer: any;
    await act(async () => {
      renderer = TestRenderer.create(<BodyScanScreen />);
    });

    const card = renderer.root.findByProps({ testID: 'existing-body-photo-card' });
    expect(card).toBeTruthy();

    await act(async () => {
      renderer.unmount();
    });
  });

  it('does not show the Keep Existing Photo card when no valid body photo or completed scan exists', async () => {
    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          single: async () => ({
            data: {
              model_photo_url: null,
              body_scan_photos: [],
              body_scan_status: 'not_started',
            },
            error: null,
          }),
        }),
      }),
    });

    let renderer: any;
    await act(async () => {
      renderer = TestRenderer.create(<BodyScanScreen />);
    });

    expect(renderer.root.findAllByProps({ testID: 'keep-existing-photo-btn' })).toHaveLength(0);

    await act(async () => {
      renderer.unmount();
    });
  });
});

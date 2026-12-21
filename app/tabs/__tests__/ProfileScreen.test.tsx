import React from 'react';
import { Alert } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as ImageManipulator from 'expo-image-manipulator';
import * as FileSystem from 'expo-file-system/legacy';
import ProfileScreen from '../ProfileScreen';
import { supabase } from '../../../lib/supabase';

const TestRenderer = require('react-test-renderer');
const { act } = TestRenderer;

jest.mock('../../../lib/supabase', () => ({
  supabase: {
    from: jest.fn(),
    storage: {
      from: jest.fn(),
    },
  },
}));

jest.mock('../../../lib/avatar/AvatarService', () => ({
  processAvatarTwin: jest.fn().mockResolvedValue({
    preview_uri: 'https://cdn.example.com/processed/twin.png',
  }),
}));

const mockSession = { user: { id: 'user-1' } };

jest.mock('../../../lib/authContext', () => ({
  useAuth: () => ({
    session: mockSession,
  }),
}));

jest.mock('expo-image-picker', () => ({
  requestCameraPermissionsAsync: jest.fn().mockResolvedValue({ status: 'granted' }),
  requestMediaLibraryPermissionsAsync: jest.fn().mockResolvedValue({ status: 'granted' }),
  launchCameraAsync: jest.fn(),
  launchImageLibraryAsync: jest.fn(),
}));

jest.mock('expo-file-system/legacy', () => ({
  readAsStringAsync: jest.fn().mockResolvedValue('AAAA'),
  EncodingType: { Base64: 'base64' },
}));

jest.mock('expo-updates', () => ({
  runtimeVersion: '1.0.0',
  updateId: null,
  channel: 'preview',
}));

describe('ProfileScreen', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(Alert, 'alert').mockImplementation(() => {});
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('preserves portrait aspect ratio on gallery upload instead of squashing to 1024x1024', async () => {
    const updateMock = jest.fn().mockReturnValue({
      eq: jest.fn().mockResolvedValue({ error: null }),
    });

    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          single: async () => ({
            data: { model_photo_url: null, body_scan_photos: [], body_scan_status: 'not_started' },
            error: null,
          }),
        }),
      }),
      update: updateMock,
    });

    (supabase.storage.from as jest.Mock).mockReturnValue({
      upload: jest.fn().mockResolvedValue({ error: null }),
      getPublicUrl: jest.fn().mockReturnValue({
        data: { publicUrl: 'https://cdn.example.com/user-1/model-photo.jpg' },
      }),
    });

    (ImagePicker.launchImageLibraryAsync as jest.Mock).mockResolvedValueOnce({
      canceled: false,
      assets: [
        {
          uri: 'file:///gallery/full-body.jpg',
          width: 3024,
          height: 4032,
        },
      ],
    });

    let renderer: any;
    await act(async () => {
      renderer = TestRenderer.create(<ProfileScreen />);
    });

    const chooseBtn = renderer.root.findByProps({ testID: 'choose-photo-btn' });
    expect(chooseBtn).toBeTruthy();

    await act(async () => {
      await chooseBtn.props.onPress();
    });

    expect(ImagePicker.launchImageLibraryAsync).toHaveBeenCalledWith(
      expect.objectContaining({
        mediaTypes: ['images'],
        allowsEditing: false,
      })
    );

    // Must resize along a single axis (height: 1280), NOT { width: 1024, height: 1024 }
    expect(ImageManipulator.manipulateAsync).toHaveBeenCalledWith(
      'file:///gallery/full-body.jpg',
      [{ resize: { height: 1280 } }],
      expect.objectContaining({ format: ImageManipulator.SaveFormat.JPEG })
    );

    expect(FileSystem.readAsStringAsync).toHaveBeenCalled();
    expect(updateMock).toHaveBeenCalledWith({
      model_photo_url: 'https://cdn.example.com/processed/twin.png',
      body_scan_photos: [expect.stringMatching(
        /^https:\/\/cdn\.example\.com\/user-1\/model-photo\.jpg\?v=\d+$/
      )],
      body_scan_status: 'complete',
      body_scan_updated_at: expect.any(String),
    });

    await act(async () => {
      renderer.unmount();
    });
  });

  it('preserves existing valid body photo and shows Retry + Keep Existing Photo when a new upload fails', async () => {
    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          single: async () => ({
            data: {
              model_photo_url: 'https://cdn.example.com/user-1/existing-model.jpg',
              body_scan_photos: [],
              body_scan_status: 'complete',
            },
            error: null,
          }),
        }),
      }),
    });

    (supabase.storage.from as jest.Mock).mockReturnValue({
      upload: jest.fn().mockResolvedValue({
        error: new Error('Network request failed'),
      }),
    });

    (ImagePicker.launchImageLibraryAsync as jest.Mock).mockResolvedValueOnce({
      canceled: false,
      assets: [
        {
          uri: 'file:///gallery/new-photo.jpg',
          width: 1200,
          height: 1600,
        },
      ],
    });

    let renderer: any;
    await act(async () => {
      renderer = TestRenderer.create(<ProfileScreen />);
    });

    const chooseBtn = renderer.root.findByProps({ testID: 'choose-photo-btn' });
    await act(async () => {
      await chooseBtn.props.onPress();
    });

    const banner = renderer.root.findByProps({ testID: 'upload-error-banner' });
    expect(banner).toBeTruthy();

    const bannerTexts = banner.findAllByType('Text').map((n: any) => n.props.children);
    expect(bannerTexts).toContain('Connection Hiccup');
    expect(bannerTexts).toContain('Try Again');
    expect(bannerTexts).toContain('Keep Existing Photo');

    await act(async () => {
      renderer.unmount();
    });
  });
});

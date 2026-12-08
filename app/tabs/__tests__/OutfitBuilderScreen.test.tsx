import React from 'react';
import { Alert, Image, TouchableOpacity } from 'react-native';
import OutfitBuilderScreen from '../OutfitBuilderScreen';
import { supabase } from '../../../lib/supabase';

const TestRenderer = require('react-test-renderer');
const { act } = TestRenderer;

const mockNavigate = jest.fn();

jest.mock('../../../lib/supabase', () => ({
  supabase: {
    from: jest.fn(),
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

describe('OutfitBuilderScreen', () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    jest.spyOn(Alert, 'alert').mockImplementation(() => {});

    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          order: async () => ({
            data: [
              {
                id: 'g-top',
                user_id: 'user-1',
                image_url: 'https://cdn.example.com/top.jpg',
                segmented_url: null,
                segmentation_status: 'complete',
                brand: null,
                nickname: 'White Tee',
                type: 'top',
                color: 'white',
                fabric: null,
                created_at: '2026-01-01T00:00:00Z',
              },
              {
                id: 'g-bottom',
                user_id: 'user-1',
                image_url: 'https://cdn.example.com/jeans.jpg',
                segmented_url: null,
                segmentation_status: 'complete',
                brand: null,
                nickname: 'Blue Jeans',
                type: 'bottom',
                color: 'blue',
                fabric: null,
                created_at: '2026-01-01T00:00:00Z',
              },
              {
                id: 'g-shoes',
                user_id: 'user-1',
                image_url: 'https://cdn.example.com/shoes.jpg',
                segmented_url: 'https://cdn.example.com/shoes-seg.png',
                segmentation_status: 'complete',
                brand: 'Nike',
                nickname: 'Running Shoe',
                type: 'shoes',
                color: 'white',
                fabric: null,
                created_at: '2026-01-01T00:00:00Z',
              },
            ],
            error: null,
          }),
        }),
      }),
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('allows selecting top + bottom + shoes (3 garments) and renders shoe thumbnails with resizeMode="contain"', async () => {
    let renderer: any;

    await act(async () => {
      renderer = TestRenderer.create(<OutfitBuilderScreen />);
    });

    // Verify shoe thumbnail uses segmented_url and resizeMode="contain"
    const images = renderer.root.findAllByType(Image);
    const shoeImage = images.find(
      (img: any) => img.props.source?.uri === 'https://cdn.example.com/shoes-seg.png'
    );
    expect(shoeImage).toBeDefined();
    expect(shoeImage.props.resizeMode).toBe('contain');

    // Select all 3 garments (top, bottom, shoes) then press Render Outfit
    const touchables = renderer.root.findAllByType(TouchableOpacity);
    expect(touchables.length).toBe(4); // 3 garments + Render Outfit button

    await act(async () => {
      touchables[0].props.onPress();
      touchables[1].props.onPress();
      touchables[2].props.onPress();
    });

    await act(async () => {
      touchables[3].props.onPress();
    });

    expect(Alert.alert).not.toHaveBeenCalled();
    expect(mockNavigate).toHaveBeenCalledWith('RenderResult', {
      garment_ids: ['g-top', 'g-bottom', 'g-shoes'],
      user_id: 'user-1',
    });

    await act(async () => {
      renderer.unmount();
    });
  });
});

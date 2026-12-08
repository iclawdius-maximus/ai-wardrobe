import React from 'react';
import WardrobeScreen from '../WardrobeScreen';
import { supabase } from '../../../lib/supabase';

// react-test-renderer is bundled with jest-expo without @types/react-test-renderer
const TestRenderer = require('react-test-renderer');
const { act } = TestRenderer;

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
    navigate: jest.fn(),
  }),
}));

describe('WardrobeScreen', () => {
  beforeEach(() => {
    (supabase.from as jest.Mock).mockReturnValue({
      select: () => ({
        eq: () => ({
          order: async () => ({
            data: [
              {
                id: 'shoe-1',
                user_id: 'user-1',
                image_url: 'https://cdn.example.com/shoe-wide.jpg',
                segmented_url: 'https://cdn.example.com/shoe-wide-seg.png',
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
    jest.resetAllMocks();
  });

  it('renders shoe thumbnails with contentFit="contain" so the full shoe is visible without cropping', async () => {
    const navigation = { navigate: jest.fn() };
    let renderer: any;

    await act(async () => {
      renderer = TestRenderer.create(<WardrobeScreen navigation={navigation} />);
    });

    const imageNode = renderer.root.findByType('Image');
    expect(imageNode.props.source).toEqual({
      uri: 'https://cdn.example.com/shoe-wide-seg.png',
    });
    expect(imageNode.props.contentFit).toBe('contain');
    expect(imageNode.props.contentPosition).toBe('center');

    await act(async () => {
      renderer.unmount();
    });
  });
});

import { RenderPipeline, MAX_GARMENTS_PER_RENDER } from '../RenderPipeline';
import { FashnService } from '../FashnService';
import { supabase } from '../../supabase';
import { Garment } from '../../database.types';

jest.mock('../../supabase', () => ({
  supabase: {
    from: jest.fn(),
  },
}));

describe('RenderPipeline', () => {
  const originalApiKey = process.env.EXPO_PUBLIC_FASHN_API_KEY;
  let runTryOnSpy: jest.SpyInstance;
  let runTryOnMaxSpy: jest.SpyInstance;

  const mockGarments: Record<string, Garment> = {
    'g-top': {
      id: 'g-top',
      user_id: 'user-1',
      image_url: 'https://cdn.example.com/top.jpg',
      segmented_url: 'https://cdn.example.com/top-seg.png',
      segmentation_status: 'complete',
      brand: null,
      nickname: 'White Tee',
      type: 'top',
      color: 'white',
      fabric: null,
      created_at: '2026-01-01T00:00:00Z',
    },
    'g-bottom': {
      id: 'g-bottom',
      user_id: 'user-1',
      image_url: 'https://cdn.example.com/jeans.jpg',
      segmented_url: null,
      segmentation_status: 'not_started',
      brand: null,
      nickname: 'Blue Jeans',
      type: 'bottom',
      color: 'blue',
      fabric: null,
      created_at: '2026-01-01T00:00:00Z',
    },
    'g-outerwear': {
      id: 'g-outerwear',
      user_id: 'user-1',
      image_url: 'https://cdn.example.com/jacket.jpg',
      segmented_url: null,
      segmentation_status: 'not_started',
      brand: null,
      nickname: 'Denim Jacket',
      type: 'outerwear',
      color: 'blue',
      fabric: null,
      created_at: '2026-01-01T00:00:00Z',
    },
    'g-shoes': {
      id: 'g-shoes',
      user_id: 'user-1',
      image_url: 'https://cdn.example.com/sneakers.jpg',
      segmented_url: 'https://cdn.example.com/sneakers-seg.png',
      segmentation_status: 'complete',
      brand: 'Nike',
      nickname: 'Air Max',
      type: 'shoes',
      color: 'white',
      fabric: null,
      created_at: '2026-01-01T00:00:00Z',
    },
    'g-accessory': {
      id: 'g-accessory',
      user_id: 'user-1',
      image_url: 'https://cdn.example.com/cap.jpg',
      segmented_url: null,
      segmentation_status: 'not_started',
      brand: null,
      nickname: 'Baseball Cap',
      type: 'accessory',
      color: 'black',
      fabric: null,
      created_at: '2026-01-01T00:00:00Z',
    },
  };

  beforeEach(() => {
    process.env.EXPO_PUBLIC_FASHN_API_KEY = 'test-fashn-key';

    (supabase.from as jest.Mock).mockImplementation((table: string) => {
      if (table === 'render_cache') {
        return {
          select: () => ({
            eq: () => ({
              gt: () => ({
                single: async () => ({ data: null, error: { message: 'not found' } }),
              }),
            }),
          }),
          upsert: async () => ({ error: null }),
        };
      }
      if (table === 'garments') {
        return {
          select: () => ({
            eq: (_col: string, id: string) => ({
              single: async () => ({ data: mockGarments[id] || null, error: null }),
            }),
          }),
        };
      }
      if (table === 'profiles') {
        return {
          select: () => ({
            eq: () => ({
              single: async () => ({
                data: { model_photo_url: 'https://cdn.example.com/model.jpg' },
                error: null,
              }),
            }),
          }),
        };
      }
      throw new Error(`Unexpected table: ${table}`);
    });

    let step = 0;
    runTryOnSpy = jest
      .spyOn(FashnService.prototype, 'runTryOn')
      .mockImplementation(async (input) => {
        step += 1;
        return `https://cdn.fashn.ai/step-${step}-v16-${input.category}.png`;
      });

    runTryOnMaxSpy = jest
      .spyOn(FashnService.prototype, 'runTryOnMax')
      .mockImplementation(async () => {
        step += 1;
        return `https://cdn.fashn.ai/step-${step}-max.png`;
      });
  });

  afterEach(() => {
    process.env.EXPO_PUBLIC_FASHN_API_KEY = originalApiKey;
    jest.restoreAllMocks();
  });

  it('supports up to 6 garments per render (not capped at 2)', () => {
    expect(MAX_GARMENTS_PER_RENDER).toBe(6);
  });

  it('renders full multi-layer outfit (top + bottom + outerwear + shoes + accessory) in layer order and routes shoes/accessories to tryon-max', async () => {
    const pipeline = new RenderPipeline();
    const callOrder: string[] = [];

    runTryOnSpy.mockImplementation(async (input) => {
      callOrder.push(`v1.6:${input.category}:${input.garment_image}<-${input.model_image}`);
      return `https://cdn.fashn.ai/after-${callOrder.length}.png`;
    });

    runTryOnMaxSpy.mockImplementation(async (input) => {
      callOrder.push(`max:${input.product_image}<-${input.model_image}`);
      return `https://cdn.fashn.ai/after-${callOrder.length}.png`;
    });

    // Pass garments in OutfitBuilder order (top, bottom, outerwear, shoes, accessory)
    const result = await pipeline.renderOutfit({
      user_id: 'user-1',
      pose: 'front',
      garment_ids: ['g-top', 'g-bottom', 'g-outerwear', 'g-shoes', 'g-accessory'],
    });

    expect(runTryOnSpy).toHaveBeenCalledTimes(3);
    expect(runTryOnMaxSpy).toHaveBeenCalledTimes(2);

    // Exact sequential layer order: bottom -> top -> outerwear -> shoes -> accessory
    expect(callOrder).toEqual([
      'v1.6:bottoms:https://cdn.example.com/jeans.jpg<-https://cdn.example.com/model.jpg',
      'v1.6:tops:https://cdn.example.com/top-seg.png<-https://cdn.fashn.ai/after-1.png',
      'v1.6:tops:https://cdn.example.com/jacket.jpg<-https://cdn.fashn.ai/after-2.png',
      'max:https://cdn.example.com/sneakers-seg.png<-https://cdn.fashn.ai/after-3.png',
      'max:https://cdn.example.com/cap.jpg<-https://cdn.fashn.ai/after-4.png',
    ]);

    expect(result.image_url).toBe('https://cdn.fashn.ai/after-5.png');
  });

  it('renders a standalone shoe selection via tryon-max with product_image', async () => {
    const pipeline = new RenderPipeline();

    const result = await pipeline.renderOutfit({
      user_id: 'user-1',
      pose: 'front',
      garment_ids: ['g-shoes'],
    });

    expect(runTryOnSpy).not.toHaveBeenCalled();
    expect(runTryOnMaxSpy).toHaveBeenCalledTimes(1);
    expect(runTryOnMaxSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        model_image: 'https://cdn.example.com/model.jpg',
        product_image: 'https://cdn.example.com/sneakers-seg.png',
        resolution: '1k',
        generation_mode: 'balanced',
        num_images: 1,
        output_format: 'png',
      }),
      expect.any(Function)
    );
    expect(result.image_url).toBe('https://cdn.fashn.ai/step-1-max.png');
  });
});

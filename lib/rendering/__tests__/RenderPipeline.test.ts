import {
  ENGINE_RENDER_NOT_WIRED_CODE,
  EngineRenderNotWiredError,
  MAX_GARMENTS_PER_RENDER,
  RenderPipeline,
} from '../RenderPipeline';
import { RenderStatus } from '../types';
import { supabase } from '../../supabase';

jest.mock('../../supabase', () => ({
  supabase: {
    from: jest.fn(),
  },
}));

describe('RenderPipeline', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    global.fetch = jest.fn();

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
      throw new Error(`Unexpected table: ${table}`);
    });
  });

  afterEach(() => {
    global.fetch = originalFetch;
    jest.restoreAllMocks();
  });

  it('supports up to 6 garments per render (not capped at 2)', () => {
    expect(MAX_GARMENTS_PER_RENDER).toBe(6);
  });

  it('fails fast with ENGINE_RENDER_NOT_WIRED and never makes paid API calls', async () => {
    const pipeline = new RenderPipeline();
    const progressEvents: Array<{ status: RenderStatus; error?: string }> = [];

    await expect(
      pipeline.renderOutfit(
        {
          user_id: 'user-1',
          pose: 'front',
          garment_ids: ['g-top', 'g-bottom', 'g-shoes'],
        },
        (progress) => {
          progressEvents.push({ status: progress.status, error: progress.error });
        }
      )
    ).rejects.toMatchObject({
      name: 'EngineRenderNotWiredError',
      code: ENGINE_RENDER_NOT_WIRED_CODE,
      stagedPipelinePath: 'deprecated-ai-wardrobe/app/staged/services/stagedPipeline.ts',
    });

    expect(global.fetch).not.toHaveBeenCalled();

    const failedEvent = progressEvents[progressEvents.length - 1];
    expect(failedEvent.status).toBe(RenderStatus.FAILED);
    expect(failedEvent.error).toContain('ENGINE_RENDER_NOT_WIRED');
  });

  it('returns cached render results without invoking remote inference', async () => {
    (supabase.from as jest.Mock).mockImplementation((table: string) => {
      if (table === 'render_cache') {
        return {
          select: () => ({
            eq: () => ({
              gt: () => ({
                single: async () => ({
                  data: {
                    cache_key: 'render_123',
                    image_url: 'https://cdn.example.com/cached-outfit.png',
                    created_at: '2026-12-19T00:00:00Z',
                  },
                  error: null,
                }),
              }),
            }),
          }),
        };
      }
      throw new Error(`Unexpected table: ${table}`);
    });

    const pipeline = new RenderPipeline();
    const result = await pipeline.renderOutfit({
      user_id: 'user-1',
      pose: 'front',
      garment_ids: ['g-top'],
    });

    expect(result.image_url).toBe('https://cdn.example.com/cached-outfit.png');
    expect(global.fetch).not.toHaveBeenCalled();
  });

  it('exports EngineRenderNotWiredError as an Error subclass with structured code', () => {
    const err = new EngineRenderNotWiredError('https://engine.example.com');
    expect(err).toBeInstanceOf(Error);
    expect(err.code).toBe('ENGINE_RENDER_NOT_WIRED');
    expect(err.engineBaseUrl).toBe('https://engine.example.com');
    expect(err.message).toContain('ENGINE_RENDER_NOT_WIRED');
    expect(err.message).toContain('stagedPipeline.ts');
  });
});

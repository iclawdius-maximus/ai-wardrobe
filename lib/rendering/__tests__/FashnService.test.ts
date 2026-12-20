import {
  DEFAULT_ENGINE_BASE_URL,
  ENGINE_BASE_URL,
  FashnService,
} from '../FashnService';

describe('FashnService (self-hosted engine client)', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    global.fetch = jest.fn();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    jest.resetAllMocks();
  });

  it('defaults to the self-hosted engine base URL without requiring an API key', () => {
    const service = new FashnService();
    expect(service.getBaseUrl()).toBe(ENGINE_BASE_URL);
    expect(DEFAULT_ENGINE_BASE_URL).toBe('https://ai-wardrobe-approach2-engine.fly.dev');
  });

  it('submits garment digitization jobs to /v2/garments/digitize without paid API auth headers', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        job_id: 'job-digitize-1',
        garment_id: 'g-shoes-1',
        estimated_sec: 45,
      }),
    });

    const service = new FashnService('https://engine.example.com/');
    const admission = await service.submitDigitize({
      garment_id: 'g-shoes-1',
      subject_id: 'user-1',
      name: 'Shoes (9.5)',
      image_url: 'https://cdn.example.com/sneakers.jpg',
      slot: 'shoes',
      size: '9.5',
      source: 'flat-lay',
      normalize_flatlay: true,
    });

    expect(admission).toEqual({
      job_id: 'job-digitize-1',
      garment_id: 'g-shoes-1',
      estimated_sec: 45,
    });

    const [submitUrl, submitInit] = fetchMock.mock.calls[0];
    expect(submitUrl).toBe('https://engine.example.com/v2/garments/digitize');
    expect(submitInit.method).toBe('POST');
    expect(submitInit.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(JSON.parse(submitInit.body)).toMatchObject({
      garment_id: 'g-shoes-1',
      image_url: 'https://cdn.example.com/sneakers.jpg',
      garment_image_uri: 'https://cdn.example.com/sneakers.jpg',
      slot: 'shoes',
      normalize_flatlay: true,
    });
  });

  it('submits outfit specs to /v2/outfits and renders via track2_vton on /v2/outfits/{id}/render', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ outfit_id: 'out-123' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          outfit_id: 'out-123',
          cache_hit: false,
          job_id: 'job-render-1',
          engine: 'track2_vton',
        }),
      });

    const service = new FashnService('https://engine.example.com');
    const submission = await service.submitOutfitRender(
      {
        outfit_id: 'out-123',
        avatar_id: 'av_user-1_mode3a',
        styling: {
          tuck_mode: 'untucked',
          outerwear_closure: 'open',
          sleeve_style: 'full',
        },
        layers: [
          {
            garment_id: 'g-top',
            slot: 'inner_top',
            z_index: 20,
            size: 'M',
            image_uri: 'https://cdn.example.com/top-cutout.png',
            garment_photo_type: 'flat-lay',
          },
        ],
      },
      { seed: 43 }
    );

    expect(submission).toEqual({
      outfit_id: 'out-123',
      cache_hit: false,
      job_id: 'job-render-1',
      engine: 'track2_vton',
    });

    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(fetchMock.mock.calls[0][0]).toBe('https://engine.example.com/v2/outfits');
    expect(fetchMock.mock.calls[1][0]).toBe('https://engine.example.com/v2/outfits/out-123/render');
    expect(JSON.parse(fetchMock.mock.calls[1][1].body)).toEqual({
      engine: 'track2_vton',
      seed: 43,
    });
  });

  it('returns immediate cache hits from /v2/outfits/{id}/render', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ outfit_id: 'out-cached' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          outfit_id: 'out-cached',
          cache_hit: true,
          render_uri: 'https://cdn.example.com/cached-render.png',
          engine: 'track2_vton',
        }),
      });

    const service = new FashnService('https://engine.example.com');
    const submission = await service.submitOutfitRender({
      outfit_id: 'out-cached',
      avatar_id: 'av_user-1_mode3a',
      styling: {
        tuck_mode: 'untucked',
        outerwear_closure: 'open',
        sleeve_style: 'full',
      },
      layers: [],
    });

    expect(submission).toEqual({
      outfit_id: 'out-cached',
      cache_hit: true,
      render_uri: 'https://cdn.example.com/cached-render.png',
      engine: 'track2_vton',
    });
  });

  it('polls /v2/jobs/{id} until completion and surfaces failure errors', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ job_id: 'job-1', status: 'processing', stage: 'draping' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          job_id: 'job-1',
          status: 'complete',
          render_uri: 'https://cdn.example.com/render-final.png',
        }),
      });

    const progressUpdates: string[] = [];
    const service = new FashnService('https://engine.example.com');
    const completed = await service.pollStatus('job-1', {
      pollIntervalMs: 0,
      onProgress: (job) => progressUpdates.push(job.status),
    });

    expect(completed.render_uri).toBe('https://cdn.example.com/render-final.png');
    expect(progressUpdates).toEqual(['processing', 'complete']);
    expect(fetchMock.mock.calls[0][0]).toBe('https://engine.example.com/v2/jobs/job-1');

    fetchMock.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        job_id: 'job-fail',
        status: 'failed',
        error: 'QA_SHOES_MISSING',
      }),
    });

    await expect(service.pollStatus('job-fail', { pollIntervalMs: 0 })).rejects.toThrow(
      'Engine job failed: QA_SHOES_MISSING'
    );
  });
});

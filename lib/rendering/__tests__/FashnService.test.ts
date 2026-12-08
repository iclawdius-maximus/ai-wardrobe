import { FashnService } from '../FashnService';

describe('FashnService', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    global.fetch = jest.fn();
  });

  afterEach(() => {
    global.fetch = originalFetch;
    jest.resetAllMocks();
  });

  it('submits tryon-v1.6 requests with garment_image and category for apparel', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ id: 'pred-v16' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: 'pred-v16',
          status: 'completed',
          output: ['https://cdn.fashn.ai/out-top.png'],
        }),
      });

    const service = new FashnService('test-key');
    const url = await service.runTryOn({
      model_image: 'https://example.com/model.jpg',
      garment_image: 'https://example.com/shirt.png',
      category: 'tops',
      mode: 'balanced',
      garment_photo_type: 'auto',
      num_samples: 1,
      output_format: 'png',
    });

    expect(url).toBe('https://cdn.fashn.ai/out-top.png');
    expect(fetchMock).toHaveBeenCalledTimes(2);

    const [submitUrl, submitInit] = fetchMock.mock.calls[0];
    expect(submitUrl).toBe('https://api.fashn.ai/v1/run');
    const body = JSON.parse(submitInit.body);
    expect(body).toEqual({
      model_name: 'tryon-v1.6',
      inputs: {
        model_image: 'https://example.com/model.jpg',
        garment_image: 'https://example.com/shirt.png',
        category: 'tops',
        mode: 'balanced',
        garment_photo_type: 'auto',
        num_samples: 1,
        output_format: 'png',
      },
    });
  });

  it('submits tryon-max requests with product_image for shoes and accessories', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ id: 'pred-max' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: 'pred-max',
          status: 'completed',
          output: ['https://cdn.fashn.ai/out-shoes.png'],
        }),
      });

    const service = new FashnService('test-key');
    const url = await service.runTryOnMax({
      model_image: 'https://cdn.fashn.ai/out-top.png',
      product_image: 'https://example.com/sneakers.png',
      resolution: '1k',
      generation_mode: 'balanced',
      num_images: 1,
      output_format: 'png',
    });

    expect(url).toBe('https://cdn.fashn.ai/out-shoes.png');
    const [submitUrl, submitInit] = fetchMock.mock.calls[0];
    expect(submitUrl).toBe('https://api.fashn.ai/v1/run');

    const body = JSON.parse(submitInit.body);
    expect(body).toEqual({
      model_name: 'tryon-max',
      inputs: {
        model_image: 'https://cdn.fashn.ai/out-top.png',
        product_image: 'https://example.com/sneakers.png',
        resolution: '1k',
        generation_mode: 'balanced',
        num_images: 1,
        output_format: 'png',
      },
    });
    expect(body.inputs.garment_image).toBeUndefined();
    expect(body.inputs.category).toBeUndefined();
  });

  it('stringifies object error responses from FASHN poll failures', async () => {
    const fetchMock = global.fetch as jest.Mock;
    fetchMock
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({ id: 'pred-fail' }),
      })
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          id: 'pred-fail',
          status: 'failed',
          error: { name: 'ImageLoadError', message: 'Could not read image' },
        }),
      });

    const service = new FashnService('test-key');
    await expect(
      service.runTryOnMax({
        model_image: 'https://example.com/model.jpg',
        product_image: 'https://example.com/shoe.png',
      })
    ).rejects.toThrow('FASHN prediction failed: {"name":"ImageLoadError","message":"Could not read image"}');
  });
});

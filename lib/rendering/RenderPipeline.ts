import { RenderService, RenderProgressCallback } from './RenderService';
import { RenderRequest, RenderResult, RenderStatus } from './types';
import { supabase } from '../supabase';
import { RenderCache } from '../database.types';
import { ENGINE_BASE_URL } from './FashnService';
import { resolveExistingBodyPhoto } from '../bodyPhoto';

// One garment per category slot: bottom, top, dress, outerwear, shoes, accessory
export const MAX_GARMENTS_PER_RENDER = 6;

export const ENGINE_RENDER_NOT_WIRED_CODE = 'ENGINE_RENDER_NOT_WIRED' as const;

export class EngineRenderNotWiredError extends Error {
  public readonly code = ENGINE_RENDER_NOT_WIRED_CODE;
  public readonly engineBaseUrl: string;
  public readonly stagedPipelinePath = 'deprecated-ai-wardrobe/app/staged/services/stagedPipeline.ts';

  constructor(engineBaseUrl: string = ENGINE_BASE_URL) {
    super(
      `${ENGINE_RENDER_NOT_WIRED_CODE}: Prototype RenderPipeline is not yet wired to the self-hosted engine (${engineBaseUrl}). ` +
        'All try-on renders must run on open-source FASHN VTON v1.5 weights via the staged pipeline ' +
        '(deprecated-ai-wardrobe/app/staged/services/stagedPipeline.ts).'
    );
    this.name = 'EngineRenderNotWiredError';
    this.engineBaseUrl = engineBaseUrl;
  }
}

export class RenderPipeline {
  private renderService: RenderService;
  private isWarmedUp: boolean = false;

  constructor() {
    this.renderService = new RenderService(this.renderOutfit.bind(this));
  }

  public async warmUp(): Promise<void> {
    if (this.isWarmedUp) return;
    this.isWarmedUp = true;
  }

  public async renderOutfit(
    request: RenderRequest,
    onProgress?: RenderProgressCallback
  ): Promise<RenderResult> {
    try {
      onProgress?.({ status: RenderStatus.PENDING, message: 'Checking cache...' });
      const cachedResult = await this.checkRenderCache(request);
      if (cachedResult) {
        onProgress?.({ status: RenderStatus.COMPLETE, message: 'Using cached result' });
        return cachedResult;
      }

      onProgress?.({ status: RenderStatus.PROCESSING, progress: 10, message: 'Starting render...' });
      const result = await this.runInference(request, onProgress);

      try {
        await this.cacheRenderResult(request, result);
      } catch (error) {
        console.warn('Failed to cache render result:', error);
      }

      onProgress?.({ status: RenderStatus.COMPLETE, progress: 100, message: 'Render complete' });
      return result;
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : String(error);
      onProgress?.({ status: RenderStatus.FAILED, error: errorMessage });
      throw error;
    }
  }

  private async checkRenderCache(request: RenderRequest): Promise<RenderResult | null> {
    try {
      const cacheKey = this.generateCacheKey(request);
      const { data, error } = await supabase
        .from('render_cache')
        .select('*')
        .eq('cache_key', cacheKey)
        .gt('expires_at', new Date().toISOString())
        .single();
      if (error) return null;
      const cached = data as RenderCache;
      return {
        image_url: cached.image_url,
        cache_key: cached.cache_key,
        timestamp: new Date(cached.created_at).getTime(),
      };
    } catch (error) {
      console.warn('Cache check failed:', error);
      return null;
    }
  }

  private async cacheRenderResult(request: RenderRequest, result: RenderResult): Promise<void> {
    try {
      const expiresAt = new Date();
      expiresAt.setDate(expiresAt.getDate() + 30);
      const { error } = await supabase
        .from('render_cache')
        .upsert({
          cache_key: result.cache_key,
          image_url: result.image_url,
          created_at: new Date(result.timestamp).toISOString(),
          expires_at: expiresAt.toISOString(),
        }, { onConflict: 'cache_key' });
      if (error) console.warn('Failed to cache render result:', error);
    } catch (error) {
      console.warn('Cache save failed:', error);
    }
  }

  private async runInference(
    _request: RenderRequest,
    _onProgress?: RenderProgressCallback
  ): Promise<RenderResult> {
    // Paid hosted try-on APIs are strictly forbidden. The prototype 3-tab flow does not
    // yet register avatars (/v2/avatar) or digitize garments (/v2/garments/digitize)
    // against the self-hosted engine, so fail fast until wired to the staged pipeline.
    throw new EngineRenderNotWiredError(ENGINE_BASE_URL);
  }

  public async getModelPhotoUrl(userId: string): Promise<string | null> {
    const { data: profile, error: profileError } = await supabase
      .from('profiles')
      .select('model_photo_url, body_scan_photos')
      .eq('id', userId)
      .single();

    if (profileError) {
      const errMsg = typeof profileError.message === 'string' ? profileError.message : JSON.stringify(profileError.message);
      console.warn('Failed to fetch profile for model image:', errMsg);
    }

    return resolveExistingBodyPhoto(profile).existingPhotoUrl;
  }

  private generateCacheKey(request: RenderRequest): string {
    const sortedGarmentIds = [...request.garment_ids.slice(0, MAX_GARMENTS_PER_RENDER)].sort();
    const content = `v2_${request.user_id}_${sortedGarmentIds.join('_')}_${request.pose}`;
    let hash = 0;
    for (let i = 0; i < content.length; i++) {
      const char = content.charCodeAt(i);
      hash = ((hash << 5) - hash) + char;
      hash = hash & hash;
    }
    return `render_${Math.abs(hash)}`;
  }

  public async getCachedResult(request: RenderRequest): Promise<RenderResult | undefined> {
    const result = await this.checkRenderCache(request);
    return result || undefined;
  }

  public async clearCache(): Promise<void> {
    try {
      const { error } = await supabase
        .from('render_cache')
        .delete()
        .lt('expires_at', new Date().toISOString());
      if (error) console.warn('Failed to clear expired cache:', error);
    } catch (error) {
      console.warn('Cache clear failed:', error);
    }
  }

  public getServices() {
    return { renderService: this.renderService };
  }
}

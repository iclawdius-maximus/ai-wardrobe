import * as ImageManipulator from 'expo-image-manipulator';
import {
  classifyBodyPhotoError,
  computePortraitResizeAction,
  isValidBodyPhotoUrl,
  resolveExistingBodyPhoto,
  validateBodyPhoto,
  withCacheBuster,
} from '../bodyPhoto';

describe('bodyPhoto helpers', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('isValidBodyPhotoUrl & resolveExistingBodyPhoto', () => {
    it('prefers model_photo_url when valid image URL is present', () => {
      const info = resolveExistingBodyPhoto({
        model_photo_url: 'https://cdn.example.com/u1/model-photo.jpg',
        body_scan_photos: ['https://cdn.example.com/u1/scan-front.jpg'],
        body_scan_status: 'complete',
      });

      expect(info).toEqual({
        hasExistingPhoto: true,
        existingPhotoUrl: 'https://cdn.example.com/u1/model-photo.jpg',
        source: 'model_photo_url',
        hasCompletedScan: true,
      });
    });

    it('falls back to valid image in body_scan_photos when model_photo_url is missing', () => {
      const info = resolveExistingBodyPhoto({
        model_photo_url: null,
        body_scan_photos: [
          'https://cdn.example.com/u1/scan.mp4',
          'https://cdn.example.com/u1/front.jpg',
        ],
        body_scan_status: 'complete',
      });

      expect(info).toEqual({
        hasExistingPhoto: true,
        existingPhotoUrl: 'https://cdn.example.com/u1/front.jpg',
        source: 'body_scan_photos',
        hasCompletedScan: true,
      });
    });

    it('rejects .mp4/.mov video URLs so videos are never fed to FASHN as model photos', () => {
      expect(isValidBodyPhotoUrl('https://cdn.example.com/body-scan/u1/123.mp4')).toBe(false);
      expect(isValidBodyPhotoUrl('https://cdn.example.com/body-scan/u1/123.MOV?token=abc')).toBe(false);

      const info = resolveExistingBodyPhoto({
        model_photo_url: null,
        body_scan_photos: ['https://cdn.example.com/body-scan/u1/123.mp4'],
        body_scan_status: 'complete',
      });

      expect(info.hasExistingPhoto).toBe(false);
      expect(info.existingPhotoUrl).toBeNull();
      expect(info.hasCompletedScan).toBe(true);
    });
  });

  describe('computePortraitResizeAction', () => {
    it('uses single-axis height resize for tall portrait photos to preserve exact aspect ratio', () => {
      const actions = computePortraitResizeAction(3024, 4032, 1280);
      expect(actions).toEqual([{ resize: { height: 1280 } }]);
    });

    it('uses single-axis width resize for landscape photos to preserve exact aspect ratio', () => {
      const actions = computePortraitResizeAction(4032, 3024, 1280);
      expect(actions).toEqual([{ resize: { width: 1280 } }]);
    });

    it('skips resizing when photo is already within maxDimension', () => {
      expect(computePortraitResizeAction(768, 1024, 1280)).toEqual([]);
    });

    it('uses single-axis width resize when source dimensions are unknown (never 1024x1024 squash)', () => {
      expect(computePortraitResizeAction(undefined, undefined, 1280)).toEqual([
        { resize: { width: 1024 } },
      ]);
    });
  });

  describe('validateBodyPhoto', () => {
    it('never rejects deliberate gallery selections via client heuristics', async () => {
      const res = await validateBodyPhoto('file:///gallery/photo.jpg', {
        source: 'gallery',
        width: 4032,
        height: 3024,
      });

      expect(res.ok).toBe(true);
      expect(res.isHardError).toBe(false);
      expect(ImageManipulator.manipulateAsync).not.toHaveBeenCalled();
    });

    it('accepts EXIF-rotated upright portrait photos whose raw sensor dims look landscape', async () => {
      (ImageManipulator.manipulateAsync as jest.Mock).mockResolvedValueOnce({
        uri: 'thumb.jpg',
        width: 96,
        height: 128, // EXIF orientation already applied by ImageManipulator
        base64: 'A'.repeat(1000), // Compact plain-wall studio photo (< legacy 1400 threshold)
      });

      const res = await validateBodyPhoto('file:///camera/exif-portrait.jpg', {
        source: 'camera',
        width: 4032, // Raw sensor width > height (aspect 1.33)
        height: 3024,
      });

      expect(res.ok).toBe(true);
      expect(res.isHardError).toBe(false);
    });

    it('returns a soft (non-blocking) warning for strongly horizontal live camera captures', async () => {
      (ImageManipulator.manipulateAsync as jest.Mock).mockResolvedValueOnce({
        uri: 'thumb.jpg',
        width: 96,
        height: 54, // 16:9 landscape -> aspect 1.78 > 1.35
        base64: 'A'.repeat(2400),
      });

      const res = await validateBodyPhoto('file:///camera/landscape.jpg', {
        source: 'camera',
        width: 1920,
        height: 1080,
      });

      expect(res.ok).toBe(false);
      expect(res.isHardError).toBe(false);
      expect(res.warning).toContain('Use Photo Anyway');
    });

    it('fails open when ImageManipulator throws or returns no base64', async () => {
      (ImageManipulator.manipulateAsync as jest.Mock).mockResolvedValueOnce({
        uri: 'thumb.jpg',
        width: 96,
        height: 128,
        base64: '',
      });

      const res = await validateBodyPhoto('content://media/photo', {
        source: 'camera',
      });

      expect(res.ok).toBe(true);
    });
  });

  describe('classifyBodyPhotoError', () => {
    it('classifies network errors without blaming photo framing', () => {
      const classified = classifyBodyPhotoError(new TypeError('Network request failed'));
      expect(classified.kind).toBe('network');
      expect(classified.canRetry).toBe(true);
      expect(classified.message.toLowerCase()).not.toContain('step back');
      expect(classified.message.toLowerCase()).not.toContain('move further back');
    });

    it('classifies unknown/generic server errors without falling back to "step back"', () => {
      const classified = classifyBodyPhotoError(new Error('HTTP 502 Bad Gateway'));
      expect(classified.kind).toBe('server');
      expect(classified.canRetry).toBe(true);
      expect(classified.message).toContain('502');
      expect(classified.message.toLowerCase()).not.toContain('step back');
    });

    it('classifies genuine FASHN PoseError as pose_or_framing with retry & keep-existing affordances', () => {
      const classified = classifyBodyPhotoError(
        new Error('FASHN prediction failed: {"name":"PoseError","message":"Unable to detect pose"}')
      );
      expect(classified.kind).toBe('pose_or_framing');
      expect(classified.canRetry).toBe(true);
      expect(classified.shouldSuggestKeepExisting).toBe(true);
    });
  });

  describe('withCacheBuster', () => {
    it('appends and refreshes ?v= query parameter cleanly', () => {
      expect(withCacheBuster('https://cdn.example.com/u1/model-photo.jpg', 111)).toBe(
        'https://cdn.example.com/u1/model-photo.jpg?v=111'
      );
      expect(withCacheBuster('https://cdn.example.com/u1/model-photo.jpg?v=111', 222)).toBe(
        'https://cdn.example.com/u1/model-photo.jpg?v=222'
      );
    });
  });
});

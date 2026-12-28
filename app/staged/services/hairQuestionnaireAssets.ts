/**
 * Static asset wiring for the Hairstyle Intro Questionnaire.
 *
 * SWAPPING THE FACE-SHAPE GRAPHIC:
 * Replace the placeholder image at `assets/face-shapes/face-shapes-guide.png`
 * in place (no code change required), OR point the single `require(...)` below
 * at a new asset path.
 */

export const FACE_SHAPES_GUIDE_ASSET_PATH = 'assets/face-shapes/face-shapes-guide.png';

// Metro requires a static string literal inside require().
// eslint-disable-next-line @typescript-eslint/no-require-imports
export const FACE_SHAPES_GUIDE_IMAGE: number = require('../../../assets/face-shapes/face-shapes-guide.png');

import * as THREE from 'three';
import * as FileSystem from 'expo-file-system/legacy';
import { Platform } from 'react-native';
import type { StudioMaterialRole } from './materials';

const DEFAULT_SUPABASE_URL =
  process.env.EXPO_PUBLIC_SUPABASE_URL || 'https://tmcfiscdluwwpkcaeyky.supabase.co';
const BUCKET_TEXTURE_BASE = `${DEFAULT_SUPABASE_URL.replace(/\/$/, '')}/storage/v1/object/public/spike-artifacts/assets/textures/v1`;

export interface RolePbrTextureSet {
  normalMap: THREE.Texture;
  roughnessMap: THREE.Texture;
  normalScale: THREE.Vector2;
  source: 'bucket' | 'procedural_fallback';
}

interface RoleTextureConfig {
  normalFile: string;
  roughnessFile: string;
  normalScale: number;
  repeat: number;
  roughMin: number;
  roughMax: number;
}

export const ROLE_TEXTURE_CONFIGS: Record<StudioMaterialRole, RoleTextureConfig> = {
  skin: {
    normalFile: 'skin_micro_normal.png',
    roughnessFile: 'skin_roughness_atlas.png',
    normalScale: 0.18,
    repeat: 6.0,
    roughMin: 0.52,
    roughMax: 0.64,
  },
  tee: {
    normalFile: 'cotton_jersey_normal.png',
    roughnessFile: 'cotton_jersey_roughness.png',
    normalScale: 0.45,
    repeat: 1.0,
    roughMin: 0.80,
    roughMax: 0.94,
  },
  pants: {
    normalFile: 'denim_twill_normal.png',
    roughnessFile: 'denim_twill_roughness.png',
    normalScale: 0.65,
    repeat: 1.0,
    roughMin: 0.72,
    roughMax: 0.88,
  },
  jacket: {
    normalFile: 'wool_weave_normal.png',
    roughnessFile: 'wool_weave_roughness.png',
    normalScale: 0.55,
    repeat: 1.0,
    roughMin: 0.68,
    roughMax: 0.82,
  },
  garment: {
    normalFile: 'cotton_jersey_normal.png',
    roughnessFile: 'cotton_jersey_roughness.png',
    normalScale: 0.45,
    repeat: 1.0,
    roughMin: 0.78,
    roughMax: 0.90,
  },
};

const proceduralCache = new Map<StudioMaterialRole, RolePbrTextureSet>();
const bucketCache = new Map<StudioMaterialRole, RolePbrTextureSet>();
const inflightLoads = new Map<StudioMaterialRole, Promise<RolePbrTextureSet>>();

function deterministicHash2D(x: number, y: number, seed: number): number {
  let n = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  n = (n ^ (n >>> 13)) * 1274126177;
  n = n ^ (n >>> 16);
  return (n >>> 0) / 4294967295;
}

function periodicNoise(size: number, freq: number, seed: number): Float32Array {
  const out = new Float32Array(size * size);
  for (let y = 0; y < size; y += 1) {
    const ty = (y / size) * freq;
    const y0 = Math.floor(ty) % freq;
    const y1 = (y0 + 1) % freq;
    const fy = ty - Math.floor(ty);
    const sy = fy * fy * (3 - 2 * fy);
    for (let x = 0; x < size; x += 1) {
      const tx = (x / size) * freq;
      const x0 = Math.floor(tx) % freq;
      const x1 = (x0 + 1) % freq;
      const fx = tx - Math.floor(tx);
      const sx = fx * fx * (3 - 2 * fx);
      const v00 = deterministicHash2D(x0, y0, seed);
      const v10 = deterministicHash2D(x1, y0, seed);
      const v01 = deterministicHash2D(x0, y1, seed);
      const v11 = deterministicHash2D(x1, y1, seed);
      const top = v00 * (1 - sx) + v10 * sx;
      const bot = v01 * (1 - sx) + v11 * sx;
      out[y * size + x] = (top * (1 - sy) + bot * sy) * 2 - 1;
    }
  }
  return out;
}

function configureTextureCommon(tex: THREE.Texture, repeat: number, isLinearData: boolean): void {
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeat, repeat);
  // Explicit flipY normalization: glTF 2.0 & procedural OpenGL +Y tangent maps use flipY = false
  tex.flipY = false;
  tex.colorSpace = isLinearData ? THREE.NoColorSpace : THREE.SRGBColorSpace;
  tex.needsUpdate = true;
}

/**
 * Build a zero-network, pure-JS 128x128 seamless tileable `THREE.DataTexture`
 * normal + roughness map pair for instant rendering on Expo Go / offline devices.
 * Zero OTA bundle bloat, zero EXGL `flipY` ambiguity.
 */
export function getProceduralFallbackTextures(role: StudioMaterialRole): RolePbrTextureSet {
  const existing = proceduralCache.get(role);
  if (existing) return existing;

  const cfg = ROLE_TEXTURE_CONFIGS[role] || ROLE_TEXTURE_CONFIGS.garment;
  const size = 128;
  const height = new Float32Array(size * size);
  const grain = periodicNoise(size, 16, role.length * 37 + 19);
  const fine = periodicNoise(size, 32, role.length * 53 + 7);

  for (let y = 0; y < size; y += 1) {
    const py = (y / size) * Math.PI * 2;
    for (let x = 0; x < size; x += 1) {
      const px = (x / size) * Math.PI * 2;
      const idx = y * size + x;
      let h = 0;
      if (role === 'pants') {
        // 45-deg diagonal 3x1 twill
        const d = (px + py) * 16;
        h = 0.55 * Math.sin(d) + 0.2 * Math.sin(2 * d + 0.4) + 0.15 * grain[idx] + 0.12 * fine[idx];
      } else if (role === 'jacket') {
        // Structured 2x2 outerwear basket weave
        h = 0.5 * Math.sin(px * 12) * Math.sin(py * 12) + 0.25 * grain[idx] + 0.18 * fine[idx];
      } else if (role === 'skin') {
        // Subtle isotropic micro-grain
        h = 0.45 * grain[idx] + 0.55 * fine[idx];
      } else {
        // Cotton jersey vertical knit wales + chevron courses
        h =
          0.48 * Math.cos(px * 14) +
          0.3 * Math.sin(py * 18 + 0.5 * Math.abs(Math.sin(px * 7))) +
          0.16 * grain[idx] +
          0.14 * fine[idx];
      }
      height[idx] = h;
    }
  }

  const strength = role === 'skin' ? 1.0 : role === 'pants' ? 2.8 : 2.3;
  const normBytes = new Uint8Array(size * size * 4);
  const roughBytes = new Uint8Array(size * size * 4);

  for (let y = 0; y < size; y += 1) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x += 1) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;
      const idx = y * size + x;
      const dx = 0.5 * (height[y * size + xp] - height[y * size + xm]);
      const dy = -0.5 * (height[yp * size + x] - height[ym * size + x]);
      let nx = -dx * strength;
      let ny = -dy * strength;
      let nz = 1.0;
      const invLen = 1.0 / Math.sqrt(nx * nx + ny * ny + nz * nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const o = idx * 4;
      normBytes[o] = Math.round(Math.max(0, Math.min(1, nx * 0.5 + 0.5)) * 255);
      normBytes[o + 1] = Math.round(Math.max(0, Math.min(1, ny * 0.5 + 0.5)) * 255);
      normBytes[o + 2] = Math.round(Math.max(0, Math.min(1, nz * 0.5 + 0.5)) * 255);
      normBytes[o + 3] = 255;

      const rMid = 0.5 * (cfg.roughMin + cfg.roughMax);
      const rSpan = 0.5 * (cfg.roughMax - cfg.roughMin);
      const rVal = Math.max(cfg.roughMin, Math.min(cfg.roughMax, rMid - rSpan * 0.5 * height[idx]));
      const rU8 = Math.round(rVal * 255);
      // glTF/Three.js reads roughness from Green channel (G) and metalness from Blue channel (B)
      roughBytes[o] = 255;
      roughBytes[o + 1] = rU8;
      roughBytes[o + 2] = 0;
      roughBytes[o + 3] = 255;
    }
  }

  const normalMap = new THREE.DataTexture(normBytes, size, size, THREE.RGBAFormat);
  const roughnessMap = new THREE.DataTexture(roughBytes, size, size, THREE.RGBAFormat);
  configureTextureCommon(normalMap, cfg.repeat, true);
  configureTextureCommon(roughnessMap, role === 'skin' ? 1.0 : cfg.repeat, true);

  const pack: RolePbrTextureSet = {
    normalMap,
    roughnessMap,
    normalScale: new THREE.Vector2(cfg.normalScale, cfg.normalScale),
    source: 'procedural_fallback',
  };
  proceduralCache.set(role, pack);
  return pack;
}

async function ensureCachedFile(remoteUrl: string, filename: string): Promise<string> {
  if (Platform.OS === 'web') {
    return remoteUrl;
  }
  const cacheRoot = FileSystem.cacheDirectory || FileSystem.documentDirectory;
  if (!cacheRoot) {
    return remoteUrl;
  }
  const dir = `${cacheRoot}pbr_textures_v1/`;
  const localPath = `${dir}${filename}`;
  const info = await FileSystem.getInfoAsync(localPath);
  if (info.exists) {
    return localPath;
  }
  await FileSystem.makeDirectoryAsync(dir, { intermediates: true }).catch(() => {});
  const res = await FileSystem.downloadAsync(remoteUrl, localPath);
  if (res.status >= 200 && res.status < 300) {
    return res.uri;
  }
  throw new Error(`Texture download HTTP ${res.status}: ${remoteUrl}`);
}

function loadTextureViaThree(uri: string, repeat: number): Promise<THREE.Texture> {
  return new Promise<THREE.Texture>((resolve, reject) => {
    const loader = new THREE.TextureLoader();
    loader.load(
      uri,
      (tex) => {
        configureTextureCommon(tex, repeat, true);
        resolve(tex);
      },
      undefined,
      (err) => reject(err)
    );
  });
}

/**
 * Load 512x512 bucket-cached PBR textures for a material role (`assets/textures/v1/`),
 * transparently falling back to the pure-JS `DataTexture` procedural weave when
 * offline or if bucket assets have not been uploaded yet.
 */
export async function loadRolePbrTextures(role: StudioMaterialRole): Promise<RolePbrTextureSet> {
  const cached = bucketCache.get(role);
  if (cached) return cached;

  const pending = inflightLoads.get(role);
  if (pending) return pending;

  const cfg = ROLE_TEXTURE_CONFIGS[role] || ROLE_TEXTURE_CONFIGS.garment;
  const promise = (async (): Promise<RolePbrTextureSet> => {
    try {
      const [normUri, roughUri] = await Promise.all([
        ensureCachedFile(`${BUCKET_TEXTURE_BASE}/${cfg.normalFile}`, cfg.normalFile),
        ensureCachedFile(`${BUCKET_TEXTURE_BASE}/${cfg.roughnessFile}`, cfg.roughnessFile),
      ]);
      const [normalMap, roughnessMap] = await Promise.all([
        loadTextureViaThree(normUri, cfg.repeat),
        loadTextureViaThree(roughUri, role === 'skin' ? 1.0 : cfg.repeat),
      ]);
      const pack: RolePbrTextureSet = {
        normalMap,
        roughnessMap,
        normalScale: new THREE.Vector2(cfg.normalScale, cfg.normalScale),
        source: 'bucket',
      };
      bucketCache.set(role, pack);
      return pack;
    } catch {
      return getProceduralFallbackTextures(role);
    } finally {
      inflightLoads.delete(role);
    }
  })();

  inflightLoads.set(role, promise);
  return promise;
}

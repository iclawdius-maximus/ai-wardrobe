import * as THREE from 'three';
import {
  getProceduralFallbackTextures,
  loadRolePbrTextures,
  type RolePbrTextureSet,
} from './textures';

export type StudioMaterialRole = 'skin' | 'tee' | 'pants' | 'jacket' | 'garment';

export interface StudioMaterialPreset {
  role: StudioMaterialRole;
  roughness: number;
  metalness: number;
  sheen: number;
  sheenRoughness: number;
  sheenColor: string;
  envMapIntensity: number;
  side: THREE.Side;
}

/**
 * Calibrated PBR material presets matched to `spike/render_studio.py`
 * (M-R1 Studio Lookdev).
 */
export const STUDIO_MATERIAL_PRESETS: Record<StudioMaterialRole, StudioMaterialPreset> = {
  skin: {
    role: 'skin',
    roughness: 0.58,
    metalness: 0.0,
    sheen: 0.22,
    sheenRoughness: 0.65,
    sheenColor: '#f5d0bc',
    envMapIntensity: 0.65,
    side: THREE.FrontSide,
  },
  tee: {
    role: 'tee',
    roughness: 0.88,
    metalness: 0.0,
    sheen: 0.45,
    sheenRoughness: 0.78,
    sheenColor: '#ffffff',
    envMapIntensity: 0.5,
    side: THREE.DoubleSide,
  },
  pants: {
    role: 'pants',
    roughness: 0.82,
    metalness: 0.0,
    sheen: 0.3,
    sheenRoughness: 0.7,
    sheenColor: '#e2e8f0',
    envMapIntensity: 0.5,
    side: THREE.DoubleSide,
  },
  jacket: {
    role: 'jacket',
    roughness: 0.72,
    metalness: 0.02,
    sheen: 0.25,
    sheenRoughness: 0.68,
    sheenColor: '#f1f5f9',
    envMapIntensity: 0.55,
    side: THREE.DoubleSide,
  },
  garment: {
    role: 'garment',
    roughness: 0.8,
    metalness: 0.0,
    sheen: 0.3,
    sheenRoughness: 0.72,
    sheenColor: '#f8fafc',
    envMapIntensity: 0.5,
    side: THREE.DoubleSide,
  },
};

/**
 * Infer PBR material role from a GLB node/mesh/material name hierarchy.
 */
export function inferMaterialRole(
  name: string,
  fallbackRole: StudioMaterialRole = 'skin'
): StudioMaterialRole {
  const low = (name || '').toLowerCase();
  if (
    low.includes('anny') ||
    low.includes('mhr') ||
    low.includes('body') ||
    low.includes('skin') ||
    low.includes('mannequin')
  ) {
    return 'skin';
  }
  if (low.includes('tee') || low.includes('shirt') || low.includes('top') || low.includes('tank')) {
    return 'tee';
  }
  if (
    low.includes('pants') ||
    low.includes('pant') ||
    low.includes('jean') ||
    low.includes('trouser') ||
    low.includes('short') ||
    low.includes('legging')
  ) {
    return 'pants';
  }
  if (
    low.includes('jacket') ||
    low.includes('coat') ||
    low.includes('hoodie') ||
    low.includes('blazer')
  ) {
    return 'jacket';
  }
  if (
    low.includes('layer_') ||
    low.includes('draped_') ||
    low.includes('garment') ||
    low.includes('dress') ||
    low.includes('shoes') ||
    low.includes('accessory')
  ) {
    return 'garment';
  }
  return fallbackRole;
}

function collectNodeNameChain(obj: THREE.Object3D): string {
  const names: string[] = [];
  let cur: THREE.Object3D | null = obj;
  let depth = 0;
  while (cur && depth < 4) {
    if (cur.name) names.push(cur.name);
    cur = cur.parent;
    depth += 1;
  }
  return names.join(' ');
}

function buildPhysicalMaterialFromSource(
  source: THREE.Material | undefined,
  preset: StudioMaterialPreset,
  hasVertexColors: boolean,
  wireframe: boolean
): THREE.MeshPhysicalMaterial {
  const srcStd = source as THREE.MeshStandardMaterial | undefined;
  const color =
    srcStd && srcStd.color instanceof THREE.Color
      ? srcStd.color.clone()
      : new THREE.Color(hasVertexColors ? '#ffffff' : '#d6bfa9');

  const mat = new THREE.MeshPhysicalMaterial({
    name: source?.name || `studio_${preset.role}`,
    color,
    roughness: preset.roughness,
    metalness: preset.metalness,
    sheen: preset.sheen,
    sheenRoughness: preset.sheenRoughness,
    sheenColor: new THREE.Color(preset.sheenColor),
    envMapIntensity: preset.envMapIntensity,
    side: preset.side,
    vertexColors: hasVertexColors || Boolean(srcStd?.vertexColors),
    wireframe,
    flatShading: false,
    transparent: Boolean(source?.transparent),
    opacity: typeof source?.opacity === 'number' ? source.opacity : 1.0,
    alphaTest: typeof source?.alphaTest === 'number' ? source.alphaTest : 0,
  });

  if (srcStd) {
    if (srcStd.map) mat.map = srcStd.map;
    if (srcStd.normalMap) mat.normalMap = srcStd.normalMap;
    if (srcStd.normalScale) mat.normalScale = srcStd.normalScale.clone();
    if (srcStd.roughnessMap) mat.roughnessMap = srcStd.roughnessMap;
    if (srcStd.metalnessMap) mat.metalnessMap = srcStd.metalnessMap;
    if (srcStd.aoMap) {
      mat.aoMap = srcStd.aoMap;
      mat.aoMapIntensity = srcStd.aoMapIntensity;
    }
  }

  mat.needsUpdate = true;
  return mat;
}

function applyRolePbrMapsIfUvPresent(
  mat: THREE.MeshPhysicalMaterial,
  hasUv: boolean,
  pack: RolePbrTextureSet
): void {
  if (!hasUv) return;
  if (!mat.normalMap) {
    mat.normalMap = pack.normalMap;
    mat.normalScale = pack.normalScale.clone();
    mat.needsUpdate = true;
  }
  if (!mat.roughnessMap) {
    mat.roughnessMap = pack.roughnessMap;
    mat.needsUpdate = true;
  }
}

/**
 * Upgrade all meshes inside a loaded GLB (or placeholder) Object3D to calibrated
 * studio `MeshPhysicalMaterial`, ensuring smooth vertex normals, M-R3 PBR fabric/skin
 * micro-detail maps, and shadow flags.
 * Does NOT alter vertex positions or triangle topology (control mesh untouched).
 */
export function upgradeLoadedMaterials(
  root: THREE.Object3D,
  wireframe = false,
  fallbackRole: StudioMaterialRole = 'skin'
): void {
  const asyncBindings: Array<{ mat: THREE.MeshPhysicalMaterial; role: StudioMaterialRole }> = [];

  root.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh) return;

    // Ensure smooth vertex normals without modifying vertex positions/topology
    if (mesh.geometry && !mesh.geometry.attributes.normal) {
      mesh.geometry.computeVertexNormals();
    }

    mesh.castShadow = true;
    mesh.receiveShadow = true;

    const hasVertexColors = Boolean(mesh.geometry?.attributes?.color);
    const hasUv = Boolean(mesh.geometry?.attributes?.uv);
    const nameChain = collectNodeNameChain(mesh);

    const upgradeOne = (orig: THREE.Material | undefined): THREE.MeshPhysicalMaterial => {
      const hint = `${nameChain} ${orig?.name || ''}`;
      const role = inferMaterialRole(hint, fallbackRole);
      const preset = STUDIO_MATERIAL_PRESETS[role];
      const nextMat = buildPhysicalMaterialFromSource(orig, preset, hasVertexColors, wireframe);

      // M-R3: Bind instant pure-JS procedural weave/skin micro-detail maps whenever UVs exist
      // and the GLB did not already embed custom normal/roughness maps; asynchronously upgrade
      // to 512x512 bucket-cached textures when available.
      if (hasUv && (!nextMat.normalMap || !nextMat.roughnessMap)) {
        const fallbackPack = getProceduralFallbackTextures(role);
        applyRolePbrMapsIfUvPresent(nextMat, hasUv, fallbackPack);
        asyncBindings.push({ mat: nextMat, role });
      }

      if (orig && orig !== nextMat) {
        orig.dispose();
      }
      return nextMat;
    };

    if (Array.isArray(mesh.material)) {
      mesh.material = mesh.material.map((m) => upgradeOne(m));
    } else {
      mesh.material = upgradeOne(mesh.material);
    }
  });

  // Fire-and-forget upgrade from 128px procedural fallback to 512px bucket-cached textures
  if (asyncBindings.length > 0) {
    const roles = Array.from(new Set(asyncBindings.map((b) => b.role)));
    roles.forEach((role) => {
      loadRolePbrTextures(role)
        .then((pack) => {
          if (pack.source !== 'bucket') return;
          asyncBindings.forEach((b) => {
            if (b.role !== role) return;
            b.mat.normalMap = pack.normalMap;
            b.mat.normalScale = pack.normalScale.clone();
            b.mat.roughnessMap = pack.roughnessMap;
            b.mat.needsUpdate = true;
          });
        })
        .catch(() => {});
    });
  }
}

/**
 * Toggle wireframe mode on an already-upgraded scene subtree without reloading GLBs.
 */
export function setObjectWireframe(root: THREE.Object3D | null, wireframe: boolean): void {
  if (!root) return;
  root.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh || !mesh.material) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    mats.forEach((m) => {
      if ('wireframe' in m) {
        (m as THREE.MeshStandardMaterial).wireframe = wireframe;
      }
    });
  });
}

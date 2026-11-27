import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import * as FileSystem from 'expo-file-system/legacy';
import type { GarmentLayerMesh } from './types';

/**
 * Decode a base64 string into an ArrayBuffer without relying on browser Blob
 * APIs that are incomplete in React Native / Expo Go.
 */
export function decodeBase64ToArrayBuffer(base64: string): ArrayBuffer {
  const binary = atob(base64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

/**
 * Load a self-contained `.glb` or `.gltf` mesh from an HTTP(S) URL or local
 * `file://` URI via Three.js `GLTFLoader.parse`.
 *
 * Per Expo SDK 54+ guidance, prefer self-contained `.glb` files so textures and
 * buffers do not require external fetch/Blob resolution on mobile.
 */
export async function loadGltfFromUri(uri: string): Promise<THREE.Group> {
  let arrayBuffer: ArrayBuffer;

  if (uri.startsWith('http://') || uri.startsWith('https://')) {
    const response = await fetch(uri);
    if (!response.ok) {
      throw new Error(`Failed to fetch glTF/GLB (${response.status}): ${uri}`);
    }
    if (typeof response.arrayBuffer === 'function') {
      arrayBuffer = await response.arrayBuffer();
    } else {
      // Fallback for React Native runtimes where Response.arrayBuffer() is unavailable
      const cacheRoot = FileSystem.cacheDirectory || FileSystem.documentDirectory;
      if (!cacheRoot) {
        throw new Error('Cannot download GLB: no local cache directory available');
      }
      const tmpPath = `${cacheRoot}spike_glb_${Date.now()}.glb`;
      const downloaded = await FileSystem.downloadAsync(uri, tmpPath);
      try {
        const base64 = await FileSystem.readAsStringAsync(downloaded.uri, {
          encoding: FileSystem.EncodingType.Base64,
        });
        arrayBuffer = decodeBase64ToArrayBuffer(base64);
      } finally {
        FileSystem.deleteAsync(downloaded.uri, { idempotent: true }).catch(() => {});
      }
    }
  } else {
    const base64 = await FileSystem.readAsStringAsync(uri, {
      encoding: FileSystem.EncodingType.Base64,
    });
    arrayBuffer = decodeBase64ToArrayBuffer(base64);
  }

  const loader = new GLTFLoader();
  return new Promise<THREE.Group>((resolve, reject) => {
    loader.parse(
      arrayBuffer,
      '',
      (gltf) => {
        const root = new THREE.Group();
        root.add(gltf.scene);
        normalizeGroupToStandingFrame(root);
        resolve(root);
      },
      (err) => {
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    );
  });
}

/**
 * Center a loaded 3D body/garment group horizontally and place its base at y = -0.88
 * so a ~1.75m human figure sits centered in the default AvatarScene camera.
 */
export function normalizeGroupToStandingFrame(
  group: THREE.Group,
  targetHeight = 1.75
): void {
  const box = new THREE.Box3().setFromObject(group);
  if (box.isEmpty()) return;

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  const maxY = Math.max(size.y, 0.001);
  // Only rescale if the source asset is wildly out of meter scale (e.g. cm/mm exports)
  const scale = maxY > 5 || maxY < 0.3 ? targetHeight / maxY : 1.0;
  group.scale.setScalar(scale);

  const scaledBox = new THREE.Box3().setFromObject(group);
  const scaledCenter = new THREE.Vector3();
  scaledBox.getCenter(scaledCenter);
  group.position.x -= scaledCenter.x;
  group.position.z -= scaledCenter.z;
  group.position.y -= scaledBox.min.y + targetHeight * 0.5;
}

/**
 * Dispose all geometries and materials inside a Three.js object subtree.
 */
export function disposeObject3D(root: THREE.Object3D | null): void {
  if (!root) return;
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    if (mesh.material) {
      if (Array.isArray(mesh.material)) {
        mesh.material.forEach((m) => m.dispose());
      } else {
        mesh.material.dispose();
      }
    }
  });
}

/**
 * Build a proportional placeholder Anny mannequin group when no `.glb` URI is
 * provided yet. Lets developers validate M4a interactive rotation & FPS before
 * exporting their first Colab GLB.
 */
export function createPlaceholderAnnyBodyGroup(
  color = '#d6bfa9',
  wireframe = false
): THREE.Group {
  const group = new THREE.Group();
  group.name = 'placeholder_anny_body';

  const mat = new THREE.MeshStandardMaterial({
    color,
    roughness: 0.65,
    metalness: 0.05,
    wireframe,
  });

  const addPart = (
    geo: THREE.BufferGeometry,
    pos: [number, number, number],
    rot: [number, number, number] = [0, 0, 0],
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...pos);
    mesh.rotation.set(...rot);
    mesh.scale.set(...scale);
    mesh.renderOrder = 0;
    group.add(mesh);
  };

  // Head & neck (Y centered at 0, standing height ~1.74m from -0.87 to +0.87)
  addPart(new THREE.SphereGeometry(0.105, 24, 20), [0, 0.74, 0], [0, 0, 0], [0.9, 1.1, 0.95]);
  addPart(new THREE.CylinderGeometry(0.052, 0.06, 0.11, 16), [0, 0.59, 0]);

  // Upper torso (chest), waist, hips
  addPart(new THREE.CylinderGeometry(0.185, 0.145, 0.34, 24), [0, 0.37, 0], [0, 0, 0], [1.15, 1, 0.78]);
  addPart(new THREE.CylinderGeometry(0.145, 0.165, 0.22, 24), [0, 0.10, 0], [0, 0, 0], [1.12, 1, 0.76]);

  // Arms (A-pose)
  addPart(new THREE.CapsuleGeometry(0.045, 0.48, 8, 16), [-0.27, 0.25, 0], [0, 0, -0.18]);
  addPart(new THREE.CapsuleGeometry(0.045, 0.48, 8, 16), [0.27, 0.25, 0], [0, 0, 0.18]);

  // Legs
  addPart(new THREE.CapsuleGeometry(0.068, 0.68, 8, 16), [-0.105, -0.42, 0], [0, 0, 0.03]);
  addPart(new THREE.CapsuleGeometry(0.068, 0.68, 8, 16), [0.105, -0.42, 0], [0, 0, -0.03]);

  return group;
}

/**
 * Build a layered procedural garment shell offset deterministically by
 * `layerOrder` so M4b multi-garment layering can be previewed before real
 * draped GLBs are loaded.
 */
export function createPlaceholderGarmentGroup(
  garment: GarmentLayerMesh,
  wireframe = false
): THREE.Group {
  const group = new THREE.Group();
  group.name = `placeholder_garment_${garment.id}`;

  const defaultColors: Record<GarmentLayerMesh['category'], string> = {
    pants: '#334155',
    tee: '#3b82f6',
    jacket: '#92400e',
    dress: '#7c3aed',
    shoes: '#1e293b',
    accessory: '#0f766e',
  };

  const mat = new THREE.MeshStandardMaterial({
    color: garment.color || defaultColors[garment.category] || '#3b82f6',
    roughness: 0.82,
    metalness: 0.02,
    wireframe,
    side: THREE.DoubleSide,
  });

  // Strict radial offset per layer rank prevents z-fighting / bleed-through
  const offset = 0.012 + garment.layerOrder * 0.011;

  const addShell = (
    geo: THREE.BufferGeometry,
    pos: [number, number, number],
    rot: [number, number, number] = [0, 0, 0],
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(...pos);
    mesh.rotation.set(...rot);
    mesh.scale.set(...scale);
    mesh.renderOrder = garment.layerOrder;
    group.add(mesh);
  };

  if (garment.category === 'pants') {
    addShell(
      new THREE.CylinderGeometry(0.16 + offset, 0.175 + offset, 0.21, 24, 1, true),
      [0, 0.05, 0],
      [0, 0, 0],
      [1.12, 1, 0.78]
    );
    addShell(new THREE.CylinderGeometry(0.08 + offset, 0.068 + offset, 0.72, 20, 1, true), [-0.105, -0.41, 0], [0, 0, 0.03]);
    addShell(new THREE.CylinderGeometry(0.08 + offset, 0.068 + offset, 0.72, 20, 1, true), [0.105, -0.41, 0], [0, 0, -0.03]);
  } else if (garment.category === 'jacket') {
    addShell(
      new THREE.CylinderGeometry(0.20 + offset, 0.18 + offset, 0.50, 24, 1, true),
      [0, 0.28, 0],
      [0, 0, 0],
      [1.16, 1, 0.82]
    );
    addShell(new THREE.CylinderGeometry(0.056 + offset, 0.05 + offset, 0.46, 16, 1, true), [-0.27, 0.27, 0], [0, 0, -0.18]);
    addShell(new THREE.CylinderGeometry(0.056 + offset, 0.05 + offset, 0.46, 16, 1, true), [0.27, 0.27, 0], [0, 0, 0.18]);
  } else if (garment.category === 'dress') {
    addShell(
      new THREE.CylinderGeometry(0.185 + offset, 0.25 + offset, 0.85, 24, 1, true),
      [0, 0.08, 0],
      [0, 0, 0],
      [1.15, 1, 0.82]
    );
  } else {
    // Default: tee / top
    addShell(
      new THREE.CylinderGeometry(0.19 + offset, 0.165 + offset, 0.45, 24, 1, true),
      [0, 0.30, 0],
      [0, 0, 0],
      [1.15, 1, 0.8]
    );
    addShell(new THREE.CylinderGeometry(0.054 + offset, 0.05 + offset, 0.20, 16, 1, true), [-0.24, 0.41, 0], [0, 0, -0.22]);
    addShell(new THREE.CylinderGeometry(0.054 + offset, 0.05 + offset, 0.20, 16, 1, true), [0.24, 0.41, 0], [0, 0, 0.22]);
  }

  return group;
}

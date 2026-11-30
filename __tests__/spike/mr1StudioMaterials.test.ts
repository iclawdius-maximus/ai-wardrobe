jest.mock('three', () => {
  class Color {
    value: string;
    constructor(v: string | Color = '#ffffff') {
      this.value = v instanceof Color ? v.value : String(v);
    }
    clone() {
      return new Color(this.value);
    }
  }
  class Vector2 {
    x: number;
    y: number;
    constructor(x = 1, y = 1) {
      this.x = x;
      this.y = y;
    }
    clone() {
      return new Vector2(this.x, this.y);
    }
  }
  class Material {
    name = '';
    transparent = false;
    opacity = 1;
    alphaTest = 0;
    disposed = false;
    needsUpdate = false;
    constructor(params: Record<string, unknown> = {}) {
      Object.assign(this, params);
    }
    dispose() {
      this.disposed = true;
    }
  }
  class MeshStandardMaterial extends Material {
    color = new Color('#ffffff');
    roughness = 1;
    metalness = 0;
    vertexColors = false;
    wireframe = false;
    side = 0;
    constructor(params: Record<string, unknown> = {}) {
      super();
      Object.assign(this, params);
    }
  }
  class MeshPhysicalMaterial extends MeshStandardMaterial {
    sheen = 0;
    sheenRoughness = 1;
    sheenColor = new Color('#000000');
    envMapIntensity = 1;
    flatShading = false;
    constructor(params: Record<string, unknown> = {}) {
      super();
      Object.assign(this, params);
    }
  }
  class Object3D {
    name = '';
    parent: Object3D | null = null;
    children: Object3D[] = [];
    add(...objs: Object3D[]) {
      for (const o of objs) {
        o.parent = this;
        this.children.push(o);
      }
      return this;
    }
    traverse(cb: (o: Object3D) => void) {
      cb(this);
      for (const c of this.children) c.traverse(cb);
    }
  }
  class Group extends Object3D {}
  class Mesh extends Object3D {
    isMesh = true;
    geometry: unknown;
    material: unknown;
    castShadow = false;
    receiveShadow = false;
    constructor(geometry: unknown, material: unknown) {
      super();
      this.geometry = geometry;
      this.material = material;
    }
  }
  return {
    Color,
    Vector2,
    Material,
    MeshStandardMaterial,
    MeshPhysicalMaterial,
    Object3D,
    Group,
    Mesh,
    FrontSide: 0,
    BackSide: 1,
    DoubleSide: 2,
  };
});

import * as THREE from 'three';
import {
  inferMaterialRole,
  setObjectWireframe,
  STUDIO_MATERIAL_PRESETS,
  upgradeLoadedMaterials,
} from '../../lib/rendering3d/materials';

function makeMockGeometry(vertCount: number, hasNormal: boolean, hasColor = false) {
  let computedNormals = false;
  const attributes: Record<string, { count: number }> = {
    position: { count: vertCount },
  };
  if (hasNormal) attributes.normal = { count: vertCount };
  if (hasColor) attributes.color = { count: vertCount };
  return {
    attributes,
    computeVertexNormals() {
      computedNormals = true;
      attributes.normal = { count: vertCount };
    },
    get computedNormals() {
      return computedNormals;
    },
  };
}

describe('M-R1 Studio PBR Materials', () => {
  test('infers PBR material roles from GLB node names', () => {
    expect(inferMaterialRole('anny_body')).toBe('skin');
    expect(inferMaterialRole('mhr_body')).toBe('skin');
    expect(inferMaterialRole('layer_2_tee')).toBe('tee');
    expect(inferMaterialRole('draped_tee')).toBe('tee');
    expect(inferMaterialRole('layer_1_pants')).toBe('pants');
    expect(inferMaterialRole('layer_3_jacket')).toBe('jacket');
    expect(inferMaterialRole('layer_4_dress')).toBe('garment');
  });

  test('upgrades GLB meshes to calibrated MeshPhysicalMaterial without altering control geometry', () => {
    const group = new THREE.Group();

    const bodyGeo = makeMockGeometry(13718, false, true);
    const origBodyMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#d6bfa9') });
    const bodyMesh = new THREE.Mesh(bodyGeo as unknown as THREE.BufferGeometry, origBodyMat);
    bodyMesh.name = 'anny_body';

    const teeGeo = makeMockGeometry(1506, true, true);
    const teeMesh = new THREE.Mesh(
      teeGeo as unknown as THREE.BufferGeometry,
      new THREE.MeshStandardMaterial({ color: new THREE.Color('#3b82f6') })
    );
    teeMesh.name = 'layer_2_tee';

    const pantsGeo = makeMockGeometry(923, true, true);
    const pantsMesh = new THREE.Mesh(
      pantsGeo as unknown as THREE.BufferGeometry,
      new THREE.MeshStandardMaterial({ color: new THREE.Color('#334155') })
    );
    pantsMesh.name = 'layer_1_pants';

    const jacketGeo = makeMockGeometry(1600, true, false);
    const jacketMesh = new THREE.Mesh(
      jacketGeo as unknown as THREE.BufferGeometry,
      new THREE.MeshStandardMaterial({ color: new THREE.Color('#92400e') })
    );
    jacketMesh.name = 'layer_3_jacket';

    group.add(bodyMesh, teeMesh, pantsMesh, jacketMesh);

    upgradeLoadedMaterials(group, false);

    // Control mesh geometry untouched + normals generated when missing
    expect(bodyGeo.attributes.position.count).toBe(13718);
    expect(bodyGeo.computedNormals).toBe(true);
    expect(bodyGeo.attributes.normal).toBeDefined();
    expect((origBodyMat as unknown as { disposed: boolean }).disposed).toBe(true);

    // Shadows enabled on all meshes
    for (const m of [bodyMesh, teeMesh, pantsMesh, jacketMesh]) {
      expect(m.castShadow).toBe(true);
      expect(m.receiveShadow).toBe(true);
      expect(m.material).toBeInstanceOf(THREE.MeshPhysicalMaterial);
    }

    const bodyMat = bodyMesh.material as THREE.MeshPhysicalMaterial;
    expect(bodyMat.roughness).toBeCloseTo(STUDIO_MATERIAL_PRESETS.skin.roughness, 4);
    expect(bodyMat.metalness).toBe(0);
    expect(bodyMat.sheen).toBeCloseTo(0.22, 4);
    expect(bodyMat.envMapIntensity).toBeCloseTo(0.65, 4);
    expect(bodyMat.vertexColors).toBe(true);

    const teeMat = teeMesh.material as THREE.MeshPhysicalMaterial;
    expect(teeMat.roughness).toBeCloseTo(0.88, 4);
    expect(teeMat.sheen).toBeCloseTo(0.45, 4);
    expect(teeMat.side).toBe(THREE.DoubleSide);
    expect(teeMat.envMapIntensity).toBeCloseTo(0.5, 4);

    const pantsMat = pantsMesh.material as THREE.MeshPhysicalMaterial;
    expect(pantsMat.roughness).toBeCloseTo(0.82, 4);
    expect(pantsMat.sheen).toBeCloseTo(0.3, 4);
    expect(pantsMat.side).toBe(THREE.DoubleSide);

    const jacketMat = jacketMesh.material as THREE.MeshPhysicalMaterial;
    expect(jacketMat.roughness).toBeCloseTo(0.72, 4);
    expect(jacketMat.metalness).toBeCloseTo(0.02, 4);
    expect(jacketMat.side).toBe(THREE.DoubleSide);

    // Wireframe toggle works in-place without reloading GLB
    setObjectWireframe(group, true);
    expect(bodyMat.wireframe).toBe(true);
    expect(teeMat.wireframe).toBe(true);
    setObjectWireframe(group, false);
    expect(bodyMat.wireframe).toBe(false);
  });
});

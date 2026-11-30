import type { StyleProp, ViewStyle } from 'react-native';

export type GarmentCategory3D =
  | 'pants'
  | 'tee'
  | 'jacket'
  | 'dress'
  | 'shoes'
  | 'accessory';

export interface AvatarMeshSource {
  /** Optional glTF/GLB URL (https://...) or local file URI (file://...). */
  uri?: string | null;
  label?: string;
  /** Fallback hex color when rendering procedural placeholder or untextured mesh. */
  color?: string;
}

export interface GarmentLayerMesh {
  id: string;
  name: string;
  category: GarmentCategory3D;
  /** Optional glTF/GLB URL or local file URI of the pre-draped garment mesh. */
  uri?: string | null;
  /** Deterministic inner-to-outer layer priority (1 = base, 2 = mid, 3 = outer). */
  layerOrder: number;
  color?: string;
  visible?: boolean;
}

export interface FpsSample {
  fps: number;
  frameTimeMs: number;
  /** M4b numeric sanity target: sustains ~30fps on a mid-range device. */
  meetsM4bTarget: boolean;
}

export type StudioTheme = 'light' | 'dark';

export interface AvatarSceneProps {
  bodyMesh?: AvatarMeshSource | null;
  garmentMeshes?: GarmentLayerMesh[];
  autoRotate?: boolean;
  wireframe?: boolean;
  /** Editorial Light Studio ('light', #E8EAEF) default with Dark Studio ('dark', #181B22) toggle. */
  studioTheme?: StudioTheme;
  onStudioThemeChange?: (theme: StudioTheme) => void;
  backgroundColor?: string;
  onFpsUpdate?: (sample: FpsSample) => void;
  onLoadError?: (errorMessage: string) => void;
  style?: StyleProp<ViewStyle>;
}

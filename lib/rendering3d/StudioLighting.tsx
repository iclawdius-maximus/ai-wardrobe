import React, { useEffect } from 'react';
import { useThree } from '@react-three/fiber/native';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import type { StudioTheme } from './types';

export const STUDIO_THEME_COLORS: Record<
  StudioTheme,
  { background: string; plinthFill: string; plinthRing: string }
> = {
  light: {
    background: '#E8EAEF',
    plinthFill: '#E1E4EC',
    plinthRing: '#C2C8D6',
  },
  dark: {
    background: '#181B22',
    plinthFill: '#1D212B',
    plinthRing: '#303748',
  },
};

export interface StudioLightingProps {
  theme?: StudioTheme;
}

/**
 * Procedural Studio IBL (RoomEnvironment + PMREMGenerator) + calibrated 3-point
 * + hemisphere lighting rig + grounded contact-shadow floor disc & plinth ring.
 *
 * Pure JS Three.js (zero native modules, OTA-safe). Shadow map capped at 1024x1024
 * to sustain >=28fps on mobile expo-gl devices.
 */
export default function StudioLighting({ theme = 'light' }: StudioLightingProps) {
  const { gl, scene } = useThree();
  const palette = STUDIO_THEME_COLORS[theme];

  useEffect(() => {
    let pmrem: THREE.PMREMGenerator | null = null;
    let roomEnv: RoomEnvironment | null = null;
    let envRT: THREE.WebGLRenderTarget | null = null;
    const prevEnv = scene.environment;

    try {
      pmrem = new THREE.PMREMGenerator(gl);
      pmrem.compileEquirectangularShader();
      roomEnv = new RoomEnvironment();
      envRT = pmrem.fromScene(roomEnv, 0.04);
      scene.environment = envRT.texture;
    } catch {
      // Older mobile GL drivers may not support PMREM float render targets;
      // fall back cleanly to the calibrated 3-point + hemisphere studio rig.
    }

    return () => {
      if (envRT && scene.environment === envRT.texture) {
        scene.environment = prevEnv;
      }
      envRT?.dispose();
      roomEnv?.dispose();
      pmrem?.dispose();
    };
  }, [gl, scene]);

  return (
    <>
      {/* Hemisphere ambient bounce: crisp studio sky over grounded neutral floor */}
      <hemisphereLight args={['#f3f6fb', '#3b3f4a', 0.55]} />

      {/* Warm key softbox (casts soft shadow onto body, garments, and studio floor) */}
      <directionalLight
        color="#fff6ec"
        intensity={2.2}
        position={[2.4, 3.8, 3.2]}
        castShadow
        shadow-mapSize={[1024, 1024]}
        shadow-bias={-0.0004}
        shadow-normalBias={0.02}
        shadow-camera-left={-1.4}
        shadow-camera-right={1.4}
        shadow-camera-top={1.4}
        shadow-camera-bottom={-1.4}
        shadow-camera-near={0.5}
        shadow-camera-far={10}
      />

      {/* Cool studio fill light */}
      <directionalLight color="#dce9ff" intensity={0.85} position={[-2.6, 2.0, 2.2]} />

      {/* Crisp back rim light to separate silhouette from cyclorama */}
      <directionalLight color="#ffffff" intensity={1.15} position={[-0.6, 2.8, -3.0]} />

      {/* Grounded contact-shadow catcher disc at y = -0.88 */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.879, 0]} receiveShadow>
        <circleGeometry args={[1.35, 48]} />
        <shadowMaterial transparent opacity={0.26} />
      </mesh>

      {/* Subtle studio plinth base + hairline ring */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.882, 0]} receiveShadow>
        <circleGeometry args={[0.72, 48]} />
        <meshStandardMaterial color={palette.plinthFill} roughness={0.94} metalness={0.0} />
      </mesh>
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.88, 0]}>
        <ringGeometry args={[0.7, 0.725, 48]} />
        <meshBasicMaterial color={palette.plinthRing} transparent opacity={0.65} />
      </mesh>
    </>
  );
}

import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  PanResponder,
  PixelRatio,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { Canvas, useFrame } from '@react-three/fiber/native';
import * as THREE from 'three';
import {
  createPlaceholderAnnyBodyGroup,
  createPlaceholderGarmentGroup,
  disposeObject3D,
  loadGltfFromUri,
} from './gltfLoader';
import {
  inferMaterialRole,
  setObjectWireframe,
  upgradeLoadedMaterials,
} from './materials';
import StudioLighting, { STUDIO_THEME_COLORS } from './StudioLighting';
import type {
  AvatarMeshSource,
  AvatarSceneProps,
  FpsSample,
  GarmentLayerMesh,
  StudioTheme,
} from './types';

interface RotationRef {
  rotY: number;
  rotX: number;
  zoom: number;
}

interface TurntableRigProps {
  rotationRef: React.MutableRefObject<RotationRef>;
  autoRotate: boolean;
  onFpsUpdate?: (sample: FpsSample) => void;
  children: React.ReactNode;
}

function TurntableRig({
  rotationRef,
  autoRotate,
  onFpsUpdate,
  children,
}: TurntableRigProps) {
  const groupRef = useRef<THREE.Group>(null);
  const frameCountRef = useRef(0);
  const elapsedRef = useRef(0);

  useFrame((state, delta) => {
    // NaN guard: non-finite delta/rotation propagates into GL native layer
    // and hard-crashes EXGL on device (uncatchable by JS). Sanitize first.
    if (!Number.isFinite(delta)) delta = 0.016;
    if (!Number.isFinite(rotationRef.current.rotY)) rotationRef.current.rotY = 0;
    if (!Number.isFinite(rotationRef.current.rotX)) rotationRef.current.rotX = 0.08;
    if (!Number.isFinite(state.camera.position.z)) state.camera.position.z = 2.7;

    if (autoRotate) {
      rotationRef.current.rotY += delta * 0.55;
    }

    if (groupRef.current) {
      groupRef.current.rotation.y = rotationRef.current.rotY;
      groupRef.current.rotation.x = rotationRef.current.rotX;
    }

    const targetZ = rotationRef.current.zoom;
    if (Math.abs(state.camera.position.z - targetZ) > 0.005) {
      state.camera.position.z += (targetZ - state.camera.position.z) * 0.2;
      state.camera.lookAt(0, 0, 0);
    }

    if (onFpsUpdate) {
      frameCountRef.current += 1;
      elapsedRef.current += delta;
      if (elapsedRef.current >= 0.5 && frameCountRef.current > 0) {
        const fps = Math.round(frameCountRef.current / elapsedRef.current);
        if (Number.isFinite(fps)) {
          const frameTimeMs = Number(
            ((elapsedRef.current / frameCountRef.current) * 1000).toFixed(1)
          );
          onFpsUpdate({
            fps,
            frameTimeMs,
            meetsM4bTarget: fps >= 28,
          });
        }
        frameCountRef.current = 0;
        elapsedRef.current = 0;
      }
    }
  });

  return <group ref={groupRef}>{children}</group>;
}

function BodyMeshNode({
  source,
  wireframe,
  onError,
  onLoadingChange,
}: {
  source?: AvatarMeshSource | null;
  wireframe: boolean;
  onError?: (msg: string) => void;
  onLoadingChange?: (loading: boolean) => void;
}) {
  const [loadedGroup, setLoadedGroup] = useState<THREE.Group | null>(null);
  const wireframeRef = useRef(wireframe);
  wireframeRef.current = wireframe;

  const fallbackGroup = useMemo(() => {
    const grp = createPlaceholderAnnyBodyGroup(source?.color, wireframe);
    upgradeLoadedMaterials(grp, wireframe, 'skin');
    return grp;
  }, [source?.color, wireframe]);

  useEffect(() => {
    return () => disposeObject3D(fallbackGroup);
  }, [fallbackGroup]);

  useEffect(() => {
    let cancelled = false;
    const uri = source?.uri;
    if (!uri) {
      setLoadedGroup(null);
      return;
    }

    onLoadingChange?.(true);
    loadGltfFromUri(uri)
      .then((group) => {
        if (cancelled) {
          disposeObject3D(group);
          return;
        }
        // Upgrade loaded GLB meshes to calibrated studio PBR materials (unchanged control geometry)
        upgradeLoadedMaterials(group, wireframeRef.current, 'skin');
        setLoadedGroup((prev) => {
          disposeObject3D(prev);
          return group;
        });
      })
      .catch((err) => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : 'Failed to load body GLB';
          onError?.(msg);
          setLoadedGroup(null);
        }
      })
      .finally(() => {
        if (!cancelled) onLoadingChange?.(false);
      });

    return () => {
      cancelled = true;
    };
  }, [source?.uri, onError, onLoadingChange]);

  useEffect(() => {
    setObjectWireframe(loadedGroup, wireframe);
  }, [loadedGroup, wireframe]);

  useEffect(() => {
    return () => disposeObject3D(loadedGroup);
  }, [loadedGroup]);

  return <primitive object={loadedGroup ?? fallbackGroup} />;
}

function GarmentMeshNode({
  garment,
  wireframe,
  onError,
}: {
  garment: GarmentLayerMesh;
  wireframe: boolean;
  onError?: (msg: string) => void;
}) {
  const [loadedGroup, setLoadedGroup] = useState<THREE.Group | null>(null);
  const wireframeRef = useRef(wireframe);
  wireframeRef.current = wireframe;

  const garmentRole = useMemo(
    () => inferMaterialRole(`${garment.category} ${garment.name}`, 'garment'),
    [garment.category, garment.name]
  );

  const fallbackGroup = useMemo(() => {
    const grp = createPlaceholderGarmentGroup(garment, wireframe);
    upgradeLoadedMaterials(grp, wireframe, garmentRole);
    return grp;
  }, [garment, wireframe, garmentRole]);

  useEffect(() => {
    return () => disposeObject3D(fallbackGroup);
  }, [fallbackGroup]);

  useEffect(() => {
    let cancelled = false;
    if (!garment.uri) {
      setLoadedGroup(null);
      return;
    }

    loadGltfFromUri(garment.uri)
      .then((group) => {
        if (cancelled) {
          disposeObject3D(group);
          return;
        }
        upgradeLoadedMaterials(group, wireframeRef.current, garmentRole);
        group.traverse((child) => {
          const mesh = child as THREE.Mesh;
          if (mesh.isMesh) {
            mesh.renderOrder = garment.layerOrder;
          }
        });
        setLoadedGroup((prev) => {
          disposeObject3D(prev);
          return group;
        });
      })
      .catch((err) => {
        if (!cancelled) {
          const msg = err instanceof Error ? err.message : `Failed to load garment ${garment.name}`;
          onError?.(msg);
          setLoadedGroup(null);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [garment.uri, garment.layerOrder, garment.name, garmentRole, onError]);

  useEffect(() => {
    setObjectWireframe(loadedGroup, wireframe);
  }, [loadedGroup, wireframe]);

  useEffect(() => {
    return () => disposeObject3D(loadedGroup);
  }, [loadedGroup]);

  return <primitive object={loadedGroup ?? fallbackGroup} />;
}

/**
 * Interactive 3D Avatar Scene powered by `expo-gl` + `@react-three/fiber/native`.
 *
 * Foundation for MVP-PLAN.md gates:
 * - M4a: Anny body `.glb` loads cleanly and rotates smoothly on a real device
 * - M4b: Multi-garment draped `.glb` layers render in deterministic order at ~30fps
 */
export default function AvatarScene({
  bodyMesh,
  garmentMeshes = [],
  autoRotate = false,
  wireframe = false,
  studioTheme,
  onStudioThemeChange,
  backgroundColor,
  onFpsUpdate,
  onLoadError,
  style,
}: AvatarSceneProps) {
  const [loadingMesh, setLoadingMesh] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [internalTheme, setInternalTheme] = useState<StudioTheme>(studioTheme ?? 'light');
  const rotationRef = useRef<RotationRef>({ rotY: 0, rotX: 0.08, zoom: 2.7 });
  const dragStartRef = useRef<{ rotY: number; rotX: number }>({ rotY: 0, rotX: 0.08 });

  useEffect(() => {
    if (studioTheme !== undefined) {
      setInternalTheme(studioTheme);
    }
  }, [studioTheme]);

  const activeTheme: StudioTheme = studioTheme ?? internalTheme;
  const resolvedBg = backgroundColor ?? STUDIO_THEME_COLORS[activeTheme].background;
  const isLightTheme = activeTheme === 'light';

  const toggleStudioTheme = () => {
    const next: StudioTheme = activeTheme === 'light' ? 'dark' : 'light';
    setInternalTheme(next);
    onStudioThemeChange?.(next);
  };

  // Deterministic inner-to-outer garment layer ordering (mirrors spike/m3_compose.py)
  const orderedGarments = useMemo(
    () =>
      garmentMeshes
        .filter((g) => g.visible !== false)
        .sort((a, b) => a.layerOrder - b.layerOrder || a.id.localeCompare(b.id)),
    [garmentMeshes]
  );

  const handleError = React.useCallback(
    (msg: string) => {
      setErrorText(msg);
      onLoadError?.(msg);
    },
    [onLoadError]
  );

  const panResponder = useMemo(
    () =>
      PanResponder.create({
        onStartShouldSetPanResponder: () => true,
        onMoveShouldSetPanResponder: () => true,
        onPanResponderGrant: () => {
          dragStartRef.current = {
            rotY: rotationRef.current.rotY,
            rotX: rotationRef.current.rotX,
          };
        },
        onPanResponderMove: (_evt, gestureState) => {
          rotationRef.current.rotY = dragStartRef.current.rotY + gestureState.dx * 0.012;
          // Wider vertical range (full ±π) so flip controls and drag coexist
          const nextX = dragStartRef.current.rotX + gestureState.dy * 0.008;
          rotationRef.current.rotX = Math.max(-Math.PI, Math.min(Math.PI, nextX));
        },
      }),
    []
  );

  const adjustZoom = (delta: number) => {
    rotationRef.current.zoom = Math.max(1.4, Math.min(5.0, rotationRef.current.zoom + delta));
  };

  const resetCamera = () => {
    rotationRef.current = { rotY: 0, rotX: 0.08, zoom: 2.7 };
  };

  // Manual orientation corrections (belt-and-suspenders for capture-geometry issues)
  const flipVertical = () => {
    rotationRef.current.rotX = rotationRef.current.rotX + Math.PI;
  };

  const yawQuarter = () => {
    rotationRef.current.rotY = rotationRef.current.rotY + Math.PI / 2;
  };

  return (
    <View style={[styles.container, { backgroundColor: resolvedBg }, style]}>
      <View style={styles.canvasWrap} {...panResponder.panHandlers}>
        <Canvas
          shadows
          camera={{ position: [0, 0.1, 2.7], fov: 42 }}
          gl={{
            antialias: true,
            toneMapping: THREE.ACESFilmicToneMapping,
            toneMappingExposure: 1.05,
            outputColorSpace: THREE.SRGBColorSpace,
          }}
          onCreated={({ setDpr }) => {
            // Clamp native DPR to [1, 2] to keep fill-rate >= 28fps on 3x Retina devices
            const clampedDpr = Math.max(1, Math.min(2, PixelRatio.get()));
            setDpr(clampedDpr);
          }}
        >
          <color attach="background" args={[resolvedBg]} />
          <StudioLighting theme={activeTheme} />

          <TurntableRig
            rotationRef={rotationRef}
            autoRotate={autoRotate}
            onFpsUpdate={onFpsUpdate}
          >
            <BodyMeshNode
              source={bodyMesh}
              wireframe={wireframe}
              onError={handleError}
              onLoadingChange={setLoadingMesh}
            />
            {orderedGarments.map((garment) => (
              <GarmentMeshNode
                key={garment.id}
                garment={garment}
                wireframe={wireframe}
                onError={handleError}
              />
            ))}
          </TurntableRig>
        </Canvas>
      </View>

      {loadingMesh && (
        <View style={styles.overlayBadge}>
          <ActivityIndicator size="small" color="#38BDF8" />
          <Text style={styles.overlayText}>Loading GLB...</Text>
        </View>
      )}

      {errorText && (
        <View style={styles.errorBanner}>
          <Text style={styles.errorText} numberOfLines={2}>
            {errorText}
          </Text>
          <TouchableOpacity onPress={() => setErrorText(null)}>
            <Text style={styles.errorDismiss}>Dismiss</Text>
          </TouchableOpacity>
        </View>
      )}

      <View style={styles.controlsRow}>
        <Text style={[styles.hintText, isLightTheme && styles.hintTextLight]}>Drag to rotate</Text>
        <View style={styles.controlButtons}>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={toggleStudioTheme}
            accessibilityLabel="Toggle studio backdrop theme"
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>
              {isLightTheme ? 'Dark' : 'Light'}
            </Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={() => adjustZoom(-0.35)}
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>+</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={() => adjustZoom(0.35)}
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>−</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={resetCamera}
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>Reset</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={flipVertical}
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>Flip</Text>
          </TouchableOpacity>
          <TouchableOpacity
            style={[styles.ctrlBtn, isLightTheme && styles.ctrlBtnLight]}
            onPress={yawQuarter}
          >
            <Text style={[styles.ctrlBtnText, isLightTheme && styles.ctrlBtnTextLight]}>Yaw</Text>
          </TouchableOpacity>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    width: '100%',
    height: 360,
    borderRadius: 12,
    overflow: 'hidden',
    position: 'relative',
  },
  canvasWrap: {
    flex: 1,
  },
  overlayBadge: {
    position: 'absolute',
    top: 12,
    left: 12,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(17, 19, 24, 0.85)',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  overlayText: {
    color: '#E5E7EB',
    fontSize: 12,
    fontWeight: '600',
  },
  errorBanner: {
    position: 'absolute',
    top: 12,
    left: 12,
    right: 12,
    backgroundColor: 'rgba(185, 28, 28, 0.92)',
    padding: 10,
    borderRadius: 8,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  errorText: {
    color: '#FFFFFF',
    fontSize: 12,
    flex: 1,
  },
  errorDismiss: {
    color: '#FDE68A',
    fontSize: 12,
    fontWeight: '700',
  },
  controlsRow: {
    position: 'absolute',
    bottom: 10,
    left: 12,
    right: 12,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  hintText: {
    color: '#9CA3AF',
    fontSize: 12,
  },
  hintTextLight: {
    color: '#4B5563',
  },
  controlButtons: {
    flexDirection: 'row',
    gap: 5,
  },
  ctrlBtn: {
    backgroundColor: 'rgba(31, 36, 48, 0.85)',
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: 6,
    borderWidth: 1,
    borderColor: '#374151',
  },
  ctrlBtnLight: {
    backgroundColor: 'rgba(255, 255, 255, 0.88)',
    borderColor: '#CBD2DF',
  },
  ctrlBtnText: {
    color: '#F9FAFB',
    fontSize: 12,
    fontWeight: '600',
  },
  ctrlBtnTextLight: {
    color: '#1F2937',
  },
});

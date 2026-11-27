import React, { useCallback, useMemo, useState } from 'react';
import {
  Image,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { AvatarScene, type FpsSample, type GarmentLayerMesh } from '../../lib/rendering3d';

// Static manifest synced from Colab runs in spike/exports/manifest.json
import spikeExportsManifest from '../../spike/exports/manifest.json';

interface GateExportRecord {
  gate_id: string;
  status: 'pass' | 'fail' | 'synthetic_ok' | 'pending' | string;
  summary: string;
  updated_at?: string;
  artifacts?: Record<string, string>;
  metrics?: Record<string, unknown>;
}

interface SpikeManifest {
  schema_version: number;
  updated_at: string | null;
  notes?: string;
  gates: Record<string, GateExportRecord>;
}

interface GateDefinition {
  id: string;
  name: string;
  visualCheck: string;
  hardGate?: boolean;
  numericNote?: string;
}

const MVP_GATES: GateDefinition[] = [
  {
    id: 'M0a',
    name: 'SAM 3D Body Bring-Up',
    visualCheck: 'Cleanly rendered 3D MHR body mesh from 1 public test photo (Drive-cached weights).',
  },
  {
    id: 'M0b',
    name: 'MHR-to-Anny Conversion',
    visualCheck: 'Anny-topology mesh side-by-side with M0a MHR mesh (~10mm benchmark).',
  },
  {
    id: 'M0c',
    name: 'Clad-Body Measurements',
    visualCheck: 'Anny mesh with colored ISO 8559-1 bands + chest/waist/hips callouts.',
  },
  {
    id: 'M1a',
    name: '3-Subject Capture & Recon',
    visualCheck: '3-panel sheet pairing each subject photo beside their Anny render.',
  },
  {
    id: 'M1b',
    name: 'Measurement Tuning vs. Tape',
    visualCheck: 'Before/after overlay renders showing natural fit correction.',
    hardGate: true,
    numericNote: '⚠️ MAE < 2.0 cm vs. tape',
  },
  {
    id: 'M2a',
    name: 'Single-Garment Drape (1 Pose)',
    visualCheck: 'Stock garment draped cleanly on tuned Anny body (no clipping/floating; <$0.05, <2m).',
  },
  {
    id: 'M2b',
    name: '4-Pose Drape Sweep',
    visualCheck: '4-pose contact sheet following body naturally across poses.',
  },
  {
    id: 'M3a',
    name: '2-Garment Layering (Tee + Pants)',
    visualCheck: 'Clean waist tuck/overlap and seam junctions without clipping.',
  },
  {
    id: 'M3b',
    name: '3-Garment Stack & Determinism',
    visualCheck: 'Jacket occludes tee+pants AND re-render diff frame is solid black.',
    hardGate: true,
  },
  {
    id: 'M4a',
    name: 'Anny Body in expo-gl on Phone',
    visualCheck: 'Tuned Anny GLB renders and rotates smoothly on a real device.',
  },
  {
    id: 'M4b',
    name: 'Dressed Avatar on Phone + FPS',
    visualCheck: 'Layered draped avatar rotates cleanly on mid-range device.',
    numericNote: '⚠️ ~30 fps interactive rotation',
  },
  {
    id: 'M5',
    name: 'End-to-End Vertical Slice',
    visualCheck: 'Final share-image artifact + timing/cost log (<$0.10/subject) in SPIKE-REPORT.md.',
  },
];

const DEFAULT_LAYERS: GarmentLayerMesh[] = [
  { id: 'layer-pants', name: 'Pants', category: 'pants', layerOrder: 1, color: '#334155', visible: true },
  { id: 'layer-tee', name: 'Crew Tee', category: 'tee', layerOrder: 2, color: '#3b82f6', visible: true },
  { id: 'layer-jacket', name: 'Jacket', category: 'jacket', layerOrder: 3, color: '#92400e', visible: false },
];

type TabMode = 'gates' | 'viewer3d';

function statusBadgeColors(status: string): { bg: string; fg: string; label: string } {
  switch (status) {
    case 'pass':
      return { bg: '#DCFCE7', fg: '#166534', label: 'PASS' };
    case 'synthetic_ok':
      return { bg: '#E0F2FE', fg: '#075985', label: 'SYNTHETIC' };
    case 'fail':
      return { bg: '#FEE2E2', fg: '#991B1B', label: 'FAIL' };
    default:
      return { bg: '#F3F4F6', fg: '#4B5563', label: 'PENDING' };
  }
}

/**
 * Dev-only screen (__DEV__ gated) showing MVP-PLAN.md sub-gate results from
 * `spike/exports/manifest.json` and an interactive M4a/M4b 3D AvatarScene viewer.
 */
export default function SpikeGateScreen() {
  const [activeTab, setActiveTab] = useState<TabMode>('gates');
  const [manifest, setManifest] = useState<SpikeManifest>(spikeExportsManifest as SpikeManifest);
  const [manifestUrl, setManifestUrl] = useState('');
  const [syncMessage, setSyncMessage] = useState<string | null>(null);

  // M4a/M4b 3D viewer state
  const [bodyGlbUri, setBodyGlbUri] = useState('');
  const [layers, setLayers] = useState<GarmentLayerMesh[]>(DEFAULT_LAYERS);
  const [wireframe, setWireframe] = useState(false);
  const [autoRotate, setAutoRotate] = useState(true);
  const [fpsSample, setFpsSample] = useState<FpsSample | null>(null);

  const passedCount = useMemo(() => {
    return MVP_GATES.filter((g) => manifest.gates?.[g.id]?.status === 'pass').length;
  }, [manifest]);

  const handleRefreshManifest = useCallback(async () => {
    if (!manifestUrl.trim()) {
      setManifest(spikeExportsManifest as SpikeManifest);
      setSyncMessage('Reloaded bundled spike/exports/manifest.json');
      return;
    }
    try {
      const res = await fetch(manifestUrl.trim());
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const json = (await res.json()) as SpikeManifest;
      setManifest(json);
      setSyncMessage(`Loaded remote manifest (${Object.keys(json.gates || {}).length} gates)`);
    } catch (err) {
      setSyncMessage(
        `Manifest load failed: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }, [manifestUrl]);

  const toggleLayer = useCallback((id: string) => {
    setLayers((prev) =>
      prev.map((item) => (item.id === id ? { ...item, visible: !item.visible } : item))
    );
  }, []);

  if (!__DEV__) {
    return (
      <View style={styles.disabledContainer}>
        <Text style={styles.disabledText}>SpikeGateScreen is available in __DEV__ builds only.</Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>Feasibility Spike Gates (DEV)</Text>
        <Text style={styles.subtitle}>
          MVP-PLAN.md • {passedCount}/{MVP_GATES.length} gates passed
        </Text>
      </View>

      <View style={styles.tabRow}>
        <TouchableOpacity
          style={[styles.tabBtn, activeTab === 'gates' && styles.tabBtnActive]}
          onPress={() => setActiveTab('gates')}
        >
          <Text style={[styles.tabBtnText, activeTab === 'gates' && styles.tabBtnTextActive]}>
            Gates & Exports
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabBtn, activeTab === 'viewer3d' && styles.tabBtnActive]}
          onPress={() => setActiveTab('viewer3d')}
        >
          <Text style={[styles.tabBtnText, activeTab === 'viewer3d' && styles.tabBtnTextActive]}>
            3D Viewer (M4a/M4b)
          </Text>
        </TouchableOpacity>
      </View>

      {activeTab === 'viewer3d' ? (
        <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
          <View style={styles.fpsHeader}>
            <Text style={styles.sectionTitle}>expo-gl / react-three-fiber</Text>
            <View
              style={[
                styles.fpsBadge,
                {
                  backgroundColor: fpsSample?.meetsM4bTarget ? '#DCFCE7' : '#FEF3C7',
                },
              ]}
            >
              <Text
                style={[
                  styles.fpsBadgeText,
                  { color: fpsSample?.meetsM4bTarget ? '#166534' : '#92400E' },
                ]}
              >
                {fpsSample
                  ? `${fpsSample.fps} fps (${fpsSample.frameTimeMs} ms)`
                  : 'Measuring FPS...'}
              </Text>
            </View>
          </View>

          <AvatarScene
            bodyMesh={{ uri: bodyGlbUri.trim() || null, label: 'Tuned Anny Body' }}
            garmentMeshes={layers}
            autoRotate={autoRotate}
            wireframe={wireframe}
            onFpsUpdate={setFpsSample}
          />

          <View style={styles.card}>
            <Text style={styles.cardTitle}>Garment Layers (M4a body-only vs M4b dressed)</Text>
            {layers.map((layer) => (
              <View key={layer.id} style={styles.switchRow}>
                <Text style={styles.switchLabel}>
                  L{layer.layerOrder}: {layer.name} ({layer.category})
                </Text>
                <Switch value={Boolean(layer.visible)} onValueChange={() => toggleLayer(layer.id)} />
              </View>
            ))}
            <View style={styles.divider} />
            <View style={styles.switchRow}>
              <Text style={styles.switchLabel}>Auto-rotate turntable</Text>
              <Switch value={autoRotate} onValueChange={setAutoRotate} />
            </View>
            <View style={styles.switchRow}>
              <Text style={styles.switchLabel}>Wireframe inspection</Text>
              <Switch value={wireframe} onValueChange={setWireframe} />
            </View>
          </View>

          <View style={styles.card}>
            <Text style={styles.cardTitle}>Load Exported GLB URI (from spike/exports/)</Text>
            <TextInput
              style={styles.input}
              placeholder="https://.../anny_tuned.glb or file://..."
              placeholderTextColor="#9CA3AF"
              value={bodyGlbUri}
              onChangeText={setBodyGlbUri}
              autoCapitalize="none"
              autoCorrect={false}
            />
            <Text style={styles.helperText}>
              Leave blank to test interactive rotation & FPS with the built-in Anny placeholder rig.
            </Text>
          </View>
        </ScrollView>
      ) : (
        <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Manifest Source (`spike/exports/manifest.json`)</Text>
            <View style={styles.urlRow}>
              <TextInput
                style={[styles.input, { flex: 1, marginBottom: 0 }]}
                placeholder="Optional remote manifest.json URL"
                placeholderTextColor="#9CA3AF"
                value={manifestUrl}
                onChangeText={setManifestUrl}
                autoCapitalize="none"
                autoCorrect={false}
              />
              <TouchableOpacity style={styles.syncBtn} onPress={handleRefreshManifest}>
                <Text style={styles.syncBtnText}>Sync</Text>
              </TouchableOpacity>
            </View>
            {syncMessage && <Text style={styles.helperText}>{syncMessage}</Text>}
            <Text style={styles.helperText}>
              Last updated: {manifest.updated_at || 'No Colab runs recorded yet'}
            </Text>
          </View>

          {MVP_GATES.map((gate) => {
            const record = manifest.gates?.[gate.id];
            const badge = statusBadgeColors(record?.status || 'pending');
            const previewPath = record?.artifacts?.preview_image;
            const isRemoteImage =
              typeof previewPath === 'string' &&
              (previewPath.startsWith('http://') ||
                previewPath.startsWith('https://') ||
                previewPath.startsWith('file://'));

            return (
              <View key={gate.id} style={styles.gateCard}>
                <View style={styles.gateTopRow}>
                  <View style={styles.gateTitleWrap}>
                    <Text style={styles.gateId}>{gate.id}</Text>
                    <Text style={styles.gateName}>{gate.name}</Text>
                  </View>
                  <View style={[styles.badge, { backgroundColor: badge.bg }]}>
                    <Text style={[styles.badgeText, { color: badge.fg }]}>{badge.label}</Text>
                  </View>
                </View>

                <View style={styles.tagsRow}>
                  {gate.hardGate && (
                    <View style={styles.hardGateTag}>
                      <Text style={styles.hardGateTagText}>⭐ HARD GO/NO-GO</Text>
                    </View>
                  )}
                  {gate.numericNote && (
                    <View style={styles.numericTag}>
                      <Text style={styles.numericTagText}>{gate.numericNote}</Text>
                    </View>
                  )}
                </View>

                <Text style={styles.visualCheckText}>{gate.visualCheck}</Text>

                {record?.summary && (
                  <Text style={styles.summaryText}>Result: {record.summary}</Text>
                )}

                {previewPath && (
                  <View style={styles.artifactBox}>
                    <Text style={styles.artifactLabel}>Artifact: spike/exports/{previewPath}</Text>
                    {isRemoteImage && (
                      <Image
                        source={{ uri: previewPath }}
                        style={styles.previewImage}
                        resizeMode="contain"
                      />
                    )}
                  </View>
                )}
              </View>
            );
          })}
        </ScrollView>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#F8FAFC',
  },
  disabledContainer: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    padding: 24,
  },
  disabledText: {
    color: '#64748B',
    fontSize: 15,
    textAlign: 'center',
  },
  header: {
    paddingHorizontal: 16,
    paddingTop: 14,
    paddingBottom: 10,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  title: {
    fontSize: 20,
    fontWeight: '700',
    color: '#0F172A',
  },
  subtitle: {
    fontSize: 13,
    color: '#64748B',
    marginTop: 2,
  },
  tabRow: {
    flexDirection: 'row',
    padding: 12,
    gap: 8,
    backgroundColor: '#FFFFFF',
  },
  tabBtn: {
    flex: 1,
    paddingVertical: 10,
    borderRadius: 8,
    backgroundColor: '#F1F5F9',
    alignItems: 'center',
  },
  tabBtnActive: {
    backgroundColor: '#0F172A',
  },
  tabBtnText: {
    fontSize: 14,
    fontWeight: '600',
    color: '#475569',
  },
  tabBtnTextActive: {
    color: '#FFFFFF',
  },
  scroll: {
    flex: 1,
  },
  scrollContent: {
    padding: 14,
    gap: 12,
    paddingBottom: 36,
  },
  fpsHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  sectionTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: '#0F172A',
  },
  fpsBadge: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
  },
  fpsBadgeText: {
    fontSize: 12,
    fontWeight: '700',
  },
  card: {
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    padding: 14,
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  cardTitle: {
    fontSize: 14,
    fontWeight: '700',
    color: '#0F172A',
    marginBottom: 10,
  },
  switchRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 6,
  },
  switchLabel: {
    fontSize: 14,
    color: '#334155',
  },
  divider: {
    height: 1,
    backgroundColor: '#E2E8F0',
    marginVertical: 8,
  },
  urlRow: {
    flexDirection: 'row',
    gap: 8,
    alignItems: 'center',
  },
  input: {
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    fontSize: 13,
    color: '#0F172A',
    backgroundColor: '#F8FAFC',
    marginBottom: 6,
  },
  syncBtn: {
    backgroundColor: '#2563EB',
    paddingHorizontal: 14,
    paddingVertical: 9,
    borderRadius: 8,
  },
  syncBtnText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '700',
  },
  helperText: {
    fontSize: 12,
    color: '#64748B',
    marginTop: 4,
  },
  gateCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    padding: 14,
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  gateTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
  },
  gateTitleWrap: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    flex: 1,
  },
  gateId: {
    fontSize: 13,
    fontWeight: '800',
    color: '#2563EB',
    backgroundColor: '#EFF6FF',
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  gateName: {
    fontSize: 15,
    fontWeight: '700',
    color: '#0F172A',
    flexShrink: 1,
  },
  badge: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 999,
  },
  badgeText: {
    fontSize: 11,
    fontWeight: '800',
  },
  tagsRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
    marginTop: 6,
  },
  hardGateTag: {
    backgroundColor: '#FEF3C7',
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  hardGateTagText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#92400E',
  },
  numericTag: {
    backgroundColor: '#F1F5F9',
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  numericTagText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#334155',
  },
  visualCheckText: {
    fontSize: 13,
    color: '#475569',
    marginTop: 8,
    lineHeight: 18,
  },
  summaryText: {
    fontSize: 12,
    color: '#0F766E',
    fontWeight: '600',
    marginTop: 6,
  },
  artifactBox: {
    marginTop: 8,
    padding: 8,
    borderRadius: 8,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  artifactLabel: {
    fontSize: 11,
    color: '#475569',
  },
  previewImage: {
    width: '100%',
    height: 180,
    marginTop: 8,
    borderRadius: 6,
    backgroundColor: '#111318',
  },
});

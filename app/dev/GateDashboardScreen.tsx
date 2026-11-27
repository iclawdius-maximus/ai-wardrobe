import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { Image as ExpoImage } from 'expo-image';
import * as ImagePicker from 'expo-image-picker';
import { useAuth } from '../../lib/authContext';
import { AvatarScene, type FpsSample } from '../../lib/rendering3d';
import {
  SPIKE_GATES,
  SPIKE_GATE_MAP,
  createSpikeJob,
  fetchMeasurementsJson,
  getM2DrapeCompletion,
  isM2Gate,
  isSpikeDevEnabled,
  listSpikeGates,
  listSpikeJobs,
  setSpikeGateStatus,
  uploadSpikePhoto,
  type DrapePoseArtifact,
  type MeasurementsSummary,
  type SpikeArtifactUrls,
  type SpikeGateId,
  type SpikeGateRow,
  type SpikeJobRow,
  type TapeMeasurements,
} from '../../lib/spike';

type DashboardTab = 'gates' | 'capture' | 'results';

type MeshChoiceKey = 'primary_glb' | 'mhr_glb' | 'anny_glb' | 'tuned_glb' | 'dressed_glb' | 'drape_glb';

const MESH_CHOICES: Array<{ key: MeshChoiceKey; label: string }> = [
  { key: 'primary_glb', label: 'Primary' },
  { key: 'mhr_glb', label: 'MHR' },
  { key: 'anny_glb', label: 'Anny' },
  { key: 'tuned_glb', label: 'Tuned' },
  { key: 'dressed_glb', label: 'Dressed' },
  { key: 'drape_glb', label: 'Drape' },
];

const SUBJECT_PRESETS = ['public_test', 'subject_01', 'subject_02', 'subject_03'];

function parseOptionalCm(raw: string): number | undefined {
  const cleaned = raw.trim().replace(',', '.');
  if (!cleaned) return undefined;
  const val = Number(cleaned);
  return Number.isFinite(val) && val > 0 ? val : undefined;
}

function formatElapsed(isoStart: string, isoEnd?: string | null): string {
  const start = new Date(isoStart).getTime();
  const end = isoEnd ? new Date(isoEnd).getTime() : Date.now();
  const secs = Math.max(0, Math.round((end - start) / 1000));
  if (secs < 60) return `${secs}s`;
  const mins = Math.floor(secs / 60);
  const rem = secs % 60;
  return `${mins}m ${rem}s`;
}

function getGateBadge(
  gateRow: SpikeGateRow | undefined,
  latestJob: SpikeJobRow | undefined
): { bg: string; fg: string; label: string } {
  if (gateRow?.status === 'confirmed') {
    return { bg: '#DCFCE7', fg: '#166534', label: 'CONFIRMED ✓' };
  }
  if (latestJob?.status === 'running') {
    return { bg: '#FEF3C7', fg: '#92400E', label: 'RUNNING' };
  }
  if (latestJob?.status === 'pending') {
    return { bg: '#E0E7FF', fg: '#3730A3', label: 'QUEUED' };
  }
  if (gateRow?.status === 'failed' || latestJob?.status === 'failed') {
    return { bg: '#FEE2E2', fg: '#991B1B', label: 'FAILED' };
  }
  if (gateRow?.status === 'ready_for_review' || latestJob?.status === 'complete') {
    return { bg: '#DBEAFE', fg: '#1E40AF', label: 'READY' };
  }
  return { bg: '#F1F5F9', fg: '#475569', label: 'PENDING' };
}

function getJobBadge(status: SpikeJobRow['status']): { bg: string; fg: string; label: string } {
  switch (status) {
    case 'complete':
      return { bg: '#DCFCE7', fg: '#166534', label: 'COMPLETE' };
    case 'running':
      return { bg: '#FEF3C7', fg: '#92400E', label: 'RUNNING' };
    case 'failed':
      return { bg: '#FEE2E2', fg: '#991B1B', label: 'FAILED' };
    default:
      return { bg: '#E0E7FF', fg: '#3730A3', label: 'PENDING' };
  }
}

function getPoseStatusBadge(
  status: DrapePoseArtifact['status']
): { bg: string; fg: string; label: string } {
  switch (status) {
    case 'complete':
      return { bg: '#DCFCE7', fg: '#166534', label: 'DONE' };
    case 'running':
      return { bg: '#FEF3C7', fg: '#92400E', label: 'DRAPING' };
    case 'failed':
      return { bg: '#FEE2E2', fg: '#991B1B', label: 'FAILED' };
    default:
      return { bg: '#F1F5F9', fg: '#475569', label: 'PENDING' };
  }
}

/**
 * Dev-only in-app Milestone Confirmation Surface (`M0a`–`M5`).
 *
 * Replaces manual Colab cell-running and Google Drive artifact dropping:
 * - Queues GPU pipeline jobs into Supabase `spike_jobs`
 * - Polls live worker progress
 * - Renders returned `.glb` meshes in `AvatarScene`, measurement JSON tables,
 *   and overlay PNGs via `expo-image`
 * - Persists PASS / CONFIRMED states in Supabase `spike_gates`
 */
export default function GateDashboardScreen() {
  const { session } = useAuth();
  const [activeTab, setActiveTab] = useState<DashboardTab>('gates');

  // Supabase state
  const [gatesMap, setGatesMap] = useState<Record<string, SpikeGateRow>>({});
  const [jobs, setJobs] = useState<SpikeJobRow[]>([]);
  const [loadingData, setLoadingData] = useState(true);
  const [dataError, setDataError] = useState<string | null>(null);
  const [updatingGate, setUpdatingGate] = useState<string | null>(null);

  // Capture & queue form state
  const [selectedGate, setSelectedGate] = useState<SpikeGateId>('M0a');
  const [subjectId, setSubjectId] = useState('public_test');
  const [photoUri, setPhotoUri] = useState<string | null>(null);
  const [chestInput, setChestInput] = useState('');
  const [waistInput, setWaistInput] = useState('');
  const [hipsInput, setHipsInput] = useState('');
  const [submitting, setSubmitting] = useState(false);

  // Result viewer state
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [meshChoice, setMeshChoice] = useState<MeshChoiceKey>('primary_glb');
  const [selectedDrapePose, setSelectedDrapePose] = useState<string | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [fpsSample, setFpsSample] = useState<FpsSample | null>(null);
  const [remoteMeasurements, setRemoteMeasurements] = useState<MeasurementsSummary | null>(null);

  const devEnabled = isSpikeDevEnabled();

  const refreshData = useCallback(async (silent = false) => {
    if (!silent) setLoadingData(true);
    try {
      const [fetchedGates, fetchedJobs] = await Promise.all([
        listSpikeGates(),
        listSpikeJobs(30),
      ]);
      setGatesMap(fetchedGates);
      setJobs(fetchedJobs);
      setDataError(null);
      setSelectedJobId((prev) => {
        if (prev && fetchedJobs.some((j) => j.id === prev)) return prev;
        return fetchedJobs[0]?.id ?? null;
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setDataError(msg);
    } finally {
      if (!silent) setLoadingData(false);
    }
  }, []);

  // Initial load
  useEffect(() => {
    if (!devEnabled) return;
    refreshData(false);
  }, [devEnabled, refreshData]);

  // Adaptive polling: every 4s while any job is active, every 15s when idle
  const hasActiveJob = useMemo(
    () => jobs.some((j) => j.status === 'pending' || j.status === 'running'),
    [jobs]
  );

  useEffect(() => {
    if (!devEnabled) return;
    const intervalMs = hasActiveJob ? 4000 : 15000;
    const timer = setInterval(() => {
      refreshData(true);
    }, intervalMs);
    return () => clearInterval(timer);
  }, [devEnabled, hasActiveJob, refreshData]);

  const latestJobByGate = useMemo(() => {
    const map: Partial<Record<SpikeGateId, SpikeJobRow>> = {};
    for (const job of jobs) {
      if (!map[job.gate]) {
        map[job.gate] = job;
      }
    }
    return map;
  }, [jobs]);

  const selectedJob = useMemo(
    () => jobs.find((j) => j.id === selectedJobId) ?? jobs[0] ?? null,
    [jobs, selectedJobId]
  );

  // Reset mesh & drape pose selection when switching jobs
  useEffect(() => {
    setMeshChoice('primary_glb');
    const firstPose =
      selectedJob?.artifact_urls?.drape?.poses?.find(
        (p) => p.status === 'complete' && Boolean(p.glb_url)
      )?.pose ?? null;
    setSelectedDrapePose(firstPose);
  }, [selectedJob?.id]);

  // Auto-select first completed drape pose as live poses finish
  useEffect(() => {
    const poses = selectedJob?.artifact_urls?.drape?.poses;
    if (!poses || poses.length === 0) return;
    const currentValid =
      selectedDrapePose &&
      poses.some((p) => p.pose === selectedDrapePose && Boolean(p.glb_url));
    if (!currentValid) {
      const firstReady = poses.find((p) => p.status === 'complete' && Boolean(p.glb_url));
      if (firstReady) {
        setSelectedDrapePose(firstReady.pose);
      }
    }
  }, [selectedJob?.artifact_urls?.drape?.poses, selectedDrapePose]);

  // Fallback fetch of measurements_json if measurements_summary wasn't inlined
  useEffect(() => {
    let cancelled = false;
    const artifacts = selectedJob?.artifact_urls;
    if (artifacts?.measurements_summary) {
      setRemoteMeasurements(artifacts.measurements_summary);
      return;
    }
    if (artifacts?.measurements_json) {
      fetchMeasurementsJson(artifacts.measurements_json).then((data) => {
        if (!cancelled) setRemoteMeasurements(data);
      });
    } else {
      setRemoteMeasurements(null);
    }
    return () => {
      cancelled = true;
    };
  }, [selectedJob?.id, selectedJob?.artifact_urls]);

  const confirmedCount = useMemo(
    () => SPIKE_GATES.filter((g) => gatesMap[g.id]?.status === 'confirmed').length,
    [gatesMap]
  );

  const activeJobsCount = useMemo(
    () => jobs.filter((j) => j.status === 'pending' || j.status === 'running').length,
    [jobs]
  );

  const openCaptureForGate = useCallback((gateId: SpikeGateId) => {
    setSelectedGate(gateId);
    setSubjectId(SPIKE_GATE_MAP[gateId].defaultSubjectId);
    setActiveTab('capture');
  }, []);

  const openResultForGate = useCallback(
    (gateId: SpikeGateId) => {
      const gateRow = gatesMap[gateId];
      const targetJob =
        (gateRow?.latest_job_id ? jobs.find((j) => j.id === gateRow.latest_job_id) : undefined) ||
        latestJobByGate[gateId];
      if (targetJob) {
        setSelectedJobId(targetJob.id);
      }
      setActiveTab('results');
    },
    [gatesMap, jobs, latestJobByGate]
  );

  const handlePickPhoto = useCallback(async (source: 'camera' | 'library') => {
    try {
      if (source === 'camera') {
        const perm = await ImagePicker.requestCameraPermissionsAsync();
        if (perm.status !== 'granted') {
          Alert.alert('Permission needed', 'Camera access is required to capture a test photo.');
          return;
        }
        const res = await ImagePicker.launchCameraAsync({
          mediaTypes: ['images'],
          allowsEditing: false,
          quality: 0.9,
        });
        if (!res.canceled && res.assets?.[0]?.uri) {
          setPhotoUri(res.assets[0].uri);
        }
      } else {
        const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
        if (perm.status !== 'granted') {
          Alert.alert('Permission needed', 'Photo library access is required to choose a photo.');
          return;
        }
        const res = await ImagePicker.launchImageLibraryAsync({
          mediaTypes: ['images'],
          allowsEditing: false,
          quality: 0.9,
        });
        if (!res.canceled && res.assets?.[0]?.uri) {
          setPhotoUri(res.assets[0].uri);
        }
      }
    } catch (err) {
      Alert.alert(
        'Photo picker error',
        err instanceof Error ? err.message : 'Unable to pick photo'
      );
    }
  }, []);

  const handleRunPipeline = useCallback(async () => {
    const gateDef = SPIKE_GATE_MAP[selectedGate];
    const trimmedSubject = subjectId.trim() || gateDef.defaultSubjectId;

    if (gateDef.requiresPhoto && !photoUri) {
      Alert.alert(
        'Photo recommended',
        `Gate ${selectedGate} expects a clothed subject photo. Take or pick a photo first.`
      );
      return;
    }

    const measurements: TapeMeasurements = {
      chest_cm: parseOptionalCm(chestInput),
      waist_cm: parseOptionalCm(waistInput),
      hips_cm: parseOptionalCm(hipsInput),
    };

    setSubmitting(true);
    try {
      let uploadedPhotoUrl: string | null = null;
      if (photoUri) {
        uploadedPhotoUrl = await uploadSpikePhoto(photoUri, trimmedSubject);
      }

      const createdJob = await createSpikeJob({
        subjectId: trimmedSubject,
        gate: selectedGate,
        photoUrl: uploadedPhotoUrl,
        measurements,
      });

      setJobs((prev) => [createdJob, ...prev]);
      setSelectedJobId(createdJob.id);
      setActiveTab('results');
    } catch (err) {
      Alert.alert(
        'Failed to start pipeline',
        err instanceof Error ? err.message : 'Unknown error'
      );
    } finally {
      setSubmitting(false);
    }
  }, [selectedGate, subjectId, photoUri, chestInput, waistInput, hipsInput]);

  const handleRetryJob = useCallback(async (job: SpikeJobRow) => {
    setSubmitting(true);
    try {
      const retried = await createSpikeJob({
        subjectId: job.subject_id,
        gate: job.gate,
        photoUrl: job.photo_url,
        measurements: job.measurements,
      });
      setJobs((prev) => [retried, ...prev]);
      setSelectedJobId(retried.id);
    } catch (err) {
      Alert.alert('Retry failed', err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }, []);

  const handleConfirmGate = useCallback(
    async (gateId: SpikeGateId, nextStatus: 'confirmed' | 'failed' | 'pending', job?: SpikeJobRow | null) => {
      setUpdatingGate(gateId);
      try {
        const updated = await setSpikeGateStatus({
          gate: gateId,
          status: nextStatus,
          job: job ?? latestJobByGate[gateId] ?? null,
          userId: session?.user?.id ?? null,
        });
        setGatesMap((prev) => ({ ...prev, [gateId]: updated }));
      } catch (err) {
        Alert.alert(
          'Gate update failed',
          err instanceof Error ? err.message : 'Unable to save gate state'
        );
      } finally {
        setUpdatingGate(null);
      }
    },
    [latestJobByGate, session?.user?.id]
  );

  const selectedDrape = selectedJob?.artifact_urls?.drape ?? null;
  const isSelectedJobM2 = Boolean(selectedJob && isM2Gate(selectedJob.gate));
  const selectedM2Completion = useMemo(
    () =>
      selectedJob
        ? getM2DrapeCompletion(selectedJob.gate, selectedJob, gatesMap[selectedJob.gate])
        : null,
    [selectedJob, gatesMap]
  );

  const drapePoseMeshes = useMemo(() => {
    const poses = selectedDrape?.poses ?? [];
    return poses.filter((p) => Boolean(p.glb_url));
  }, [selectedDrape?.poses]);

  const activeDrapePose = useMemo(() => {
    if (!selectedDrape?.poses?.length) return null;
    if (selectedDrapePose) {
      const match = selectedDrape.poses.find((p) => p.pose === selectedDrapePose);
      if (match) return match;
    }
    return selectedDrape.poses.find((p) => Boolean(p.glb_url)) ?? selectedDrape.poses[0] ?? null;
  }, [selectedDrape?.poses, selectedDrapePose]);

  const contactSheetUrl = useMemo(() => {
    const artifacts = selectedJob?.artifact_urls;
    if (!artifacts) return null;
    if (artifacts.drape?.contact_sheet_url) return artifacts.drape.contact_sheet_url;
    if (artifacts.contact_sheet_url) return artifacts.contact_sheet_url;
    const sheetOverlay = artifacts.overlays?.find((ov) =>
      /drape|contact sheet/i.test(ov.label)
    );
    return sheetOverlay?.url ?? null;
  }, [selectedJob?.artifact_urls]);

  // Resolve available GLB mesh URLs for the selected job
  const availableMeshes = useMemo(() => {
    const artifacts = selectedJob?.artifact_urls;
    if (!artifacts) return [];
    const seen = new Set<string>();
    const items: Array<{ key: MeshChoiceKey; label: string; uri: string }> = [];
    for (const choice of MESH_CHOICES) {
      const uri = artifacts[choice.key];
      if (typeof uri === 'string' && uri.length > 0 && !seen.has(uri)) {
        seen.add(uri);
        items.push({ key: choice.key, label: choice.label, uri });
      }
    }
    return items;
  }, [selectedJob?.artifact_urls]);

  const activeGlbUri = useMemo(() => {
    if (
      (meshChoice === 'primary_glb' || meshChoice === 'drape_glb') &&
      activeDrapePose?.glb_url
    ) {
      return activeDrapePose.glb_url;
    }
    const chosen = availableMeshes.find((m) => m.key === meshChoice);
    return chosen?.uri ?? activeDrapePose?.glb_url ?? availableMeshes[0]?.uri ?? null;
  }, [availableMeshes, meshChoice, activeDrapePose?.glb_url]);

  if (!devEnabled) {
    return (
      <View style={styles.disabledContainer}>
        <Text style={styles.disabledText}>
          GateDashboardScreen is available in dev and internal preview builds only.
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Top Status Bar */}
      <View style={styles.header}>
        <View style={styles.headerRow}>
          <View style={{ flex: 1 }}>
            <Text style={styles.title}>Spike Gate Dashboard</Text>
            <Text style={styles.subtitle}>
              {confirmedCount}/{SPIKE_GATES.length} gates confirmed
              {activeJobsCount > 0 ? ` · ${activeJobsCount} running` : ' · Worker idle'}
            </Text>
          </View>
          <TouchableOpacity style={styles.refreshBtn} onPress={() => refreshData(false)}>
            <Text style={styles.refreshBtnText}>Refresh</Text>
          </TouchableOpacity>
        </View>

        {dataError && (
          <View style={styles.schemaWarnBanner}>
            <Text style={styles.schemaWarnText} numberOfLines={3}>
              Supabase sync error: {dataError}
            </Text>
          </View>
        )}
      </View>

      {/* Primary Navigation Tabs */}
      <View style={styles.tabRow}>
        <TouchableOpacity
          style={[styles.tabBtn, activeTab === 'gates' && styles.tabBtnActive]}
          onPress={() => setActiveTab('gates')}
        >
          <Text style={[styles.tabBtnText, activeTab === 'gates' && styles.tabBtnTextActive]}>
            Gates ({confirmedCount}/{SPIKE_GATES.length})
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabBtn, activeTab === 'capture' && styles.tabBtnActive]}
          onPress={() => setActiveTab('capture')}
        >
          <Text style={[styles.tabBtnText, activeTab === 'capture' && styles.tabBtnTextActive]}>
            Capture & Run
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={[styles.tabBtn, activeTab === 'results' && styles.tabBtnActive]}
          onPress={() => setActiveTab('results')}
        >
          <Text style={[styles.tabBtnText, activeTab === 'results' && styles.tabBtnTextActive]}>
            Results {activeJobsCount > 0 ? `(${activeJobsCount}●)` : `(${jobs.length})`}
          </Text>
        </TouchableOpacity>
      </View>

      {/* TAB 1: GATES CHECKLIST */}
      {activeTab === 'gates' && (
        <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
          {loadingData && jobs.length === 0 ? (
            <View style={styles.centerBox}>
              <ActivityIndicator size="small" color="#2563EB" />
              <Text style={styles.helperText}>Loading spike gates from Supabase...</Text>
            </View>
          ) : null}

          {SPIKE_GATES.map((gate) => {
            const gateRow = gatesMap[gate.id];
            const latestJob = latestJobByGate[gate.id];
            const badge = getGateBadge(gateRow, latestJob);
            const artifacts: SpikeArtifactUrls | null | undefined =
              latestJob?.artifact_urls ?? gateRow?.artifact_urls;
            const thumbUrl = artifacts?.thumbnail_url ?? artifacts?.overlays?.[0]?.url ?? null;
            const isConfirmed = gateRow?.status === 'confirmed';
            const isBusy = updatingGate === gate.id;
            const m2State = getM2DrapeCompletion(gate.id, latestJob, gateRow);
            const confirmBlocked = !isConfirmed && m2State.isM2 && !m2State.canConfirmPass;

            return (
              <View
                key={gate.id}
                style={[styles.gateCard, isConfirmed && styles.gateCardConfirmed]}
              >
                <View style={styles.gateTopRow}>
                  <View style={styles.gateTitleWrap}>
                    <Text style={styles.gateId}>{gate.id}</Text>
                    <Text style={styles.gateName}>{gate.name}</Text>
                  </View>
                  <View style={[styles.badge, { backgroundColor: badge.bg }]}>
                    <Text style={[styles.badgeText, { color: badge.fg }]}>{badge.label}</Text>
                  </View>
                </View>

                {(gate.hardGate || gate.numericNote) && (
                  <View style={styles.tagsRow}>
                    {gate.hardGate && (
                      <View style={styles.hardGateTag}>
                        <Text style={styles.hardGateTagText}>HARD GO/NO-GO</Text>
                      </View>
                    )}
                    {gate.numericNote && (
                      <View style={styles.numericTag}>
                        <Text style={styles.numericTagText}>{gate.numericNote}</Text>
                      </View>
                    )}
                  </View>
                )}

                <View style={styles.gateBodyRow}>
                  <View style={{ flex: 1 }}>
                    <Text style={styles.visualCheckText}>{gate.visualCheck}</Text>
                    {(latestJob?.progress_message || gateRow?.summary) && (
                      <Text style={styles.summaryText} numberOfLines={2}>
                        {latestJob?.progress_message || gateRow?.summary}
                      </Text>
                    )}
                    {latestJob?.error && (
                      <Text style={styles.inlineErrorText} numberOfLines={2}>
                        Error: {latestJob.error}
                      </Text>
                    )}
                  </View>

                  {thumbUrl ? (
                    <TouchableOpacity onPress={() => openResultForGate(gate.id)}>
                      <ExpoImage
                        source={{ uri: thumbUrl }}
                        style={styles.gateThumb}
                        contentFit="cover"
                        transition={150}
                      />
                    </TouchableOpacity>
                  ) : null}
                </View>

                <View style={styles.gateActionsRow}>
                  <TouchableOpacity
                    style={styles.actionRunBtn}
                    onPress={() => openCaptureForGate(gate.id)}
                  >
                    <Text style={styles.actionRunText}>Run</Text>
                  </TouchableOpacity>

                  <TouchableOpacity
                    style={[
                      styles.actionInspectBtn,
                      !latestJob && !artifacts && styles.actionDisabledBtn,
                    ]}
                    onPress={() => openResultForGate(gate.id)}
                    disabled={!latestJob && !artifacts && gate.group !== 'M4'}
                  >
                    <Text style={styles.actionInspectText}>Inspect 3D</Text>
                  </TouchableOpacity>

                  <TouchableOpacity
                    style={[
                      isConfirmed ? styles.actionConfirmedBtn : styles.actionConfirmBtn,
                      confirmBlocked && styles.actionDisabledBtn,
                    ]}
                    onPress={() =>
                      handleConfirmGate(
                        gate.id,
                        isConfirmed ? 'pending' : 'confirmed',
                        latestJob
                      )
                    }
                    disabled={isBusy || confirmBlocked}
                  >
                    {isBusy ? (
                      <ActivityIndicator size="small" color={isConfirmed ? '#166534' : '#FFFFFF'} />
                    ) : (
                      <Text
                        style={
                          isConfirmed ? styles.actionConfirmedText : styles.actionConfirmText
                        }
                      >
                        {isConfirmed
                          ? 'Confirmed ✓'
                          : confirmBlocked
                            ? `Confirm PASS (${m2State.completedPoses}/${m2State.totalPoses})`
                            : 'Confirm PASS'}
                      </Text>
                    )}
                  </TouchableOpacity>
                </View>
              </View>
            );
          })}
        </ScrollView>
      )}

      {/* TAB 2: GUIDED CAPTURE & RUN PIPELINE */}
      {activeTab === 'capture' && (
        <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
          {/* Gate Selector */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>1. Target Milestone Gate</Text>
            <View style={styles.chipWrap}>
              {SPIKE_GATES.map((g) => (
                <TouchableOpacity
                  key={g.id}
                  style={[
                    styles.chip,
                    selectedGate === g.id && styles.chipSelected,
                  ]}
                  onPress={() => {
                    setSelectedGate(g.id);
                    setSubjectId(g.defaultSubjectId);
                  }}
                >
                  <Text
                    style={[
                      styles.chipText,
                      selectedGate === g.id && styles.chipTextSelected,
                    ]}
                  >
                    {g.id}
                  </Text>
                </TouchableOpacity>
              ))}
            </View>
            <Text style={styles.gateBriefTitle}>
              {SPIKE_GATE_MAP[selectedGate].id} — {SPIKE_GATE_MAP[selectedGate].name}
            </Text>
            <Text style={styles.helperText}>
              {SPIKE_GATE_MAP[selectedGate].visualCheck}
            </Text>
          </View>

          {/* Subject ID */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>2. Subject ID</Text>
            <TextInput
              style={styles.input}
              value={subjectId}
              onChangeText={setSubjectId}
              placeholder="e.g. public_test or subject_01"
              placeholderTextColor="#94A3B8"
              autoCapitalize="none"
              autoCorrect={false}
            />
            <View style={styles.chipWrap}>
              {SUBJECT_PRESETS.map((preset) => (
                <TouchableOpacity
                  key={preset}
                  style={[styles.presetChip, subjectId === preset && styles.presetChipActive]}
                  onPress={() => setSubjectId(preset)}
                >
                  <Text
                    style={[
                      styles.presetChipText,
                      subjectId === preset && styles.presetChipTextActive,
                    ]}
                  >
                    {preset}
                  </Text>
                </TouchableOpacity>
              ))}
            </View>
          </View>

          {/* Guided Photo Capture */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>
              3. Clothed Body Photo{' '}
              {SPIKE_GATE_MAP[selectedGate].requiresPhoto ? '(Required)' : '(Optional)'}
            </Text>
            <Text style={styles.captureGuideText}>
              Stand head-to-toe in fitted everyday clothes, arms slightly relaxed (A-pose), even lighting.
            </Text>

            <View style={styles.photoBtnRow}>
              <TouchableOpacity
                style={styles.photoBtn}
                onPress={() => handlePickPhoto('camera')}
                disabled={submitting}
              >
                <Text style={styles.photoBtnText}>Take Photo</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={styles.photoBtnSecondary}
                onPress={() => handlePickPhoto('library')}
                disabled={submitting}
              >
                <Text style={styles.photoBtnSecondaryText}>Pick from Library</Text>
              </TouchableOpacity>
            </View>

            {photoUri ? (
              <View style={styles.selectedPhotoWrap}>
                <ExpoImage
                  source={{ uri: photoUri }}
                  style={styles.selectedPhoto}
                  contentFit="contain"
                />
                <TouchableOpacity onPress={() => setPhotoUri(null)}>
                  <Text style={styles.removePhotoText}>Remove photo</Text>
                </TouchableOpacity>
              </View>
            ) : null}
          </View>

          {/* Optional Tape Measurements */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>4. Tape Measurements (Optional, cm)</Text>
            <Text style={styles.helperText}>
              Leave blank for untuned M0a–M0c bring-up. Fill in real tape cm to run M1b tuning & MAE check.
            </Text>
            <View style={styles.measureRow}>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Chest (cm)</Text>
                <TextInput
                  style={styles.input}
                  value={chestInput}
                  onChangeText={setChestInput}
                  placeholder="96.5"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Waist (cm)</Text>
                <TextInput
                  style={styles.input}
                  value={waistInput}
                  onChangeText={setWaistInput}
                  placeholder="81.0"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Hips (cm)</Text>
                <TextInput
                  style={styles.input}
                  value={hipsInput}
                  onChangeText={setHipsInput}
                  placeholder="98.5"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
            </View>
          </View>

          {/* Submit Button */}
          <TouchableOpacity
            style={[styles.runPrimaryBtn, submitting && styles.runPrimaryBtnDisabled]}
            onPress={handleRunPipeline}
            disabled={submitting}
          >
            {submitting ? (
              <View style={styles.runBtnInner}>
                <ActivityIndicator size="small" color="#FFFFFF" />
                <Text style={styles.runPrimaryBtnText}>Uploading & Queueing Job...</Text>
              </View>
            ) : (
              <Text style={styles.runPrimaryBtnText}>
                Run Pipeline ({selectedGate})
              </Text>
            )}
          </TouchableOpacity>
        </ScrollView>
      )}

      {/* TAB 3: LIVE JOB PROGRESS & 3D RESULT VIEWER */}
      {activeTab === 'results' && (
        <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
          {/* Recent Jobs Strip */}
          {jobs.length > 0 ? (
            <ScrollView
              horizontal
              showsHorizontalScrollIndicator={false}
              contentContainerStyle={styles.jobStrip}
            >
              {jobs.slice(0, 12).map((job) => {
                const jb = getJobBadge(job.status);
                const isSelected = selectedJob?.id === job.id;
                return (
                  <TouchableOpacity
                    key={job.id}
                    style={[styles.jobPill, isSelected && styles.jobPillSelected]}
                    onPress={() => setSelectedJobId(job.id)}
                  >
                    <View style={[styles.jobDot, { backgroundColor: jb.fg }]} />
                    <Text
                      style={[styles.jobPillText, isSelected && styles.jobPillTextSelected]}
                    >
                      {job.gate} · {job.subject_id}
                    </Text>
                  </TouchableOpacity>
                );
              })}
            </ScrollView>
          ) : (
            <View style={styles.card}>
              <Text style={styles.cardTitle}>No Pipeline Jobs Yet</Text>
              <Text style={styles.helperText}>
                Switch to &quot;Capture & Run&quot; to upload a photo and trigger the Colab GPU worker, or inspect the interactive 3D viewport below.
              </Text>
            </View>
          )}

          {/* Selected Job Live Status Card */}
          {selectedJob && (
            <View style={styles.card}>
              <View style={styles.gateTopRow}>
                <View style={styles.gateTitleWrap}>
                  <Text style={styles.gateId}>{selectedJob.gate}</Text>
                  <Text style={styles.gateName}>{selectedJob.subject_id}</Text>
                </View>
                <View
                  style={[
                    styles.badge,
                    { backgroundColor: getJobBadge(selectedJob.status).bg },
                  ]}
                >
                  <Text
                    style={[
                      styles.badgeText,
                      { color: getJobBadge(selectedJob.status).fg },
                    ]}
                  >
                    {getJobBadge(selectedJob.status).label}
                  </Text>
                </View>
              </View>

              {(selectedJob.status === 'pending' || selectedJob.status === 'running') && (
                <View style={styles.liveProgressRow}>
                  <ActivityIndicator size="small" color="#2563EB" />
                  <View style={{ flex: 1 }}>
                    <Text style={styles.progressText}>
                      {selectedJob.progress_message || 'Waiting for Colab GPU worker...'}
                    </Text>
                    <Text style={styles.helperText}>
                      Elapsed: {formatElapsed(selectedJob.created_at)} · Polling every 4s
                    </Text>
                  </View>
                </View>
              )}

              {selectedJob.status === 'complete' && (
                <Text style={styles.summaryText}>
                  {selectedJob.progress_message || 'Completed'} · Runtime{' '}
                  {selectedJob.artifact_urls?.timings?.total_elapsed_sec != null
                    ? `${selectedJob.artifact_urls.timings.total_elapsed_sec}s`
                    : formatElapsed(selectedJob.created_at, selectedJob.updated_at)}
                  {selectedJob.artifact_urls?.timings?.total_estimated_cost_usd != null
                    ? ` (~$${selectedJob.artifact_urls.timings.total_estimated_cost_usd.toFixed(4)})`
                    : ''}
                </Text>
              )}

              {selectedJob.status === 'failed' && (
                <View style={styles.errorBox}>
                  <Text style={styles.errorBoxText}>
                    {selectedJob.error || 'Worker reported a failure.'}
                  </Text>
                  <TouchableOpacity
                    style={styles.retryBtn}
                    onPress={() => handleRetryJob(selectedJob)}
                    disabled={submitting}
                  >
                    <Text style={styles.retryBtnText}>Retry Job</Text>
                  </TouchableOpacity>
                </View>
              )}
            </View>
          )}

          {/* M2a/M2b Garment Drape: 4-Pose Contact Sheet, Per-Pose Status & Sanity Check */}
          {(isSelectedJobM2 || selectedDrape) && (
            <View style={styles.card}>
              <View style={styles.fpsHeader}>
                <Text style={styles.cardTitle}>M2 Garment Drape (4 Standard Poses)</Text>
                <View
                  style={[
                    styles.fpsBadge,
                    {
                      backgroundColor: selectedM2Completion?.allPosesComplete
                        ? '#DCFCE7'
                        : '#FEF3C7',
                    },
                  ]}
                >
                  <Text
                    style={[
                      styles.fpsBadgeText,
                      {
                        color: selectedM2Completion?.allPosesComplete ? '#166534' : '#92400E',
                      },
                    ]}
                  >
                    {selectedM2Completion
                      ? `${selectedM2Completion.completedPoses}/${selectedM2Completion.totalPoses} POSES`
                      : '0/4 POSES'}
                  </Text>
                </View>
              </View>

              {selectedDrape && (
                <View style={styles.tagsRow}>
                  <View style={styles.numericTag}>
                    <Text style={styles.numericTagText}>
                      {selectedDrape.is_stand_in
                        ? 'Stand-in quad tee'
                        : selectedDrape.garment_type || 'tee'}
                    </Text>
                  </View>
                  {selectedDrape.body_source && (
                    <View style={styles.numericTag}>
                      <Text style={styles.numericTagText}>
                        Body: {selectedDrape.body_source} Anny
                      </Text>
                    </View>
                  )}
                  {selectedDrape.elapsed_sec != null && (
                    <View style={styles.numericTag}>
                      <Text style={styles.numericTagText}>
                        {selectedDrape.elapsed_sec.toFixed(1)}s
                        {selectedDrape.estimated_cost_usd != null
                          ? ` (~$${selectedDrape.estimated_cost_usd.toFixed(4)})`
                          : ''}
                      </Text>
                    </View>
                  )}
                </View>
              )}

              {/* Distance-based Clipping / Floating Sanity Check Banner */}
              {selectedDrape?.sanity_check && (
                <View
                  style={[
                    styles.sanityBanner,
                    selectedDrape.sanity_check.passed
                      ? styles.sanityBannerPass
                      : styles.sanityBannerWarn,
                  ]}
                >
                  <View style={styles.fpsHeader}>
                    <Text
                      style={[
                        styles.sanityTitle,
                        {
                          color: selectedDrape.sanity_check.passed ? '#166534' : '#92400E',
                        },
                      ]}
                    >
                      Clipping / Float Sanity Check:{' '}
                      {selectedDrape.sanity_check.passed ? 'PASS' : 'WARNING'}
                    </Text>
                  </View>
                  <Text style={styles.sanityMetricsText}>
                    Clip verts: {selectedDrape.sanity_check.total_clipping_vertices} · Float verts:{' '}
                    {selectedDrape.sanity_check.total_floating_vertices}
                    {selectedDrape.sanity_check.min_clearance_mm != null
                      ? ` · Min ${selectedDrape.sanity_check.min_clearance_mm.toFixed(1)}mm`
                      : ''}
                    {selectedDrape.sanity_check.max_p95_clearance_mm != null
                      ? ` · P95 ${selectedDrape.sanity_check.max_p95_clearance_mm.toFixed(1)}mm`
                      : ''}
                  </Text>
                  {selectedDrape.sanity_check.warnings &&
                    selectedDrape.sanity_check.warnings.length > 0 && (
                      <Text style={styles.sanityWarnDetail}>
                        {selectedDrape.sanity_check.warnings.join(' | ')}
                      </Text>
                    )}
                </View>
              )}

              {/* 4-Pose Contact Sheet Image */}
              {contactSheetUrl ? (
                <View style={styles.contactSheetWrap}>
                  <Text style={styles.overlayLabel}>4-Pose Contact Sheet (Front · Side · Back · 3/4)</Text>
                  <ExpoImage
                    source={{ uri: contactSheetUrl }}
                    style={styles.contactSheetImage}
                    contentFit="contain"
                    transition={200}
                  />
                </View>
              ) : (
                <Text style={styles.helperText}>
                  4-pose contact sheet PNG will appear here once the worker finishes draping.
                </Text>
              )}

              {/* Per-Pose Status List (tap any completed pose to inspect its .glb in 3D below) */}
              {selectedDrape?.poses && selectedDrape.poses.length > 0 && (
                <View style={styles.poseList}>
                  <Text style={styles.overlayLabel}>Per-Pose Drape Status (tap to load 3D .glb)</Text>
                  {selectedDrape.poses.map((poseItem) => {
                    const pb = getPoseStatusBadge(poseItem.status);
                    const isActivePose =
                      activeDrapePose?.pose === poseItem.pose &&
                      (meshChoice === 'primary_glb' || meshChoice === 'drape_glb');
                    const canSelect = Boolean(poseItem.glb_url);
                    return (
                      <TouchableOpacity
                        key={poseItem.pose}
                        style={[
                          styles.poseRow,
                          isActivePose && styles.poseRowSelected,
                          !canSelect && styles.poseRowDisabled,
                        ]}
                        disabled={!canSelect}
                        onPress={() => {
                          setSelectedDrapePose(poseItem.pose);
                          setMeshChoice('drape_glb');
                        }}
                      >
                        <View style={{ flex: 1 }}>
                          <Text style={styles.poseLabel}>
                            {poseItem.label}
                            {isActivePose ? ' · Viewing in 3D' : ''}
                          </Text>
                          {poseItem.sanity ? (
                            <Text style={styles.poseMeta}>
                              {poseItem.sanity.passed ? 'Sanity OK' : 'Sanity WARN'} · clip=
                              {poseItem.sanity.clipping_vertex_count} · float=
                              {poseItem.sanity.floating_vertex_count} · med{' '}
                              {poseItem.sanity.median_clearance_mm.toFixed(1)}mm
                            </Text>
                          ) : poseItem.error ? (
                            <Text style={styles.inlineErrorText} numberOfLines={2}>
                              {poseItem.error}
                            </Text>
                          ) : (
                            <Text style={styles.poseMeta}>
                              {poseItem.status === 'running'
                                ? 'Simulating cloth drape...'
                                : 'Queued for draping'}
                            </Text>
                          )}
                        </View>
                        <View style={[styles.badge, { backgroundColor: pb.bg }]}>
                          <Text style={[styles.badgeText, { color: pb.fg }]}>{pb.label}</Text>
                        </View>
                      </TouchableOpacity>
                    );
                  })}
                </View>
              )}
            </View>
          )}

          {/* 3D Interactive GLB Viewer (AvatarScene) */}
          <View style={styles.card}>
            <View style={styles.fpsHeader}>
              <Text style={styles.cardTitle}>
                {isSelectedJobM2 && activeDrapePose
                  ? `3D Drape Viewer — ${activeDrapePose.label}`
                  : '3D Body Viewer (expo-gl / R3F)'}
              </Text>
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
                  {fpsSample ? `${fpsSample.fps} fps` : 'FPS...'}
                </Text>
              </View>
            </View>

            {/* Per-pose draped .glb switcher for M2a/M2b */}
            {drapePoseMeshes.length > 0 && (
              <View style={[styles.chipWrap, { marginBottom: 10 }]}>
                {drapePoseMeshes.map((poseItem) => {
                  const isActive =
                    activeGlbUri === poseItem.glb_url &&
                    (meshChoice === 'primary_glb' || meshChoice === 'drape_glb');
                  return (
                    <TouchableOpacity
                      key={poseItem.pose}
                      style={[
                        styles.presetChip,
                        isActive && styles.presetChipActive,
                      ]}
                      onPress={() => {
                        setSelectedDrapePose(poseItem.pose);
                        setMeshChoice('drape_glb');
                      }}
                    >
                      <Text
                        style={[
                          styles.presetChipText,
                          isActive && styles.presetChipTextActive,
                        ]}
                      >
                        {poseItem.label}
                      </Text>
                    </TouchableOpacity>
                  );
                })}
              </View>
            )}

            {availableMeshes.length > 1 && (
              <View style={[styles.chipWrap, { marginBottom: 10 }]}>
                {availableMeshes.map((item) => (
                  <TouchableOpacity
                    key={item.key}
                    style={[
                      styles.presetChip,
                      activeGlbUri === item.uri && styles.presetChipActive,
                    ]}
                    onPress={() => setMeshChoice(item.key)}
                  >
                    <Text
                      style={[
                        styles.presetChipText,
                        activeGlbUri === item.uri && styles.presetChipTextActive,
                      ]}
                    >
                      {item.label} .glb
                    </Text>
                  </TouchableOpacity>
                ))}
              </View>
            )}

            <AvatarScene
              bodyMesh={{
                uri: activeGlbUri,
                label: selectedJob
                  ? isSelectedJobM2 && activeDrapePose
                    ? `${selectedJob.gate} · ${activeDrapePose.label}`
                    : `${selectedJob.gate} (${selectedJob.subject_id})`
                  : 'Placeholder',
              }}
              garmentMeshes={[]}
              autoRotate={autoRotate}
              wireframe={wireframe}
              onFpsUpdate={setFpsSample}
            />

            <View style={styles.viewerToggleRow}>
              <View style={styles.toggleItem}>
                <Text style={styles.toggleLabel}>Auto-rotate</Text>
                <Switch value={autoRotate} onValueChange={setAutoRotate} />
              </View>
              <View style={styles.toggleItem}>
                <Text style={styles.toggleLabel}>Wireframe</Text>
                <Switch value={wireframe} onValueChange={setWireframe} />
              </View>
            </View>

            <Text style={styles.helperText} numberOfLines={1}>
              {activeGlbUri ? `Loaded: ${activeGlbUri}` : 'Showing built-in placeholder (no .glb returned yet)'}
            </Text>
          </View>

          {/* Measurements Table */}
          {remoteMeasurements && (
            <View style={styles.card}>
              <View style={styles.fpsHeader}>
                <Text style={styles.cardTitle}>ISO 8559-1 Measurements</Text>
                {remoteMeasurements.mae_after_cm != null && (
                  <View
                    style={[
                      styles.fpsBadge,
                      {
                        backgroundColor: remoteMeasurements.passes_m1b_gate
                          ? '#DCFCE7'
                          : '#FEE2E2',
                      },
                    ]}
                  >
                    <Text
                      style={[
                        styles.fpsBadgeText,
                        {
                          color: remoteMeasurements.passes_m1b_gate ? '#166534' : '#991B1B',
                        },
                      ]}
                    >
                      MAE {remoteMeasurements.mae_after_cm.toFixed(2)} cm{' '}
                      {remoteMeasurements.passes_m1b_gate ? 'PASS' : 'FAIL'}
                    </Text>
                  </View>
                )}
              </View>

              <View style={styles.tableHeader}>
                <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.3 }]}>Metric</Text>
                <Text style={[styles.tableCell, styles.tableHeadText]}>Untuned</Text>
                <Text style={[styles.tableCell, styles.tableHeadText]}>Tape</Text>
                <Text style={[styles.tableCell, styles.tableHeadText]}>Tuned</Text>
              </View>

              {(['height_cm', 'chest_cm', 'waist_cm', 'hips_cm'] as const).map((key) => {
                const untunedVal = remoteMeasurements.untuned?.[key];
                const tunedVal = remoteMeasurements.tuned?.[key];
                const tapeVal = remoteMeasurements.targets?.[key];
                if (untunedVal == null && tunedVal == null && tapeVal == null) return null;
                return (
                  <View key={key} style={styles.tableRow}>
                    <Text style={[styles.tableCell, styles.tableMetricText, { flex: 1.3 }]}>
                      {key.replace('_cm', '').toUpperCase()}
                    </Text>
                    <Text style={styles.tableCell}>
                      {untunedVal != null ? `${untunedVal.toFixed(1)}` : '—'}
                    </Text>
                    <Text style={styles.tableCell}>
                      {tapeVal != null ? `${tapeVal.toFixed(1)}` : '—'}
                    </Text>
                    <Text style={[styles.tableCell, styles.tableTunedText]}>
                      {tunedVal != null ? `${tunedVal.toFixed(1)}` : '—'}
                    </Text>
                  </View>
                );
              })}
              <Text style={styles.helperText}>Units: cm</Text>
            </View>
          )}

          {/* Determinism Check (M3a/M3b) */}
          {selectedJob?.artifact_urls?.determinism && (
            <View style={styles.card}>
              <Text style={styles.cardTitle}>Determinism Proof (M3b Hard Gate)</Text>
              <Text style={styles.summaryText}>
                Diff Frame:{' '}
                {selectedJob.artifact_urls.determinism.diff_frame_solid_black
                  ? 'SOLID BLACK (0 pixel diff)'
                  : `NON-ZERO (max diff ${selectedJob.artifact_urls.determinism.max_pixel_diff})`}
              </Text>
              {selectedJob.artifact_urls.determinism.render_1_pixel_sha256 && (
                <Text style={styles.helperText}>
                  SHA-256: {selectedJob.artifact_urls.determinism.render_1_pixel_sha256.slice(0, 24)}...
                </Text>
              )}
            </View>
          )}

          {/* Overlay Images Gallery (expo-image) */}
          {(() => {
            const extraOverlays = (selectedJob?.artifact_urls?.overlays ?? []).filter(
              (ov) => !((isSelectedJobM2 || selectedDrape) && contactSheetUrl && ov.url === contactSheetUrl)
            );
            if (extraOverlays.length === 0) return null;
            return (
              <View style={styles.card}>
                <Text style={styles.cardTitle}>Diagnostic Overlay Renders</Text>
                {extraOverlays.map((ov, idx) => (
                  <View key={`${ov.url}-${idx}`} style={styles.overlayItem}>
                    <Text style={styles.overlayLabel}>{ov.label}</Text>
                    <ExpoImage
                      source={{ uri: ov.url }}
                      style={styles.overlayImage}
                      contentFit="contain"
                      transition={200}
                    />
                  </View>
                ))}
              </View>
            );
          })()}

          {/* Direct In-App Confirmation Bar */}
          {selectedJob && (
            <View style={styles.card}>
              <Text style={styles.cardTitle}>
                Confirm Gate {selectedJob.gate} ({SPIKE_GATE_MAP[selectedJob.gate].name})
              </Text>
              <Text style={styles.helperText}>
                Visual check: {SPIKE_GATE_MAP[selectedJob.gate].visualCheck}
              </Text>
              {selectedM2Completion?.isM2 && selectedM2Completion.reason && (
                <Text style={styles.m2GateBlockText}>{selectedM2Completion.reason}</Text>
              )}
              {selectedM2Completion?.isM2 &&
                selectedM2Completion.canConfirmPass &&
                selectedDrape?.sanity_check &&
                !selectedDrape.sanity_check.passed && (
                  <Text style={styles.m2GateWarnText}>
                    Note: Distance sanity check flagged clipping/float warnings — inspect all 4 poses closely before confirming PASS.
                  </Text>
                )}
              <View style={styles.confirmRow}>
                <TouchableOpacity
                  style={[
                    styles.confirmPassLargeBtn,
                    selectedM2Completion?.isM2 &&
                      !selectedM2Completion.canConfirmPass &&
                      styles.confirmPassDisabledBtn,
                  ]}
                  onPress={() => handleConfirmGate(selectedJob.gate, 'confirmed', selectedJob)}
                  disabled={
                    updatingGate === selectedJob.gate ||
                    Boolean(selectedM2Completion?.isM2 && !selectedM2Completion.canConfirmPass)
                  }
                >
                  <Text style={styles.confirmPassLargeText}>
                    {gatesMap[selectedJob.gate]?.status === 'confirmed'
                      ? `Gate ${selectedJob.gate} Confirmed ✓`
                      : selectedM2Completion?.isM2 && !selectedM2Completion.canConfirmPass
                        ? `Confirm ${selectedJob.gate} PASS (${selectedM2Completion.completedPoses}/${selectedM2Completion.totalPoses} poses)`
                        : `Confirm ${selectedJob.gate} PASS`}
                  </Text>
                </TouchableOpacity>
                <TouchableOpacity
                  style={styles.confirmFailBtn}
                  onPress={() => handleConfirmGate(selectedJob.gate, 'failed', selectedJob)}
                  disabled={updatingGate === selectedJob.gate}
                >
                  <Text style={styles.confirmFailText}>Mark Fail</Text>
                </TouchableOpacity>
              </View>
            </View>
          )}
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
    paddingTop: 12,
    paddingBottom: 10,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
  },
  title: {
    fontSize: 19,
    fontWeight: '700',
    color: '#0F172A',
  },
  subtitle: {
    fontSize: 12,
    color: '#64748B',
    marginTop: 2,
  },
  refreshBtn: {
    backgroundColor: '#F1F5F9',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
  },
  refreshBtnText: {
    color: '#0F172A',
    fontSize: 12,
    fontWeight: '700',
  },
  schemaWarnBanner: {
    marginTop: 8,
    padding: 8,
    borderRadius: 8,
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: '#FECACA',
  },
  schemaWarnText: {
    fontSize: 11,
    color: '#991B1B',
  },
  tabRow: {
    flexDirection: 'row',
    paddingHorizontal: 12,
    paddingVertical: 10,
    gap: 8,
    backgroundColor: '#FFFFFF',
    borderBottomWidth: 1,
    borderBottomColor: '#E2E8F0',
  },
  tabBtn: {
    flex: 1,
    paddingVertical: 9,
    borderRadius: 8,
    backgroundColor: '#F1F5F9',
    alignItems: 'center',
  },
  tabBtnActive: {
    backgroundColor: '#0F172A',
  },
  tabBtnText: {
    fontSize: 12,
    fontWeight: '700',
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
    paddingBottom: 42,
  },
  centerBox: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 12,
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
    marginBottom: 8,
  },
  gateCard: {
    backgroundColor: '#FFFFFF',
    borderRadius: 12,
    padding: 14,
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  gateCardConfirmed: {
    borderColor: '#86EFAC',
    backgroundColor: '#F0FDF4',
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
    fontSize: 12,
    fontWeight: '800',
    color: '#1D4ED8',
    backgroundColor: '#EFF6FF',
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  gateName: {
    fontSize: 14,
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
    fontSize: 10,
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
    fontSize: 10,
    fontWeight: '800',
    color: '#92400E',
  },
  numericTag: {
    backgroundColor: '#F1F5F9',
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  numericTagText: {
    fontSize: 10,
    fontWeight: '700',
    color: '#334155',
  },
  gateBodyRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 8,
    alignItems: 'flex-start',
  },
  gateThumb: {
    width: 72,
    height: 72,
    borderRadius: 8,
    backgroundColor: '#111318',
  },
  visualCheckText: {
    fontSize: 12,
    color: '#475569',
    lineHeight: 17,
  },
  summaryText: {
    fontSize: 12,
    color: '#0F766E',
    fontWeight: '600',
    marginTop: 5,
  },
  inlineErrorText: {
    fontSize: 11,
    color: '#B91C1C',
    marginTop: 4,
  },
  gateActionsRow: {
    flexDirection: 'row',
    gap: 8,
    marginTop: 10,
  },
  actionRunBtn: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#2563EB',
  },
  actionRunText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  actionInspectBtn: {
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#F1F5F9',
  },
  actionDisabledBtn: {
    opacity: 0.45,
  },
  actionInspectText: {
    color: '#0F172A',
    fontSize: 12,
    fontWeight: '700',
  },
  actionConfirmBtn: {
    marginLeft: 'auto',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#16A34A',
  },
  actionConfirmText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  actionConfirmedBtn: {
    marginLeft: 'auto',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#DCFCE7',
    borderWidth: 1,
    borderColor: '#86EFAC',
  },
  actionConfirmedText: {
    color: '#166534',
    fontSize: 12,
    fontWeight: '800',
  },
  chipWrap: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  chip: {
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
    backgroundColor: '#F1F5F9',
  },
  chipSelected: {
    backgroundColor: '#0F172A',
  },
  chipText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#334155',
  },
  chipTextSelected: {
    color: '#FFFFFF',
  },
  gateBriefTitle: {
    fontSize: 13,
    fontWeight: '700',
    color: '#0F172A',
    marginTop: 10,
  },
  presetChip: {
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: '#F1F5F9',
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  presetChipActive: {
    backgroundColor: '#EFF6FF',
    borderColor: '#2563EB',
  },
  presetChipText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#475569',
  },
  presetChipTextActive: {
    color: '#1D4ED8',
    fontWeight: '700',
  },
  input: {
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 9,
    fontSize: 14,
    color: '#0F172A',
    backgroundColor: '#F8FAFC',
    marginBottom: 8,
  },
  captureGuideText: {
    fontSize: 12,
    color: '#475569',
    marginBottom: 10,
    lineHeight: 17,
  },
  photoBtnRow: {
    flexDirection: 'row',
    gap: 10,
  },
  photoBtn: {
    flex: 1,
    backgroundColor: '#2563EB',
    paddingVertical: 11,
    borderRadius: 8,
    alignItems: 'center',
  },
  photoBtnText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '700',
  },
  photoBtnSecondary: {
    flex: 1,
    backgroundColor: '#F1F5F9',
    paddingVertical: 11,
    borderRadius: 8,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#CBD5E1',
  },
  photoBtnSecondaryText: {
    color: '#0F172A',
    fontSize: 13,
    fontWeight: '700',
  },
  selectedPhotoWrap: {
    marginTop: 12,
    alignItems: 'center',
  },
  selectedPhoto: {
    width: '100%',
    height: 240,
    borderRadius: 10,
    backgroundColor: '#111318',
  },
  removePhotoText: {
    marginTop: 8,
    fontSize: 12,
    fontWeight: '700',
    color: '#DC2626',
  },
  measureRow: {
    flexDirection: 'row',
    gap: 8,
    marginTop: 8,
  },
  measureField: {
    flex: 1,
  },
  measureLabel: {
    fontSize: 11,
    fontWeight: '700',
    color: '#475569',
    marginBottom: 4,
  },
  runPrimaryBtn: {
    backgroundColor: '#16A34A',
    paddingVertical: 14,
    borderRadius: 10,
    alignItems: 'center',
  },
  runPrimaryBtnDisabled: {
    opacity: 0.6,
  },
  runBtnInner: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  runPrimaryBtnText: {
    color: '#FFFFFF',
    fontSize: 15,
    fontWeight: '800',
  },
  jobStrip: {
    gap: 8,
    paddingBottom: 4,
  },
  jobPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 999,
  },
  jobPillSelected: {
    backgroundColor: '#0F172A',
    borderColor: '#0F172A',
  },
  jobDot: {
    width: 7,
    height: 7,
    borderRadius: 999,
  },
  jobPillText: {
    fontSize: 12,
    fontWeight: '700',
    color: '#334155',
  },
  jobPillTextSelected: {
    color: '#FFFFFF',
  },
  liveProgressRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    marginTop: 10,
    padding: 10,
    borderRadius: 8,
    backgroundColor: '#EFF6FF',
  },
  progressText: {
    fontSize: 13,
    fontWeight: '600',
    color: '#1E3A8A',
  },
  errorBox: {
    marginTop: 10,
    padding: 10,
    borderRadius: 8,
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: '#FECACA',
    gap: 8,
  },
  errorBoxText: {
    fontSize: 12,
    color: '#991B1B',
  },
  retryBtn: {
    alignSelf: 'flex-start',
    backgroundColor: '#DC2626',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 6,
  },
  retryBtnText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  fpsHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 6,
  },
  fpsBadge: {
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 999,
  },
  fpsBadgeText: {
    fontSize: 11,
    fontWeight: '800',
  },
  viewerToggleRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 10,
    paddingTop: 8,
    borderTopWidth: 1,
    borderTopColor: '#E2E8F0',
  },
  toggleItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  toggleLabel: {
    fontSize: 13,
    color: '#334155',
    fontWeight: '600',
  },
  tableHeader: {
    flexDirection: 'row',
    borderBottomWidth: 1,
    borderBottomColor: '#CBD5E1',
    paddingBottom: 6,
    marginBottom: 4,
  },
  tableRow: {
    flexDirection: 'row',
    paddingVertical: 6,
    borderBottomWidth: 1,
    borderBottomColor: '#F1F5F9',
  },
  tableCell: {
    flex: 1,
    fontSize: 12,
    color: '#334155',
  },
  tableHeadText: {
    fontWeight: '800',
    color: '#0F172A',
  },
  tableMetricText: {
    fontWeight: '700',
    color: '#0F172A',
  },
  tableTunedText: {
    fontWeight: '700',
    color: '#15803D',
  },
  overlayItem: {
    marginTop: 10,
  },
  overlayLabel: {
    fontSize: 12,
    fontWeight: '700',
    color: '#334155',
    marginBottom: 6,
  },
  overlayImage: {
    width: '100%',
    height: 220,
    borderRadius: 8,
    backgroundColor: '#111318',
  },
  confirmRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 10,
  },
  confirmPassLargeBtn: {
    flex: 1,
    backgroundColor: '#16A34A',
    paddingVertical: 12,
    borderRadius: 8,
    alignItems: 'center',
  },
  confirmPassDisabledBtn: {
    backgroundColor: '#94A3B8',
    opacity: 0.7,
  },
  confirmPassLargeText: {
    color: '#FFFFFF',
    fontSize: 13,
    fontWeight: '800',
  },
  m2GateBlockText: {
    fontSize: 12,
    fontWeight: '600',
    color: '#B45309',
    marginTop: 6,
  },
  m2GateWarnText: {
    fontSize: 12,
    fontWeight: '600',
    color: '#92400E',
    marginTop: 6,
  },
  sanityBanner: {
    marginTop: 10,
    padding: 10,
    borderRadius: 8,
    borderWidth: 1,
  },
  sanityBannerPass: {
    backgroundColor: '#F0FDF4',
    borderColor: '#86EFAC',
  },
  sanityBannerWarn: {
    backgroundColor: '#FFFBEB',
    borderColor: '#FCD34D',
  },
  sanityTitle: {
    fontSize: 12,
    fontWeight: '800',
  },
  sanityMetricsText: {
    fontSize: 12,
    color: '#334155',
    marginTop: 2,
  },
  sanityWarnDetail: {
    fontSize: 11,
    color: '#92400E',
    marginTop: 4,
  },
  contactSheetWrap: {
    marginTop: 12,
  },
  contactSheetImage: {
    width: '100%',
    height: 310,
    borderRadius: 10,
    backgroundColor: '#111318',
  },
  poseList: {
    marginTop: 12,
    gap: 6,
  },
  poseRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 8,
    paddingHorizontal: 10,
    paddingVertical: 9,
    borderRadius: 8,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: '#E2E8F0',
  },
  poseRowSelected: {
    backgroundColor: '#EFF6FF',
    borderColor: '#2563EB',
  },
  poseRowDisabled: {
    opacity: 0.65,
  },
  poseLabel: {
    fontSize: 13,
    fontWeight: '700',
    color: '#0F172A',
  },
  poseMeta: {
    fontSize: 11,
    color: '#475569',
    marginTop: 2,
  },
  confirmFailBtn: {
    backgroundColor: '#FEE2E2',
    paddingHorizontal: 14,
    paddingVertical: 12,
    borderRadius: 8,
    alignItems: 'center',
  },
  confirmFailText: {
    color: '#991B1B',
    fontSize: 13,
    fontWeight: '700',
  },
  helperText: {
    fontSize: 12,
    color: '#64748B',
    marginTop: 4,
  },
});

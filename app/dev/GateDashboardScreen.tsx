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
import { AvatarScene, type FpsSample, type StudioTheme } from '../../lib/rendering3d';
import ErrorBoundary from '../../lib/ota/ErrorBoundary';
import {
  CM_PER_IN,
  DEFAULT_SUBJECT_PRESETS,
  M1B_HARD_GATE_MAE_IN,
  M1_TEST_SUBJECTS,
  SPIKE_GATES,
  SPIKE_GATE_MAP,
  cmToIn,
  createSpikeJob,
  evaluateM1bHardGate,
  inToCm,
  fetchMeasurementsJson,
  getM2DrapeCompletion,
  isM2Gate,
  isSpikeDevEnabled,
  listSpikeGates,
  listSpikeJobs,
  sanitizeSpikeSubjectId,
  setSpikeGateStatus,
  suggestNextSubjectId,
  summarizeM1Subjects,
  uploadSpikePhoto,
  type BeforeAfterMeasurementRow,
  type M1SubjectProgress,
  type DrapePoseArtifact,
  type MeasurementsSummary,
  type MultiViewPhotoUrls,
  type PhotoSlotKey,
  type SpikeArtifactUrls,
  type SpikeGateId,
  type SpikeGateRow,
  type SpikeJobRow,
  type TapeMeasurements,
} from '../../lib/spike';

const CAPTURE_PHOTO_SLOTS: Array<{
  key: PhotoSlotKey;
  label: string;
  angle: string;
  required: boolean;
}> = [
  { key: 'front', label: 'Front', angle: '0°', required: true },
  { key: 'right', label: 'Right', angle: '90°', required: false },
  { key: 'back', label: 'Back', angle: '180°', required: false },
  { key: 'left', label: 'Left', angle: '270°', required: false },
];

type DashboardTab = 'gates' | 'capture' | 'results';

type MeshChoiceKey = 'primary_glb' | 'mhr_glb' | 'anny_glb' | 'tuned_glb' | 'dressed_glb' | 'drape_glb';

const MESH_CHOICES: Array<{ key: MeshChoiceKey; label: string }> = [
  { key: 'mhr_glb', label: 'MHR' },
  { key: 'anny_glb', label: 'Anny' },
  { key: 'tuned_glb', label: 'Tuned' },
  { key: 'dressed_glb', label: 'Dressed' },
  { key: 'drape_glb', label: 'Drape' },
  { key: 'primary_glb', label: 'Primary' },
];

interface SubjectMeasurementDraft {
  chest: string;
  waist: string;
  hips: string;
  height: string;
}

function formatSignedIn(val: number): string {
  const sign = val >= 0 ? '+' : '';
  return `${sign}${val.toFixed(2)}`;
}

function getSubjectStatusBadge(status: M1SubjectProgress['status']): {
  bg: string;
  fg: string;
  label: string;
} {
  switch (status) {
    case 'GO':
      return { bg: '#DCFCE7', fg: '#166534', label: 'GO' };
    case 'NO-GO':
      return { bg: '#FEE2E2', fg: '#991B1B', label: 'NO-GO' };
    case 'CAPTURED':
      return { bg: '#DBEAFE', fg: '#1E40AF', label: 'M1a OK' };
    case 'RUNNING':
      return { bg: '#FEF3C7', fg: '#92400E', label: 'RUNNING' };
    default:
      return { bg: '#F1F5F9', fg: '#64748B', label: 'EMPTY' };
  }
}

function buildDisplayBeforeAfterRows(summary: MeasurementsSummary): BeforeAfterMeasurementRow[] {
  // Worker wire format is cm (ISO 8559-1 pipeline); converted ONCE here at
  // ingest — every app display is inches (J directive 2026-11-29).
  if (summary.before_after_table && summary.before_after_table.length > 0) {
    return summary.before_after_table.map((r) => ({
      metric: r.metric,
      label: r.label,
      tape_in: cmToIn(r.tape_cm),
      before_in: cmToIn(r.before_cm),
      before_error_in: cmToIn(r.before_error_cm),
      before_abs_error_in: cmToIn(r.before_abs_error_cm),
      after_in: cmToIn(r.after_cm),
      after_error_in: cmToIn(r.after_error_cm),
      after_abs_error_in: cmToIn(r.after_abs_error_cm),
      improvement_in: cmToIn(r.improvement_cm),
    }));
  }
  const rows: BeforeAfterMeasurementRow[] = [];
  for (const key of ['chest_cm', 'waist_cm', 'hips_cm'] as const) {
    const tape = summary.targets?.[key];
    const before = summary.untuned?.[key];
    const after = summary.tuned?.[key];
    if (tape == null || before == null || after == null) continue;
    const beforeErr = before - tape;
    const afterErr = after - tape;
    rows.push({
      metric: key,
      label: key.replace('_cm', '').replace(/^./, (c) => c.toUpperCase()),
      tape_in: cmToIn(tape),
      before_in: cmToIn(before),
      before_error_in: cmToIn(beforeErr),
      before_abs_error_in: cmToIn(Math.abs(beforeErr)),
      after_in: cmToIn(after),
      after_error_in: cmToIn(afterErr),
      after_abs_error_in: cmToIn(Math.abs(afterErr)),
      improvement_in: cmToIn(Math.abs(beforeErr) - Math.abs(afterErr)),
    });
  }
  return rows;
}

function parseOptionalIn(raw: string): number | undefined {
  const cleaned = raw.trim().replace(',', '.');
  if (!cleaned) return undefined;
  const val = Number(cleaned);
  return Number.isFinite(val) && val > 0 ? val : undefined;
}

/** Parse an inches input and convert to the worker's cm wire format. */
function parseInToWireCm(raw: string): number | undefined {
  const inches = parseOptionalIn(raw);
  return inches != null ? inToCm(inches) : undefined;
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
  return (
    <ErrorBoundary label="Gate Dashboard">
      <GateDashboardScreenInner />
    </ErrorBoundary>
  );
}

function GateDashboardScreenInner() {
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
  const [customSubjects, setCustomSubjects] = useState<string[]>([]);
  const [showNewSubjectInput, setShowNewSubjectInput] = useState(false);
  const [newSubjectName, setNewSubjectName] = useState('');
  const [subjectDrafts, setSubjectDrafts] = useState<Record<string, SubjectMeasurementDraft>>({});
  const [photoSlots, setPhotoSlots] = useState<Record<PhotoSlotKey, string | null>>({
    front: null,
    right: null,
    back: null,
    left: null,
  });
  const [activePhotoSlot, setActivePhotoSlot] = useState<PhotoSlotKey>('front');
  const photoUri = photoSlots.front;
  const [chestInput, setChestInput] = useState('');
  const [waistInput, setWaistInput] = useState('');
  const [hipsInput, setHipsInput] = useState('');
  const [heightInput, setHeightInput] = useState('');
  const [submitting, setSubmitting] = useState(false);

  // Result viewer state
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [meshChoice, setMeshChoice] = useState<MeshChoiceKey>('primary_glb');
  const [selectedDrapePose, setSelectedDrapePose] = useState<string | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [wireframe, setWireframe] = useState(false);
  const [studioTheme, setStudioTheme] = useState<StudioTheme>('light');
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
      fetchMeasurementsJson(artifacts.measurements_json)
        .then((data) => {
          if (!cancelled) setRemoteMeasurements(data);
        })
        .catch((err) => {
          // unhandled rejection here crashed the app on job-select taps
          console.warn('measurements fetch failed:', err instanceof Error ? err.message : err);
          if (!cancelled) setRemoteMeasurements(null);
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

  const subjectRoster = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    const push = (id: string) => {
      const cleaned = id.trim();
      if (!cleaned || seen.has(cleaned)) return;
      seen.add(cleaned);
      list.push(cleaned);
    };
    DEFAULT_SUBJECT_PRESETS.forEach(push);
    customSubjects.forEach(push);
    jobs.forEach((j) => push(j.subject_id));
    return list;
  }, [customSubjects, jobs]);

  const m1SubjectProgress = useMemo(
    () => summarizeM1Subjects(jobs, M1_TEST_SUBJECTS),
    [jobs]
  );

  const selectSubject = useCallback(
    (nextId: string) => {
      const trimmed = nextId.trim() || 'public_test';
      setSubjectId(trimmed);

      const savedDraft = subjectDrafts[trimmed];
      if (savedDraft) {
        setChestInput(savedDraft.chest);
        setWaistInput(savedDraft.waist);
        setHipsInput(savedDraft.hips);
        setHeightInput(savedDraft.height);
        return;
      }

      const prevMeasuredJob = jobs.find(
        (j) =>
          j.subject_id === trimmed &&
          j.measurements &&
          (j.measurements.chest_cm ||
            j.measurements.waist_cm ||
            j.measurements.hips_cm ||
            j.measurements.height_cm)
      );
      if (prevMeasuredJob?.measurements) {
        const m = prevMeasuredJob.measurements;
        const wireToIn = (v?: number | null) =>
          v != null ? String(Number(cmToIn(v).toFixed(1))) : '';
        setChestInput(wireToIn(m.chest_cm));
        setWaistInput(wireToIn(m.waist_cm));
        setHipsInput(wireToIn(m.hips_cm));
        setHeightInput(wireToIn(m.height_cm));
      } else {
        setChestInput('');
        setWaistInput('');
        setHipsInput('');
        setHeightInput('');
      }
    },
    [jobs, subjectDrafts]
  );

  const updateMeasurementField = useCallback(
    (field: keyof SubjectMeasurementDraft, value: string) => {
      if (field === 'chest') setChestInput(value);
      if (field === 'waist') setWaistInput(value);
      if (field === 'hips') setHipsInput(value);
      if (field === 'height') setHeightInput(value);

      const key = subjectId.trim() || 'public_test';
      setSubjectDrafts((prev) => ({
        ...prev,
        [key]: {
          chest: field === 'chest' ? value : prev[key]?.chest ?? chestInput,
          waist: field === 'waist' ? value : prev[key]?.waist ?? waistInput,
          hips: field === 'hips' ? value : prev[key]?.hips ?? hipsInput,
          height: field === 'height' ? value : prev[key]?.height ?? heightInput,
        },
      }));
    },
    [subjectId, chestInput, waistInput, hipsInput, heightInput]
  );

  const handleCreateSubject = useCallback(() => {
    const fallback = suggestNextSubjectId(subjectRoster);
    const cleaned = sanitizeSpikeSubjectId(newSubjectName || fallback);
    if (!cleaned) {
      Alert.alert('Invalid Subject ID', 'Use letters, numbers, dashes, or underscores (e.g. subject_04).');
      return;
    }
    setCustomSubjects((prev) => (prev.includes(cleaned) ? prev : [...prev, cleaned]));
    selectSubject(cleaned);
    setNewSubjectName('');
    setShowNewSubjectInput(false);
  }, [newSubjectName, selectSubject, subjectRoster]);

  const openCaptureForGate = useCallback(
    (gateId: SpikeGateId, explicitSubjectId?: string) => {
      setSelectedGate(gateId);
      if (explicitSubjectId) {
        selectSubject(explicitSubjectId);
      } else if (gateId === 'M1a') {
        const nextUncaptured = m1SubjectProgress.find((s) => !s.hasCapture);
        selectSubject(nextUncaptured?.subjectId ?? M1_TEST_SUBJECTS[0]);
      } else if (gateId === 'M1b') {
        const nextUntuned = m1SubjectProgress.find((s) => s.status !== 'GO');
        selectSubject(nextUntuned?.subjectId ?? M1_TEST_SUBJECTS[0]);
      } else {
        selectSubject(SPIKE_GATE_MAP[gateId].defaultSubjectId);
      }
      setActiveTab('capture');
    },
    [m1SubjectProgress, selectSubject]
  );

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

  const handlePickPhoto = useCallback(
    async (source: 'camera' | 'library', targetSlot?: PhotoSlotKey) => {
      const slot = targetSlot ?? activePhotoSlot;
      try {
        let pickedUri: string | null = null;
        if (source === 'camera') {
          const perm = await ImagePicker.requestCameraPermissionsAsync();
          if (perm.status !== 'granted') {
            Alert.alert('Permission needed', 'Camera access is required to capture a test photo.');
            return;
          }
          const res = await ImagePicker.launchCameraAsync({
            mediaTypes: ['images'],
            allowsEditing: false,
            quality: 0.92,
          });
          if (!res.canceled && res.assets?.[0]?.uri) {
            pickedUri = res.assets[0].uri;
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
            quality: 0.92,
          });
          if (!res.canceled && res.assets?.[0]?.uri) {
            pickedUri = res.assets[0].uri;
          }
        }
        if (pickedUri) {
          setPhotoSlots((prev) => {
            const next = { ...prev, [slot]: pickedUri };
            const nextEmpty = CAPTURE_PHOTO_SLOTS.find((s) => s.key !== slot && !next[s.key]);
            if (nextEmpty) {
              setActivePhotoSlot(nextEmpty.key);
            }
            return next;
          });
        }
      } catch (err) {
        Alert.alert(
          'Photo picker error',
          err instanceof Error ? err.message : 'Unable to pick photo'
        );
      }
    },
    [activePhotoSlot]
  );

  const handleRunPipeline = useCallback(async () => {
    const gateDef = SPIKE_GATE_MAP[selectedGate];
    const trimmedSubject = sanitizeSpikeSubjectId(subjectId) || gateDef.defaultSubjectId;

    if (gateDef.requiresPhoto && !photoSlots.front) {
      Alert.alert(
        'Front photo required',
        `Gate ${selectedGate} expects a Front (0°) clothed subject photo. Capture or pick the Front slot first.`
      );
      return;
    }

    // Inputs are inches (UI-native); converted to cm only for the worker wire.
    const measurements: TapeMeasurements = {
      chest_cm: parseInToWireCm(chestInput),
      waist_cm: parseInToWireCm(waistInput),
      hips_cm: parseInToWireCm(hipsInput),
      height_cm: parseInToWireCm(heightInput),
    };

    const hasCircumferenceTarget = Boolean(
      measurements.chest_cm || measurements.waist_cm || measurements.hips_cm
    );

    if (selectedGate === 'M1b' && !hasCircumferenceTarget) {
      Alert.alert(
        'Tape measurements required',
        'Gate M1b requires real tape measurements (chest, waist, and/or hips in inches) to run Anny measurement tuning and evaluate the < 0.79 in hard gate.'
      );
      return;
    }

    if (!subjectRoster.includes(trimmedSubject)) {
      setCustomSubjects((prev) => (prev.includes(trimmedSubject) ? prev : [...prev, trimmedSubject]));
    }

    setSubmitting(true);
    try {
      const uploadedPhotoUrls: MultiViewPhotoUrls = {};
      const slotEntries = CAPTURE_PHOTO_SLOTS.filter((s) => Boolean(photoSlots[s.key]));
      if (slotEntries.length > 0) {
        const uploadedList = await Promise.all(
          slotEntries.map(async (s) => {
            const uri = photoSlots[s.key] as string;
            const url = await uploadSpikePhoto(uri, trimmedSubject, s.key);
            return [s.key, url] as const;
          })
        );
        for (const [key, url] of uploadedList) {
          uploadedPhotoUrls[key] = url;
        }
      }

      const createdJob = await createSpikeJob({
        subjectId: trimmedSubject,
        gate: selectedGate,
        photoUrl: uploadedPhotoUrls.front || null,
        photoUrls: Object.keys(uploadedPhotoUrls).length > 0 ? uploadedPhotoUrls : null,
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
  }, [selectedGate, subjectId, photoSlots, chestInput, waistInput, hipsInput, heightInput, subjectRoster]);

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
    async (
      gateId: SpikeGateId,
      nextStatus: 'confirmed' | 'failed' | 'pending',
      job?: SpikeJobRow | null,
      overrideSummary?: MeasurementsSummary | null
    ) => {
      const targetJob = job ?? latestJobByGate[gateId] ?? null;

      // Hard GO/NO-GO guard for M1b: only allow Confirm PASS when worker reports MAE < 2.0 cm
      if (gateId === 'M1b' && nextStatus === 'confirmed') {
        const evalRes = evaluateM1bHardGate({
          job: targetJob,
          gateRow: gatesMap[gateId],
          summary: overrideSummary ?? null,
        });
        if (!evalRes.canConfirmPass) {
          Alert.alert('M1b Hard Gate — NO-GO', evalRes.reason);
          return;
        }
      }

      setUpdatingGate(gateId);
      try {
        const updated = await setSpikeGateStatus({
          gate: gateId,
          status: nextStatus,
          job: targetJob,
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
    [gatesMap, latestJobByGate, session?.user?.id]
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
    const primaryUri = artifacts.primary_glb || null;
    const seen = new Set<string>();
    const items: Array<{ key: MeshChoiceKey; label: string; uri: string; isPrimary: boolean }> = [];
    for (const choice of MESH_CHOICES) {
      const uri = artifacts[choice.key];
      if (typeof uri === 'string' && uri.length > 0 && !seen.has(uri)) {
        seen.add(uri);
        const isPrimary = primaryUri === uri;
        items.push({
          key: choice.key,
          label: isPrimary ? `${choice.label} ★` : choice.label,
          uri,
          isPrimary,
        });
      }
    }
    return items;
  }, [selectedJob?.artifact_urls]);

  // Reset mesh selection to the job's primary slot when switching jobs
  useEffect(() => {
    const primaryItem = availableMeshes.find((m) => m.isPrimary);
    setMeshChoice(primaryItem?.key ?? availableMeshes[0]?.key ?? 'mhr_glb');
  }, [selectedJob?.id, availableMeshes]);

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

  const selectedM1bEval = useMemo(
    () =>
      evaluateM1bHardGate({
        job: selectedJob,
        gateRow: selectedJob ? gatesMap[selectedJob.gate] : undefined,
        summary: remoteMeasurements,
      }),
    [selectedJob, gatesMap, remoteMeasurements]
  );

  const isSelectedM1bJob = selectedJob?.gate === 'M1b';
  const showProminentM1Accuracy =
    isSelectedM1bJob ||
    (selectedJob?.gate === 'M1a' && remoteMeasurements?.mae_after_cm != null);

  const m1OverlayImages = useMemo(() => {
    const artifacts = selectedJob?.artifact_urls;
    if (!artifacts) return [];
    const items: Array<{ label: string; url: string }> = [];
    const seen = new Set<string>();
    const push = (label: string, url?: string | null) => {
      if (!url || seen.has(url)) return;
      seen.add(url);
      items.push({ label, url });
    };

    push('Before / After 3D Tuning Overlay', artifacts.tuning_overlay_png);
    push('Before / After Circumference MAE Table', artifacts.mae_table_png);

    for (const ov of artifacts.overlays || []) {
      const lower = `${ov.label} ${ov.url}`.toLowerCase();
      if (lower.includes('m1b') || lower.includes('tuning') || lower.includes('mae_table') || lower.includes('mae table')) {
        push(ov.label, ov.url);
      }
    }
    return items;
  }, [selectedJob?.artifact_urls]);

  const m1OverlayUrlSet = useMemo(
    () => new Set(m1OverlayImages.map((o) => o.url)),
    [m1OverlayImages]
  );

  const remainingOverlays = useMemo(() => {
    const all = selectedJob?.artifact_urls?.overlays || [];
    if (!showProminentM1Accuracy) return all;
    return all.filter((ov) => !m1OverlayUrlSet.has(ov.url));
  }, [selectedJob?.artifact_urls?.overlays, showProminentM1Accuracy, m1OverlayUrlSet]);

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
            const thumbUrl =
              (gate.id === 'M1b' ? artifacts?.tuning_overlay_png : null) ??
              artifacts?.thumbnail_url ??
              artifacts?.overlays?.[0]?.url ??
              null;
            const isConfirmed = gateRow?.status === 'confirmed';
            const isBusy = updatingGate === gate.id;
            const isM1bGate = gate.id === 'M1b';
            const m1bEval = isM1bGate
              ? evaluateM1bHardGate({ job: latestJob, gateRow })
              : null;
            const m2State = getM2DrapeCompletion(gate.id, latestJob, gateRow);
            const confirmBlocked =
              Boolean(isM1bGate && !isConfirmed && !m1bEval?.canConfirmPass) ||
              (!isConfirmed && m2State.isM2 && !m2State.canConfirmPass);

            return (
              <View
                key={gate.id}
                style={[
                  styles.gateCard,
                  isConfirmed && styles.gateCardConfirmed,
                  isM1bGate && m1bEval?.hasReportedMae && !m1bEval.canConfirmPass && styles.gateCardNoGo,
                ]}
              >
                <View style={styles.gateTopRow}>
                  <View style={styles.gateTitleWrap}>
                    <Text style={styles.gateId}>{gate.id}</Text>
                    <Text style={styles.gateName}>{gate.name}</Text>
                  </View>
                  <View style={styles.gateBadgesGroup}>
                    {m1bEval && (
                      <View
                        style={[
                          styles.badge,
                          m1bEval.canConfirmPass ? styles.goBadge : styles.noGoBadge,
                        ]}
                      >
                        <Text
                          style={[
                            styles.badgeText,
                            m1bEval.canConfirmPass ? styles.goBadgeText : styles.noGoBadgeText,
                          ]}
                        >
                          {m1bEval.badge}
                        </Text>
                      </View>
                    )}
                    <View style={[styles.badge, { backgroundColor: badge.bg }]}>
                      <Text style={[styles.badgeText, { color: badge.fg }]}>{badge.label}</Text>
                    </View>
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
                    {m1bEval?.maeAfterIn != null && (
                      <View
                        style={[
                          styles.numericTag,
                          m1bEval.canConfirmPass ? styles.goTagSoft : styles.noGoTagSoft,
                        ]}
                      >
                        <Text
                          style={[
                            styles.numericTagText,
                            m1bEval.canConfirmPass ? styles.goTagSoftText : styles.noGoTagSoftText,
                          ]}
                        >
                          MAE {m1bEval.maeAfterIn.toFixed(2)} in{' '}
                          {m1bEval.canConfirmPass ? '< 0.79 in' : '>= 0.79 in'}
                        </Text>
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

                {/* 3-Subject M1a / M1b Progress Strip */}
                {(gate.id === 'M1a' || gate.id === 'M1b') && (
                  <View style={styles.subjectMiniStrip}>
                    {m1SubjectProgress.map((subj) => {
                      const sb = getSubjectStatusBadge(subj.status);
                      return (
                        <TouchableOpacity
                          key={`${gate.id}-${subj.subjectId}`}
                          style={styles.subjectMiniChip}
                          onPress={() => {
                            if (gate.id === 'M1b' && subj.latestTunedJob) {
                              setSelectedJobId(subj.latestTunedJob.id);
                              setActiveTab('results');
                            } else {
                              openCaptureForGate(gate.id, subj.subjectId);
                            }
                          }}
                        >
                          <Text style={styles.subjectMiniId}>{subj.subjectId}</Text>
                          <View style={[styles.subjectMiniPill, { backgroundColor: sb.bg }]}>
                            <Text style={[styles.subjectMiniPillText, { color: sb.fg }]}>
                              {subj.maeAfterIn != null
                                ? `${sb.label} ${subj.maeAfterIn.toFixed(2)}in`
                                : sb.label}
                            </Text>
                          </View>
                        </TouchableOpacity>
                      );
                    })}
                  </View>
                )}

                {isM1bGate && m1bEval && !m1bEval.canConfirmPass && !isConfirmed && (
                  <View style={styles.noGoInlineBanner}>
                    <Text style={styles.noGoInlineBannerText}>{m1bEval.reason}</Text>
                  </View>
                )}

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
                    <Text style={styles.actionInspectText}>
                      {isM1bGate ? 'Inspect MAE' : 'Inspect 3D'}
                    </Text>
                  </TouchableOpacity>

                  <TouchableOpacity
                    style={[
                      isConfirmed
                        ? styles.actionConfirmedBtn
                        : confirmBlocked
                          ? styles.actionNoGoBtn
                          : styles.actionConfirmBtn,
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
                          isConfirmed
                            ? styles.actionConfirmedText
                            : confirmBlocked
                              ? styles.actionNoGoText
                              : styles.actionConfirmText
                        }
                      >
                        {isConfirmed
                          ? 'Confirmed ✓'
                          : confirmBlocked
                            ? isM1bGate
                              ? m1bEval?.hasReportedMae
                                ? 'NO-GO (MAE ≥ 0.79in)'
                                : 'NO-GO (Need <0.79in)'
                              : `NO-GO (${m2State.completedPoses}/${m2State.totalPoses} poses)`
                            : isM1bGate
                              ? 'Confirm PASS (GO)'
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
                    if (g.id === 'M1a') {
                      const next = m1SubjectProgress.find((s) => !s.hasCapture);
                      selectSubject(next?.subjectId ?? M1_TEST_SUBJECTS[0]);
                    } else if (g.id === 'M1b') {
                      const next = m1SubjectProgress.find((s) => s.status !== 'GO');
                      selectSubject(next?.subjectId ?? M1_TEST_SUBJECTS[0]);
                    } else {
                      selectSubject(g.defaultSubjectId);
                    }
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

          {/* Subject ID & Multi-Subject Flow */}
          <View style={styles.card}>
            <View style={styles.fpsHeader}>
              <Text style={styles.cardTitle}>2. Subject Selection & Multi-Subject Flow</Text>
              <TouchableOpacity
                style={styles.newSubjectToggleBtn}
                onPress={() => {
                  setShowNewSubjectInput((prev) => {
                    const next = !prev;
                    if (next && !newSubjectName) {
                      setNewSubjectName(suggestNextSubjectId(subjectRoster));
                    }
                    return next;
                  });
                }}
              >
                <Text style={styles.newSubjectToggleText}>
                  {showNewSubjectInput ? 'Cancel' : '+ New Subject'}
                </Text>
              </TouchableOpacity>
            </View>

            {/* 3-Subject M1 Test Cohort Cards (subject_01 / subject_02 / subject_03) */}
            <Text style={styles.sectionSubLabel}>M1 3-Subject Test Cohort</Text>
            <View style={styles.subjectCardRow}>
              {m1SubjectProgress.map((subj) => {
                const isSelected = subjectId === subj.subjectId;
                const sb = getSubjectStatusBadge(subj.status);
                return (
                  <TouchableOpacity
                    key={subj.subjectId}
                    style={[
                      styles.subjectCohortCard,
                      isSelected && styles.subjectCohortCardActive,
                    ]}
                    onPress={() => selectSubject(subj.subjectId)}
                  >
                    <Text
                      style={[
                        styles.subjectCohortId,
                        isSelected && styles.subjectCohortIdActive,
                      ]}
                    >
                      {subj.subjectId}
                    </Text>
                    <View style={[styles.subjectCohortPill, { backgroundColor: sb.bg }]}>
                      <Text style={[styles.subjectCohortPillText, { color: sb.fg }]}>
                        {subj.maeAfterIn != null
                          ? `${sb.label} · ${subj.maeAfterIn.toFixed(2)}in`
                          : sb.label}
                      </Text>
                    </View>
                  </TouchableOpacity>
                );
              })}
            </View>

            {/* Inline Create New Subject */}
            {showNewSubjectInput && (
              <View style={styles.createSubjectRow}>
                <TextInput
                  style={[styles.input, { flex: 1, marginBottom: 0 }]}
                  value={newSubjectName}
                  onChangeText={setNewSubjectName}
                  placeholder={suggestNextSubjectId(subjectRoster)}
                  placeholderTextColor="#94A3B8"
                  autoCapitalize="none"
                  autoCorrect={false}
                />
                <TouchableOpacity
                  style={styles.createSubjectBtn}
                  onPress={handleCreateSubject}
                >
                  <Text style={styles.createSubjectBtnText}>Create</Text>
                </TouchableOpacity>
              </View>
            )}

            <Text style={styles.sectionSubLabel}>Active Subject ID</Text>
            <TextInput
              style={styles.input}
              value={subjectId}
              onChangeText={setSubjectId}
              placeholder="e.g. subject_01, subject_02, subject_03"
              placeholderTextColor="#94A3B8"
              autoCapitalize="none"
              autoCorrect={false}
            />
            <View style={styles.chipWrap}>
              {subjectRoster.map((preset) => (
                <TouchableOpacity
                  key={preset}
                  style={[styles.presetChip, subjectId === preset && styles.presetChipActive]}
                  onPress={() => selectSubject(preset)}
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

          {/* Guided 4-Slot Multi-View Photo Capture (M-R5 / 1536px) */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>
              3. Clothed Body Photos — 4-Angle Turnaround{' '}
              {SPIKE_GATE_MAP[selectedGate].requiresPhoto ? '(Front Required)' : '(Optional)'}
            </Text>
            <Text style={styles.captureGuideText}>
              1× lens (never 0.5×), 7–10 ft away, chest height, relaxed A-pose, even lighting. Front (0°) is required; Right/Back/Left unlock full 360° M-R5 skin texture projection at 1536px.
            </Text>

            <View style={styles.photoSlotStrip}>
              {CAPTURE_PHOTO_SLOTS.map((slot) => {
                const uri = photoSlots[slot.key];
                const isActive = activePhotoSlot === slot.key;
                return (
                  <TouchableOpacity
                    key={slot.key}
                    style={[
                      styles.photoSlotCard,
                      isActive && styles.photoSlotCardActive,
                      uri ? styles.photoSlotCardFilled : null,
                    ]}
                    onPress={() => setActivePhotoSlot(slot.key)}
                    disabled={submitting}
                  >
                    {uri ? (
                      <ExpoImage
                        source={{ uri }}
                        style={styles.photoSlotThumb}
                        contentFit="cover"
                      />
                    ) : (
                      <View style={styles.photoSlotEmpty}>
                        <Text style={styles.photoSlotAngle}>{slot.angle}</Text>
                      </View>
                    )}
                    <Text style={styles.photoSlotLabel} numberOfLines={1}>
                      {slot.label}
                    </Text>
                    <Text style={styles.photoSlotSub}>
                      {uri ? 'Ready' : slot.required ? 'Required' : 'Optional'}
                    </Text>
                    {uri ? (
                      <TouchableOpacity
                        style={styles.photoSlotClearBtn}
                        onPress={() =>
                          setPhotoSlots((prev) => ({ ...prev, [slot.key]: null }))
                        }
                        hitSlop={{ top: 6, bottom: 6, left: 6, right: 6 }}
                      >
                        <Text style={styles.photoSlotClearText}>×</Text>
                      </TouchableOpacity>
                    ) : null}
                  </TouchableOpacity>
                );
              })}
            </View>

            <View style={styles.photoBtnRow}>
              <TouchableOpacity
                style={styles.photoBtn}
                onPress={() => handlePickPhoto('camera', activePhotoSlot)}
                disabled={submitting}
              >
                <Text style={styles.photoBtnText}>
                  Take {CAPTURE_PHOTO_SLOTS.find((s) => s.key === activePhotoSlot)?.label}
                </Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={styles.photoBtnSecondary}
                onPress={() => handlePickPhoto('library', activePhotoSlot)}
                disabled={submitting}
              >
                <Text style={styles.photoBtnSecondaryText}>
                  Pick {CAPTURE_PHOTO_SLOTS.find((s) => s.key === activePhotoSlot)?.label}
                </Text>
              </TouchableOpacity>
            </View>

            {photoSlots[activePhotoSlot] ? (
              <View style={styles.selectedPhotoWrap}>
                <ExpoImage
                  source={{ uri: photoSlots[activePhotoSlot] as string }}
                  style={styles.selectedPhoto}
                  contentFit="contain"
                />
                <TouchableOpacity
                  onPress={() =>
                    setPhotoSlots((prev) => ({ ...prev, [activePhotoSlot]: null }))
                  }
                >
                  <Text style={styles.removePhotoText}>
                    Remove {CAPTURE_PHOTO_SLOTS.find((s) => s.key === activePhotoSlot)?.label} photo
                  </Text>
                </TouchableOpacity>
              </View>
            ) : photoUri ? (
              <View style={styles.selectedPhotoWrap}>
                <ExpoImage
                  source={{ uri: photoUri }}
                  style={styles.selectedPhoto}
                  contentFit="contain"
                />
              </View>
            ) : null}
          </View>

          {/* Tape Measurements */}
          <View style={styles.card}>
            <Text style={styles.cardTitle}>
              4. Tape Measurements ({selectedGate === 'M1b' ? 'Required for M1b, inches' : 'Optional, inches'})
            </Text>
            <Text style={styles.helperText}>
              {selectedGate === 'M1b'
                ? `Required for M1b hard gate: worker optimizes Anny across 3 seeds against ${subjectId} tape values and evaluates MAE < ${M1B_HARD_GATE_MAE_IN.toFixed(2)} in.`
                : selectedGate === 'M1a'
                  ? `Optional for M1a: if filled for ${subjectId}, worker runs M1 measurement tuning right after M0 reconstruction.`
                  : 'Leave blank for untuned M0a–M0c bring-up. Fill in real tape inches to run M1b tuning & MAE check.'}
            </Text>
            <View style={styles.measureRow}>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Chest (in)</Text>
                <TextInput
                  style={styles.input}
                  value={chestInput}
                  onChangeText={(v) => updateMeasurementField('chest', v)}
                  placeholder="38.0"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Waist (in)</Text>
                <TextInput
                  style={styles.input}
                  value={waistInput}
                  onChangeText={(v) => updateMeasurementField('waist', v)}
                  placeholder="32.0"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
              <View style={styles.measureField}>
                <Text style={styles.measureLabel}>Hips (in)</Text>
                <TextInput
                  style={styles.input}
                  value={hipsInput}
                  onChangeText={(v) => updateMeasurementField('hips', v)}
                  placeholder="38.75"
                  placeholderTextColor="#94A3B8"
                  keyboardType="decimal-pad"
                />
              </View>
            </View>
            <View style={styles.measureRow}>
              <View style={[styles.measureField, { maxWidth: '48%' }]}>
                <Text style={styles.measureLabel}>Height (optional, in)</Text>
                <TextInput
                  style={styles.input}
                  value={heightInput}
                  onChangeText={(v) => updateMeasurementField('height', v)}
                  placeholder="68.5"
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

{/* PROMINENT M1b HARD GATE & ACCURACY PANEL */}
          {selectedJob && showProminentM1Accuracy && (
            <View
              style={[
                styles.card,
                selectedM1bEval.canConfirmPass ? styles.m1bCardGo : styles.m1bCardNoGo,
              ]}
            >
              <View style={styles.m1bHeaderRow}>
                <View style={{ flex: 1 }}>
                  <Text style={styles.cardTitle}>
                    M1b Real-Body Accuracy Hard Gate ({selectedJob.subject_id})
                  </Text>
                  <Text style={styles.m1bReasonText}>{selectedM1bEval.reason}</Text>
                </View>
                <View
                  style={[
                    styles.hardGateLargeBadge,
                    selectedM1bEval.canConfirmPass ? styles.goBadge : styles.noGoBadge,
                  ]}
                >
                  <Text
                    style={[
                      styles.hardGateLargeBadgeText,
                      selectedM1bEval.canConfirmPass ? styles.goBadgeText : styles.noGoBadgeText,
                    ]}
                  >
                    {selectedM1bEval.badge}
                  </Text>
                </View>
              </View>

              {/* KPI Strip */}
              <View style={styles.kpiRow}>
                <View style={styles.kpiBox}>
                  <Text style={styles.kpiLabel}>MAE Before</Text>
                  <Text style={styles.kpiValue}>
                    {selectedM1bEval.maeBeforeIn != null
                      ? `${selectedM1bEval.maeBeforeIn.toFixed(2)} in`
                      : '—'}
                  </Text>
                </View>
                <View
                  style={[
                    styles.kpiBox,
                    selectedM1bEval.hasReportedMae &&
                      (selectedM1bEval.canConfirmPass ? styles.kpiBoxGo : styles.kpiBoxNoGo),
                  ]}
                >
                  <Text style={styles.kpiLabel}>MAE After</Text>
                  <Text
                    style={[
                      styles.kpiValue,
                      selectedM1bEval.hasReportedMae &&
                        (selectedM1bEval.canConfirmPass ? styles.kpiValueGo : styles.kpiValueNoGo),
                    ]}
                  >
                    {selectedM1bEval.maeAfterIn != null
                      ? `${selectedM1bEval.maeAfterIn.toFixed(2)} in`
                      : '—'}
                  </Text>
                </View>
                <View style={styles.kpiBox}>
                  <Text style={styles.kpiLabel}>Hard Gate</Text>
                  <Text style={styles.kpiValue}>&lt; {M1B_HARD_GATE_MAE_IN.toFixed(2)} in</Text>
                </View>
              </View>

              {/* Multi-Seed Robustness Strip */}
              {remoteMeasurements?.multi_seed && (
                <View style={styles.multiSeedBox}>
                  <Text style={styles.multiSeedTitle}>
                    Multi-Seed Robustness ({remoteMeasurements.multi_seed.num_seeds} seeds:{' '}
                    {remoteMeasurements.multi_seed.seeds.join(', ')})
                  </Text>
                  <Text style={styles.multiSeedStats}>
                    Best {cmToIn(remoteMeasurements.multi_seed.best_mae_cm).toFixed(2)} in (seed{' '}
                    {remoteMeasurements.multi_seed.best_seed}) · Mean{' '}
                    {cmToIn(remoteMeasurements.multi_seed.mean_mae_cm).toFixed(2)} ±{' '}
                    {cmToIn(remoteMeasurements.multi_seed.std_mae_cm).toFixed(2)} in · Max{' '}
                    {cmToIn(remoteMeasurements.multi_seed.max_mae_cm).toFixed(2)} in · All &lt; 0.79in:{' '}
                    {remoteMeasurements.multi_seed.all_seeds_passed ? 'YES ✓' : 'NO ✕'}
                  </Text>
                </View>
              )}

              {/* Prominent Before / After Circumference Accuracy Table */}
              {remoteMeasurements && (() => {
                const tableRows = buildDisplayBeforeAfterRows(remoteMeasurements);
                if (tableRows.length === 0) return null;
                return (
                  <View style={styles.m1bTableWrap}>
                    <View style={styles.tableHeader}>
                      <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.15 }]}>
                        Metric
                      </Text>
                      <Text style={[styles.tableCell, styles.tableHeadText]}>Tape</Text>
                      <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.35 }]}>
                        Before (Err)
                      </Text>
                      <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.35 }]}>
                        After (Err)
                      </Text>
                    </View>
                    {tableRows.map((row) => {
                      const rowPass = row.after_abs_error_in < M1B_HARD_GATE_MAE_IN;
                      return (
                        <View key={row.metric} style={styles.tableRow}>
                          <Text style={[styles.tableCell, styles.tableMetricText, { flex: 1.15 }]}>
                            {(row.label || row.metric.replace('_cm', '')).toUpperCase()}
                          </Text>
                          <Text style={styles.tableCell}>{row.tape_in.toFixed(1)}</Text>
                          <Text style={[styles.tableCell, { flex: 1.35 }]}>
                            {row.before_in.toFixed(1)} ({formatSignedIn(row.before_error_in)})
                          </Text>
                          <Text
                            style={[
                              styles.tableCell,
                              rowPass ? styles.tableTunedText : styles.tableFailText,
                              { flex: 1.35 },
                            ]}
                          >
                            {row.after_in.toFixed(1)} ({formatSignedIn(row.after_error_in)})
                          </Text>
                        </View>
                      );
                    })}
                    <View style={styles.tableSummaryRow}>
                      <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.15 }]}>
                        MAE
                      </Text>
                      <Text style={styles.tableCell}>—</Text>
                      <Text style={[styles.tableCell, styles.tableHeadText, { flex: 1.35 }]}>
                        {selectedM1bEval.maeBeforeIn != null
                          ? `${selectedM1bEval.maeBeforeIn.toFixed(2)} in`
                          : '—'}
                      </Text>
                      <Text
                        style={[
                          styles.tableCell,
                          selectedM1bEval.canConfirmPass
                            ? styles.tableTunedText
                            : styles.tableFailText,
                          { flex: 1.35 },
                        ]}
                      >
                        {selectedM1bEval.maeAfterIn != null
                          ? `${selectedM1bEval.maeAfterIn.toFixed(2)} in`
                          : '—'}
                      </Text>
                    </View>
                    <Text style={styles.helperText}>Units: cm · Target: MAE &lt; 2.0 cm</Text>
                  </View>
                );
              })()}

              {/* Before/After Overlay & Table Images Prominently Shown */}
              {m1OverlayImages.length > 0 && (
                <View style={styles.m1bOverlaySection}>
                  <Text style={styles.sectionSubLabel}>Before / After Visual Proof</Text>
                  {m1OverlayImages.map((ov, idx) => (
                    <View key={`m1b-ov-${ov.url}-${idx}`} style={styles.overlayItem}>
                      <Text style={styles.overlayLabel}>{ov.label}</Text>
                      <ExpoImage
                        source={{ uri: ov.url }}
                        style={styles.m1bOverlayImage}
                        contentFit="contain"
                        transition={200}
                      />
                    </View>
                  ))}
                </View>
              )}

              {/* 3-Subject Rollup Quick Switcher */}
              <View style={styles.subjectMiniStrip}>
                {m1SubjectProgress.map((subj) => {
                  const sb = getSubjectStatusBadge(subj.status);
                  const isCurrent = selectedJob.subject_id === subj.subjectId;
                  return (
                    <TouchableOpacity
                      key={`res-${subj.subjectId}`}
                      style={[
                        styles.subjectMiniChip,
                        isCurrent && styles.subjectMiniChipActive,
                      ]}
                      onPress={() => {
                        if (subj.latestTunedJob) {
                          setSelectedJobId(subj.latestTunedJob.id);
                        } else if (subj.latestJob) {
                          setSelectedJobId(subj.latestJob.id);
                        } else {
                          openCaptureForGate('M1b', subj.subjectId);
                        }
                      }}
                    >
                      <Text style={styles.subjectMiniId}>{subj.subjectId}</Text>
                      <View style={[styles.subjectMiniPill, { backgroundColor: sb.bg }]}>
                        <Text style={[styles.subjectMiniPillText, { color: sb.fg }]}>
                          {subj.maeAfterIn != null
                            ? `${sb.label} ${subj.maeAfterIn.toFixed(2)}in`
                            : sb.label}
                        </Text>
                      </View>
                    </TouchableOpacity>
                  );
                })}
              </View>
            </View>
          )}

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

            <ErrorBoundary label="3D viewer" onReset={() => setMeshChoice('primary_glb')}>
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
                studioTheme={studioTheme}
                onStudioThemeChange={setStudioTheme}
                onFpsUpdate={setFpsSample}
              />
            </ErrorBoundary>

            <View style={styles.viewerToggleRow}>
              <View style={styles.toggleItem}>
                <Text style={styles.toggleLabel}>Auto-rotate</Text>
                <Switch value={autoRotate} onValueChange={setAutoRotate} />
              </View>
              <View style={styles.toggleItem}>
                <Text style={styles.toggleLabel}>Wireframe</Text>
                <Switch value={wireframe} onValueChange={setWireframe} />
              </View>
              <View style={styles.toggleItem}>
                <Text style={styles.toggleLabel}>Dark studio</Text>
                <Switch
                  value={studioTheme === 'dark'}
                  onValueChange={(dark) => setStudioTheme(dark ? 'dark' : 'light')}
                />
              </View>
            </View>

            <Text style={styles.helperText} numberOfLines={1}>
              {activeGlbUri
                ? `Loaded: ${activeGlbUri.split('/').pop()}`
                : 'Showing built-in placeholder (no .glb returned yet)'}
            </Text>
          </View>

          {/* Measurements Table (for non-M1b jobs where prominent panel isn't shown) */}
          {remoteMeasurements && !showProminentM1Accuracy && (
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
                      MAE {cmToIn(remoteMeasurements.mae_after_cm).toFixed(2)} in{' '}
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
                      {untunedVal != null ? `${cmToIn(untunedVal).toFixed(1)}` : '—'}
                    </Text>
                    <Text style={styles.tableCell}>
                      {tapeVal != null ? `${cmToIn(tapeVal).toFixed(1)}` : '—'}
                    </Text>
                    <Text style={[styles.tableCell, styles.tableTunedText]}>
                      {tunedVal != null ? `${cmToIn(tunedVal).toFixed(1)}` : '—'}
                    </Text>
                  </View>
                );
              })}
              <Text style={styles.helperText}>Units: inches</Text>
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
            const extraOverlays = remainingOverlays.filter(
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
          {selectedJob && (() => {
            const isM1b = selectedJob.gate === 'M1b';
            const isAlreadyConfirmed = gatesMap[selectedJob.gate]?.status === 'confirmed';
            const blockConfirm =
              (isM1b && !selectedM1bEval.canConfirmPass) ||
              Boolean(selectedM2Completion?.isM2 && !selectedM2Completion.canConfirmPass);
            return (
              <View style={styles.card}>
                <View style={styles.fpsHeader}>
                  <Text style={styles.cardTitle}>
                    Confirm Gate {selectedJob.gate} ({SPIKE_GATE_MAP[selectedJob.gate].name})
                  </Text>
                  {isM1b && (
                    <View
                      style={[
                        styles.badge,
                        selectedM1bEval.canConfirmPass ? styles.goBadge : styles.noGoBadge,
                      ]}
                    >
                      <Text
                        style={[
                          styles.badgeText,
                          selectedM1bEval.canConfirmPass ? styles.goBadgeText : styles.noGoBadgeText,
                        ]}
                      >
                        {selectedM1bEval.badge}
                      </Text>
                    </View>
                  )}
                </View>
                <Text style={styles.helperText}>
                  Visual check: {SPIKE_GATE_MAP[selectedJob.gate].visualCheck}
                </Text>

                {blockConfirm && (
                  <View style={styles.noGoInlineBanner}>
                    <Text style={styles.noGoInlineBannerText}>{selectedM1bEval.reason}</Text>
                  </View>
                )}

                <View style={styles.confirmRow}>
                  <TouchableOpacity
                    style={[
                      styles.confirmPassLargeBtn,
                      blockConfirm && styles.confirmPassBlockedBtn,
                    ]}
                    onPress={() =>
                      handleConfirmGate(selectedJob.gate, 'confirmed', selectedJob, remoteMeasurements)
                    }
                    disabled={updatingGate === selectedJob.gate || blockConfirm}
                  >
                    <Text
                      style={[
                        styles.confirmPassLargeText,
                        blockConfirm && styles.confirmPassBlockedText,
                      ]}
                    >
                      {isAlreadyConfirmed
                        ? `Gate ${selectedJob.gate} Confirmed ✓`
                        : blockConfirm
                          ? 'NO-GO — Confirm PASS Blocked'
                          : isM1b
                            ? `Confirm M1b PASS (GO · ${selectedM1bEval.maeAfterIn?.toFixed(2)} in)`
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
            );
          })()}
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
  photoSlotStrip: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
  },
  photoSlotCard: {
    flex: 1,
    borderRadius: 10,
    borderWidth: 1.5,
    borderColor: '#CBD5E1',
    backgroundColor: '#F8FAFC',
    padding: 6,
    alignItems: 'center',
    position: 'relative',
  },
  photoSlotCardActive: {
    borderColor: '#2563EB',
    backgroundColor: '#EFF6FF',
  },
  photoSlotCardFilled: {
    borderColor: '#16A34A',
  },
  photoSlotThumb: {
    width: '100%',
    height: 64,
    borderRadius: 6,
    backgroundColor: '#0F172A',
    marginBottom: 4,
  },
  photoSlotEmpty: {
    width: '100%',
    height: 64,
    borderRadius: 6,
    backgroundColor: '#E2E8F0',
    alignItems: 'center',
    justifyContent: 'center',
    marginBottom: 4,
  },
  photoSlotAngle: {
    fontSize: 13,
    fontWeight: '700',
    color: '#475569',
  },
  photoSlotLabel: {
    fontSize: 11,
    fontWeight: '700',
    color: '#0F172A',
  },
  photoSlotSub: {
    fontSize: 10,
    color: '#64748B',
  },
  photoSlotClearBtn: {
    position: 'absolute',
    top: 3,
    right: 3,
    width: 18,
    height: 18,
    borderRadius: 9,
    backgroundColor: 'rgba(15, 23, 42, 0.75)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  photoSlotClearText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
    lineHeight: 14,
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
  gateCardNoGo: {
    borderColor: '#FCA5A5',
    backgroundColor: '#FEF2F2',
  },
  gateBadgesGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  goBadge: {
    backgroundColor: '#16A34A',
  },
  goBadgeText: {
    color: '#FFFFFF',
  },
  noGoBadge: {
    backgroundColor: '#DC2626',
  },
  noGoBadgeText: {
    color: '#FFFFFF',
  },
  goTagSoft: {
    backgroundColor: '#DCFCE7',
  },
  goTagSoftText: {
    color: '#166534',
  },
  noGoTagSoft: {
    backgroundColor: '#FEE2E2',
  },
  noGoTagSoftText: {
    color: '#991B1B',
  },
  noGoInlineBanner: {
    marginTop: 8,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#FEF2F2',
    borderWidth: 1,
    borderColor: '#FECACA',
  },
  noGoInlineBannerText: {
    fontSize: 11,
    fontWeight: '600',
    color: '#991B1B',
    lineHeight: 16,
  },
  actionNoGoBtn: {
    marginLeft: 'auto',
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderRadius: 8,
    backgroundColor: '#FEE2E2',
    borderWidth: 1,
    borderColor: '#FCA5A5',
  },
  actionNoGoText: {
    color: '#991B1B',
    fontSize: 11,
    fontWeight: '800',
  },
  newSubjectToggleBtn: {
    backgroundColor: '#EFF6FF',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 7,
    borderWidth: 1,
    borderColor: '#BFDBFE',
  },
  newSubjectToggleText: {
    fontSize: 11,
    fontWeight: '700',
    color: '#1D4ED8',
  },
  sectionSubLabel: {
    fontSize: 11,
    fontWeight: '700',
    color: '#475569',
    textTransform: 'uppercase',
    letterSpacing: 0.4,
    marginTop: 4,
    marginBottom: 6,
  },
  subjectCardRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
  },
  subjectCohortCard: {
    flex: 1,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: '#CBD5E1',
    borderRadius: 10,
    padding: 8,
    alignItems: 'center',
    gap: 5,
  },
  subjectCohortCardActive: {
    backgroundColor: '#EFF6FF',
    borderColor: '#2563EB',
    borderWidth: 1.5,
  },
  subjectCohortId: {
    fontSize: 12,
    fontWeight: '700',
    color: '#334155',
  },
  subjectCohortIdActive: {
    color: '#1D4ED8',
  },
  subjectCohortPill: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 999,
  },
  subjectCohortPillText: {
    fontSize: 9.5,
    fontWeight: '800',
  },
  createSubjectRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 10,
  },
  createSubjectBtn: {
    backgroundColor: '#2563EB',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 8,
  },
  createSubjectBtnText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  subjectMiniStrip: {
    flexDirection: 'row',
    gap: 6,
    marginTop: 10,
  },
  subjectMiniChip: {
    flex: 1,
    backgroundColor: '#F8FAFC',
    borderWidth: 1,
    borderColor: '#E2E8F0',
    borderRadius: 8,
    paddingVertical: 6,
    paddingHorizontal: 6,
    alignItems: 'center',
    gap: 3,
  },
  subjectMiniChipActive: {
    borderColor: '#2563EB',
    backgroundColor: '#EFF6FF',
  },
  subjectMiniId: {
    fontSize: 10.5,
    fontWeight: '700',
    color: '#334155',
  },
  subjectMiniPill: {
    paddingHorizontal: 6,
    paddingVertical: 1.5,
    borderRadius: 999,
  },
  subjectMiniPillText: {
    fontSize: 9,
    fontWeight: '800',
  },
  m1bCardGo: {
    borderColor: '#4ADE80',
    borderWidth: 1.5,
    backgroundColor: '#F0FDF4',
  },
  m1bCardNoGo: {
    borderColor: '#F87171',
    borderWidth: 1.5,
    backgroundColor: '#FEF2F2',
  },
  m1bHeaderRow: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    justifyContent: 'space-between',
    gap: 10,
    marginBottom: 10,
  },
  m1bReasonText: {
    fontSize: 12,
    color: '#334155',
    lineHeight: 17,
  },
  hardGateLargeBadge: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
  hardGateLargeBadgeText: {
    fontSize: 13,
    fontWeight: '900',
    letterSpacing: 0.5,
  },
  kpiRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
  },
  kpiBox: {
    flex: 1,
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E2E8F0',
    borderRadius: 9,
    paddingVertical: 8,
    paddingHorizontal: 8,
    alignItems: 'center',
  },
  kpiBoxGo: {
    borderColor: '#86EFAC',
    backgroundColor: '#DCFCE7',
  },
  kpiBoxNoGo: {
    borderColor: '#FCA5A5',
    backgroundColor: '#FEE2E2',
  },
  kpiLabel: {
    fontSize: 10.5,
    fontWeight: '700',
    color: '#64748B',
    marginBottom: 2,
  },
  kpiValue: {
    fontSize: 15,
    fontWeight: '800',
    color: '#0F172A',
  },
  kpiValueGo: {
    color: '#166534',
  },
  kpiValueNoGo: {
    color: '#991B1B',
  },
  multiSeedBox: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E2E8F0',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 8,
    marginBottom: 10,
  },
  multiSeedTitle: {
    fontSize: 11.5,
    fontWeight: '700',
    color: '#0F172A',
    marginBottom: 2,
  },
  multiSeedStats: {
    fontSize: 11,
    color: '#475569',
    lineHeight: 16,
  },
  m1bTableWrap: {
    backgroundColor: '#FFFFFF',
    borderWidth: 1,
    borderColor: '#E2E8F0',
    borderRadius: 9,
    padding: 10,
    marginBottom: 10,
  },
  tableSummaryRow: {
    flexDirection: 'row',
    paddingTop: 7,
    paddingBottom: 2,
    borderTopWidth: 1.5,
    borderTopColor: '#CBD5E1',
    marginTop: 2,
  },
  tableFailText: {
    fontWeight: '800',
    color: '#DC2626',
  },
  m1bOverlaySection: {
    marginTop: 2,
    marginBottom: 4,
  },
  m1bOverlayImage: {
    width: '100%',
    height: 230,
    borderRadius: 8,
    backgroundColor: '#111318',
  },
  confirmPassBlockedBtn: {
    backgroundColor: '#FEE2E2',
    borderWidth: 1,
    borderColor: '#FCA5A5',
  },
  confirmPassBlockedText: {
    color: '#991B1B',
  },
});

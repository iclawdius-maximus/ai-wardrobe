import {
  M2_REQUIRED_POSE_COUNT,
  getM2DrapeCompletion,
  isM2Gate,
  type DrapePoseArtifact,
  type SpikeJobRow,
} from '../../lib/spike';

function makePose(
  pose: string,
  label: string,
  status: DrapePoseArtifact['status'],
  glbUrl: string | null = `https://example.com/${pose}.glb`
): DrapePoseArtifact {
  return {
    pose,
    label,
    status,
    glb_url: status === 'complete' ? glbUrl : null,
    sanity:
      status === 'complete'
        ? {
            passed: true,
            has_clipping: false,
            has_floating: false,
            clipping_vertex_count: 0,
            floating_vertex_count: 0,
            min_clearance_mm: 5.0,
            median_clearance_mm: 15.2,
            p95_clearance_mm: 32.0,
          }
        : null,
  };
}

function makeM2Job(
  gate: 'M2a' | 'M2b',
  poses: DrapePoseArtifact[],
  allCompleteOverride?: boolean
): SpikeJobRow {
  const completedCount = poses.filter((p) => p.status === 'complete').length;
  return {
    id: 'job-1',
    subject_id: 'subject_01',
    gate,
    status: completedCount === 4 ? 'complete' : 'running',
    photo_url: null,
    measurements: null,
    artifact_urls: {
      contact_sheet_url: 'https://example.com/contact_sheet.png',
      drape: {
        gate,
        garment_type: 'tee',
        is_stand_in: true,
        body_source: 'tuned',
        contact_sheet_url: 'https://example.com/contact_sheet.png',
        total_poses: 4,
        completed_poses: completedCount,
        all_poses_complete: allCompleteOverride ?? completedCount === 4,
        poses,
      },
    },
    progress_message: null,
    error: null,
    created_at: '2026-11-27T18:00:00Z',
    updated_at: '2026-11-27T18:01:00Z',
  };
}

describe('M2 Garment Drape Gate Completion Rules', () => {
  test('isM2Gate identifies M2a and M2b only', () => {
    expect(isM2Gate('M2a')).toBe(true);
    expect(isM2Gate('M2b')).toBe(true);
    expect(isM2Gate('M0a')).toBe(false);
    expect(isM2Gate('M1b')).toBe(false);
    expect(isM2Gate('M3b')).toBe(false);
    expect(isM2Gate('M5')).toBe(false);
  });

  test('disables Confirm PASS for M2a/M2b when no drape job exists yet', () => {
    const resA = getM2DrapeCompletion('M2a', null, null);
    expect(resA.isM2).toBe(true);
    expect(resA.canConfirmPass).toBe(false);
    expect(resA.completedPoses).toBe(0);
    expect(resA.totalPoses).toBe(M2_REQUIRED_POSE_COUNT);
    expect(resA.reason).toBeTruthy();

    const resB = getM2DrapeCompletion('M2b', null, null);
    expect(resB.canConfirmPass).toBe(false);
  });

  test('disables Confirm PASS when only 3 of 4 poses complete', () => {
    const job = makeM2Job('M2b', [
      makePose('a_pose_front', 'A-Pose Front', 'complete'),
      makePose('a_pose_side', 'A-Pose Side', 'complete'),
      makePose('a_pose_back', 'A-Pose Back', 'complete'),
      makePose('a_pose_three_quarter', 'A-Pose 3/4', 'running'),
    ]);

    const res = getM2DrapeCompletion('M2b', job);
    expect(res.completedPoses).toBe(3);
    expect(res.allPosesComplete).toBe(false);
    expect(res.canConfirmPass).toBe(false);
    expect(res.reason).toContain('3/4');
  });

  test('disables Confirm PASS when one pose failed', () => {
    const job = makeM2Job('M2a', [
      makePose('a_pose_front', 'A-Pose Front', 'complete'),
      makePose('a_pose_side', 'A-Pose Side', 'complete'),
      makePose('a_pose_back', 'A-Pose Back', 'failed'),
      makePose('a_pose_three_quarter', 'A-Pose 3/4', 'complete'),
    ]);

    const res = getM2DrapeCompletion('M2a', job);
    expect(res.completedPoses).toBe(3);
    expect(res.canConfirmPass).toBe(false);
  });

  test('enables Confirm PASS for M2a and M2b only when all 4 poses complete', () => {
    const fourComplete = [
      makePose('a_pose_front', 'A-Pose Front', 'complete'),
      makePose('a_pose_side', 'A-Pose Side', 'complete'),
      makePose('a_pose_back', 'A-Pose Back', 'complete'),
      makePose('a_pose_three_quarter', 'A-Pose 3/4', 'complete'),
    ];

    const resA = getM2DrapeCompletion('M2a', makeM2Job('M2a', fourComplete));
    expect(resA.completedPoses).toBe(4);
    expect(resA.allPosesComplete).toBe(true);
    expect(resA.canConfirmPass).toBe(true);
    expect(resA.reason).toBeNull();

    const resB = getM2DrapeCompletion('M2b', makeM2Job('M2b', fourComplete));
    expect(resB.completedPoses).toBe(4);
    expect(resB.allPosesComplete).toBe(true);
    expect(resB.canConfirmPass).toBe(true);
    expect(resB.reason).toBeNull();
  });

  test('does not block non-M2 gates', () => {
    const res = getM2DrapeCompletion('M1b', null, null);
    expect(res.isM2).toBe(false);
    expect(res.canConfirmPass).toBe(true);
  });
});

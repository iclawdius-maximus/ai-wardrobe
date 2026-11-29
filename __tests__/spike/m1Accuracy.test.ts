import {
  M1_TEST_SUBJECTS,
  evaluateM1bHardGate,
  sanitizeSpikeSubjectId,
  suggestNextSubjectId,
  summarizeM1Subjects,
  type SpikeJobRow,
} from '../../lib/spike';

function makeJob(overrides: Partial<SpikeJobRow> = {}): SpikeJobRow {
  return {
    id: 'job-1',
    subject_id: 'subject_01',
    gate: 'M1b',
    status: 'complete',
    photo_url: null,
    measurements: { chest_cm: 96.5, waist_cm: 81.0, hips_cm: 98.5 },
    artifact_urls: null,
    progress_message: 'Complete',
    error: null,
    created_at: '2026-11-27T18:00:00Z',
    updated_at: '2026-11-27T18:01:00Z',
    ...overrides,
  };
}

describe('M1b hard gate evaluation (GO / NO-GO)', () => {
  it('returns GO and allows Confirm PASS when worker reports MAE < 2.0 cm', () => {
    const job = makeJob({
      artifact_urls: {
        measurements_summary: {
          subject_id: 'subject_01',
          gate: 'M1b',
          mae_before_cm: 4.12,
          mae_after_cm: 0.18,
          passes_m1b_gate: true,
          verdict: 'PASS',
          go_no_go: 'GO',
        },
      },
    });

    const res = evaluateM1bHardGate({ job });
    expect(res.badge).toBe('GO');
    expect(res.canConfirmPass).toBe(true);
    expect(res.verdict).toBe('PASS');
    expect(res.maeAfterIn).toBeCloseTo(0.18 / 2.54, 5);
  });

  it('returns NO-GO and blocks Confirm PASS when MAE >= 2.0 cm (including exact 2.0 boundary)', () => {
    const jobAtBoundary = makeJob({
      artifact_urls: {
        measurements_summary: {
          mae_before_cm: 5.0,
          mae_after_cm: 2.0,
          passes_m1b_gate: false,
          verdict: 'FAIL',
          go_no_go: 'NO-GO',
        },
      },
    });

    const res = evaluateM1bHardGate({ job: jobAtBoundary });
    expect(res.badge).toBe('NO-GO');
    expect(res.canConfirmPass).toBe(false);
    expect(res.verdict).toBe('FAIL');
  });

  it('returns NO-GO when no tuned MAE is reported yet or job is still running', () => {
    const running = makeJob({ status: 'running', artifact_urls: null });
    expect(evaluateM1bHardGate({ job: running }).canConfirmPass).toBe(false);
    expect(evaluateM1bHardGate({ job: running }).badge).toBe('NO-GO');

    const untuned = makeJob({
      artifact_urls: {
        measurements_summary: {
          untuned: { chest_cm: 98.0, waist_cm: 83.0, hips_cm: 99.0 },
          mae_after_cm: null,
        },
      },
    });
    expect(evaluateM1bHardGate({ job: untuned }).canConfirmPass).toBe(false);
    expect(evaluateM1bHardGate({ job: untuned }).badge).toBe('NO-GO');
  });

  it('respects worker FAIL verdict even if MAE number is missing or tampered', () => {
    const rejected = makeJob({
      artifact_urls: {
        hard_gate_verdict: 'FAIL',
        measurements_summary: {
          mae_after_cm: 1.5,
          passes_m1b_gate: false,
          verdict: 'FAIL',
        },
      },
    });
    const res = evaluateM1bHardGate({ job: rejected });
    expect(res.canConfirmPass).toBe(false);
    expect(res.badge).toBe('NO-GO');
  });
});

describe('Multi-subject M1 flow helpers', () => {
  it('sanitizes custom subject IDs and suggests sequential subject_XX names', () => {
    expect(sanitizeSpikeSubjectId(' Subject 04! ')).toBe('subject_04');
    expect(suggestNextSubjectId(['public_test', ...M1_TEST_SUBJECTS])).toBe('subject_04');
    expect(suggestNextSubjectId(['subject_01', 'subject_03'])).toBe('subject_02');
  });

  it('summarizes 3-subject cohort status across subject_01, subject_02, subject_03', () => {
    const jobs: SpikeJobRow[] = [
      makeJob({
        id: 'j1',
        subject_id: 'subject_01',
        gate: 'M1b',
        artifact_urls: {
          measurements_summary: {
            mae_before_cm: 4.0,
            mae_after_cm: 0.25,
            passes_m1b_gate: true,
            verdict: 'PASS',
          },
        },
      }),
      makeJob({
        id: 'j2',
        subject_id: 'subject_02',
        gate: 'M1b',
        artifact_urls: {
          measurements_summary: {
            mae_before_cm: 5.2,
            mae_after_cm: 2.6,
            passes_m1b_gate: false,
            verdict: 'FAIL',
          },
        },
      }),
      makeJob({
        id: 'j3',
        subject_id: 'subject_03',
        gate: 'M1a',
        photo_url: 'https://example.com/s3.jpg',
        measurements: null,
        artifact_urls: {
          measurements_summary: {
            untuned: { chest_cm: 95, waist_cm: 78, hips_cm: 97 },
            mae_after_cm: null,
          },
        },
      }),
    ];

    const summary = summarizeM1Subjects(jobs);
    expect(summary.map((s) => [s.subjectId, s.status])).toEqual([
      ['subject_01', 'GO'],
      ['subject_02', 'NO-GO'],
      ['subject_03', 'CAPTURED'],
    ]);
  });
});

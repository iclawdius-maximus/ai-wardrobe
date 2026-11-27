import {
  BodyFitService,
  M1B_HARD_GATE_MAE_CM,
  clampAnnySemanticParams,
  evaluateCircumferenceMae,
} from '../../lib/avatar';

describe('AnnyBody & BodyFitService', () => {
  it('clamps Anny semantic parameters into [0, 1]', () => {
    const params = clampAnnySemanticParams({
      height: 1.5,
      weight: -0.2,
      muscle: Number.NaN,
      gender: 0.75,
    });
    expect(params.height).toBe(1);
    expect(params.weight).toBe(0);
    expect(params.muscle).toBe(0.5);
    expect(params.gender).toBe(0.75);
  });

  it('evaluates circumference MAE against the M1b < 2cm hard gate', () => {
    const pass = evaluateCircumferenceMae(
      { chest_cm: 97.1, waist_cm: 81.4, hips_cm: 98.0 },
      { chest_cm: 96.5, waist_cm: 81.0, hips_cm: 98.5 }
    );
    expect(pass.maeCm).toBeLessThan(M1B_HARD_GATE_MAE_CM);
    expect(pass.passesHardGate).toBe(true);

    const fail = evaluateCircumferenceMae(
      { chest_cm: 102.0, waist_cm: 87.0, hips_cm: 104.0 },
      { chest_cm: 96.5, waist_cm: 81.0, hips_cm: 98.5 }
    );
    expect(fail.maeCm).toBeGreaterThanOrEqual(M1B_HARD_GATE_MAE_CM);
    expect(fail.passesHardGate).toBe(false);
  });

  it('produces a tuned placeholder Anny body when tape priors are provided', async () => {
    const service = new BodyFitService();
    const res = await service.fitFromClothedPhotos({
      userId: 'subject_01',
      photos: [{ uri: 'file:///front.jpg', angle: 'front' }],
      priors: {
        height_cm: 175,
        chest_cm: 96.5,
        waist_cm: 81.0,
        hips_cm: 98.5,
      },
    });

    expect(res.status).toBe('complete');
    expect(res.isPlaceholder).toBe(true);
    expect(res.body.topology).toBe('naver-anny-14k');
    expect(res.body.license).toBe('Apache-2.0');
    expect(res.body.tuningReport).toBeDefined();
    expect(res.body.tuningReport?.passesHardGate).toBe(true);
    expect(res.body.tuningReport?.afterMaeCm).toBeLessThan(M1B_HARD_GATE_MAE_CM);
  });
});

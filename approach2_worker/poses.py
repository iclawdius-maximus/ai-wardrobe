"""Shared P1 Pose Catalog, QA Thresholds, Storage Paths, and Fan-Out Constants.

Single source of truth imported by both `approach2_engine` (Fly CPU server)
and `approach2_worker` (RunPod GPU worker bundle). Zero heavy ML imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, FrozenSet, List, Optional, Tuple

NEUTRAL_POSE_ID: str = "neutral_standing"

# Concurrency cap for non-interactive (background fan-out) jobs per subject.
# Interactive jobs (`avatar`, `garment_digitize`, `outfit_render`, `measure`,
# `vlm_audit`) bypass this cap and are never blocked by fan-out jobs.
FANOUT_MAX_CONCURRENT_PER_SUBJECT: int = 2

FANOUT_JOB_TYPES: FrozenSet[str] = frozenset({"avatar_pose", "garment_pose_render"})
INTERACTIVE_JOB_TYPES: FrozenSet[str] = frozenset(
    {
        "measure",
        "avatar",
        "garment_digitize",
        "outfit_render",
        "vlm_audit",
        "watch_plate_segmentation",
        "watch_render",
    }
)
VALID_JOB_TYPES: FrozenSet[str] = INTERACTIVE_JOB_TYPES | FANOUT_JOB_TYPES

# QA guardrails per docs/POSES-AND-STYLE-ENGINE-SPEC.md §3.3 & §8
POSE_FRONTAL_MIN_ARCFACE: float = 0.65
POSE_YAW_MIN_ARCFACE: float = 0.45
POSE_BODY_HEIGHT_TOLERANCE_PCT: float = 0.02  # +/- 2% of neutral twin
POSE_MIN_DISTINCTNESS_DIFF: float = 8.0  # mean abs diff on 96x96 grayscale thumb (0-255 scale)
POSE_MAX_SEED_RETRIES: int = 2
POSE_RETRY_SEED_OFFSET: int = 17

# Stage values for job queue scheduling
STAGE_QUEUED: str = "queued"
STAGE_WAITING_SLOT: str = "waiting_slot"
CLAIMABLE_PENDING_STAGES: FrozenSet[str] = frozenset(
    {STAGE_QUEUED, "requeued_after_restart"}
)


@dataclass(frozen=True)
class PoseSpec:
    pose_id: str
    label: str
    description: str
    active: bool
    is_neutral: bool
    rollout: str
    arcface_min_cosine: float
    prompt_template: str

    def to_catalog_dict(self) -> Dict[str, object]:
        return {
            "pose_id": self.pose_id,
            "label": self.label,
            "description": self.description,
            "active": self.active,
            "is_neutral": self.is_neutral,
            "rollout": self.rollout,
            "arcface_min_cosine": self.arcface_min_cosine,
        }


_POSE_PROMPT_GUARDRAILS: str = (
    "Keep the exact hair, skin tone, body proportions, height, lighting, and plain #EEF0F3 "
    "studio backdrop from Picture 1 verbatim. "
    "Do NOT remove or change any clothing. Do NOT cross the legs/ankles unless specified. "
    "The result MUST be distinctly different from Picture 1 in pose while unmistakably "
    "the same person in the same outfit."
)

# P1 Starter Pose Catalog (Spec §3.1 + Addendum A):
#   - neutral_standing: existing canonical S1/S2 twin (NEVER requires a new job)
#   - three_quarter_turn: P1 active non-neutral pose (yaw ~30 deg, ArcFace >= 0.45 — 5x A100 evidence: identity-preserving yaw renders score 0.43-0.50)
#   - hand_on_hip: P1 active non-neutral pose (frontal, ArcFace >= 0.65)
POSE_CATALOG: Dict[str, PoseSpec] = {
    "neutral_standing": PoseSpec(
        pose_id="neutral_standing",
        label="Neutral",
        description="Frontal standing pose, arms relaxed at sides (default twin).",
        active=True,
        is_neutral=True,
        rollout="existing",
        arcface_min_cosine=POSE_FRONTAL_MIN_ARCFACE,
        prompt_template="",
    ),
    "three_quarter_turn": PoseSpec(
        pose_id="three_quarter_turn",
        label="3/4 Turn",
        description="Entire body including head rotated ~30 degrees to a three-quarter angle, face clearly visible.",
        active=True,
        is_neutral=False,
        rollout="P1",
        arcface_min_cosine=POSE_YAW_MIN_ARCFACE,
        prompt_template=(
            "Turn the ENTIRE body of the person from Picture 1 to a 30-degree three-quarter angle "
            "INCLUDING THE HEAD TURNING WITH THE BODY — the face must remain clearly visible "
            "(same face, same expression) while torso, hips, and feet all rotate 30 degrees. "
            "Keep both feet planted on the floor. "
            "Preserve the EXACT clothing worn in Picture 1 (same t-shirt/top and pants, same colors, "
            "same fit) on every body part. "
            + _POSE_PROMPT_GUARDRAILS
        ),
    ),
    "hand_on_hip": PoseSpec(
        pose_id="hand_on_hip",
        label="Hand on Hip",
        description="One hand firmly on hip with bent elbow, weight visibly shifted to opposite leg, feet apart.",
        active=True,
        is_neutral=False,
        rollout="P1",
        arcface_min_cosine=POSE_FRONTAL_MIN_ARCFACE,
        prompt_template=(
            "Reposition the person from Picture 1: place ONE hand firmly on the hip, bend that arm "
            "at the elbow, shift body weight visibly onto the OPPOSITE leg so the hip line tilts, "
            "keep the other arm relaxed at the side, feet shoulder-width apart (do NOT cross the ankles). "
            "Face the camera. "
            "Preserve the EXACT clothing worn in Picture 1 (same t-shirt/top and pants, same colors) "
            "and the same face. "
            + _POSE_PROMPT_GUARDRAILS
        ),
    ),
    "wrist_show": PoseSpec(
        pose_id="wrist_show",
        label="Wrist Show",
        description="Frontal standing pose with one forearm bent forward across the mid-torso so the outer wrist is clearly displayed toward the camera.",
        active=True,
        is_neutral=False,
        rollout="P2",
        arcface_min_cosine=POSE_FRONTAL_MIN_ARCFACE,
        prompt_template=(
            "Reposition the person from Picture 1 into a natural frontal standing pose that showcases the wrist: "
            "raise the LEFT forearm gently across the lower chest / upper waist with the elbow bent ~90 degrees "
            "and the outer wrist and back of the hand angled cleanly toward the camera so the wrist area is fully "
            "visible, unobstructed, and in sharp focus; relax the fingers naturally without clenching a fist. "
            "Keep the right arm relaxed naturally at the side and both feet planted shoulder-width apart "
            "(do NOT cross the ankles). Face the camera squarely with the same head orientation and expression. "
            "If wearing long sleeves, pull the left sleeve cuff slightly back by ~2 cm just above the wrist bone "
            "so the wrist is clearly exposed without altering the garment fabric, color, or fit. "
            "If a watch is already worn on the wrist, keep the watch clearly visible and completely unchanged. "
            "Preserve the EXACT clothing worn in Picture 1 (same t-shirt/top and pants, same colors) and the same face. "
            + _POSE_PROMPT_GUARDRAILS
        ),
    ),
}

P1_ACTIVE_POSE_IDS: Tuple[str, ...] = tuple(
    pid for pid, spec in POSE_CATALOG.items() if spec.active and spec.rollout in ("existing", "P1")
)
P1_NON_NEUTRAL_POSE_IDS: Tuple[str, ...] = tuple(
    pid
    for pid, spec in POSE_CATALOG.items()
    if spec.active and not spec.is_neutral and spec.rollout == "P1"
)


def normalize_pose_id(pose_id: Optional[str]) -> str:
    """Return canonical pose_id, defaulting blank/None to `neutral_standing`."""
    cleaned = str(pose_id or "").strip().lower()
    return cleaned or NEUTRAL_POSE_ID


def is_neutral_pose(pose_id: Optional[str]) -> bool:
    return normalize_pose_id(pose_id) == NEUTRAL_POSE_ID


def is_fanout_job_type(job_type: Optional[str]) -> bool:
    return str(job_type or "").strip().lower() in FANOUT_JOB_TYPES


def get_pose_spec(pose_id: Optional[str]) -> Optional[PoseSpec]:
    return POSE_CATALOG.get(normalize_pose_id(pose_id))


def get_active_poses() -> List[PoseSpec]:
    return [spec for spec in POSE_CATALOG.values() if spec.active]


def get_fanout_pose_ids() -> Tuple[str, ...]:
    """Return active non-neutral pose IDs enrolled in automatic P1 fan-out (excludes P2 on-demand poses)."""
    return tuple(
        pid
        for pid, spec in POSE_CATALOG.items()
        if spec.active and not spec.is_neutral and spec.rollout == "P1"
    )


def get_active_non_neutral_poses() -> List[PoseSpec]:
    """Return active P1 non-neutral poses (neutral_standing and P2 on-demand poses NEVER auto-fan-out)."""
    fanout_ids = set(get_fanout_pose_ids())
    return [
        spec
        for pid, spec in POSE_CATALOG.items()
        if pid in fanout_ids
    ]


def _safe_path_segment(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", str(value or "").strip())
    return cleaned or fallback


def pose_avatar_storage_path(subject_id: str, pose_id: str) -> str:
    """Canonical storage path for a posed twin: `captures/<subjectId>/poses/<poseId>/avatar_pose.png`."""
    subj = _safe_path_segment(subject_id, "subject")
    pose = _safe_path_segment(normalize_pose_id(pose_id), NEUTRAL_POSE_ID)
    return f"captures/{subj}/poses/{pose}/avatar_pose.png"


def pose_layer_storage_path(
    subject_id: str,
    pose_id: str,
    garment_id: str,
    z_index: int,
    slot: str = "layer",
) -> str:
    """Canonical storage path for a pose-scoped RGBA garment layer asset."""
    subj = _safe_path_segment(subject_id, "subject")
    pose = _safe_path_segment(normalize_pose_id(pose_id), NEUTRAL_POSE_ID)
    gid = _safe_path_segment(garment_id, "garment")
    safe_slot = _safe_path_segment(slot, "layer")
    return f"captures/{subj}/poses/{pose}/layer_{int(z_index)}_{safe_slot}_{gid}.png"

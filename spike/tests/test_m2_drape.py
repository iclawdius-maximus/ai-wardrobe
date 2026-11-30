"""Unit & integration tests for M2 Garment Drape (m2_drape.py + worker.py)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional, Any, Dict, List, Optional
from unittest import mock

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parents[1]
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

import common  # noqa: E402
import m2_drape  # noqa: E402
import worker  # noqa: E402


class FakeSupabaseClient:
    """In-memory mock of SupabaseRestClient for headless worker verification."""

    def __init__(self) -> None:
        self.uploads: List[Dict[str, str]] = []
        self.job_updates: List[Dict[str, Any]] = []
        self.gate_syncs: List[Dict[str, Any]] = []

    def upload_file(self, local_path: Path, object_path: str) -> str:
        p = Path(local_path)
        assert p.exists(), f"Expected file to exist before upload: {p}"
        url = f"https://example.supabase.co/storage/v1/object/public/spike-artifacts/{object_path}"
        self.uploads.append({"local": str(p), "object_path": object_path, "url": url})
        return url

    def update_job(self, job_id: str, payload: Dict[str, Any]) -> None:
        self.job_updates.append({"job_id": job_id, "payload": payload})

    def sync_gate_ready(
        self,
        gate: str,
        job_id: str,
        artifact_urls: Dict[str, Any],
        metrics: Dict[str, Any],
        summary: str,
        hard_gate_passed: Optional[bool] = None,
    ) -> None:
        self.gate_syncs.append({
            "gate": gate,
            "job_id": job_id,
            "artifact_urls": artifact_urls,
            "metrics": metrics,
            "summary": summary,
        })

    def download_photo(self, photo_url: str, dest_dir: Path) -> Path:
        raise NotImplementedError("Not used in M2 unit tests")


class TestM2Drape(unittest.TestCase):
    def test_bundled_standin_quad_tee_mesh(self) -> None:
        self.assertTrue(
            m2_drape.STANDIN_TEE_OBJ_PATH.exists(),
            "Bundled stand-in quad tee OBJ must exist at spike/assets/standin_tee.obj",
        )
        verts, tris, info = m2_drape.load_obj_mesh(m2_drape.STANDIN_TEE_OBJ_PATH)
        self.assertTrue(info["is_stand_in"])
        self.assertGreater(info["quad_count"], 100)
        self.assertEqual(info["triangle_count"], info["quad_count"] * 2)
        self.assertEqual(verts.shape[1], 3)
        self.assertEqual(tris.shape[1], 3)

    def test_resolve_body_npz_tuned_and_untuned_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subj = Path(tmp) / "subject_01"
            subj.mkdir(parents=True)
            bv, bf = common.create_synthetic_body_mesh()
            untuned = subj / "anny_mesh.npz"
            tuned = subj / "anny_tuned.npz"
            np.savez_compressed(untuned, vertices=bv, faces=bf)

            # M0-only subject: requesting anny_tuned.npz falls back to anny_mesh.npz
            resolved, source = m2_drape.resolve_body_npz(tuned, subject_dir=subj)
            self.assertEqual(resolved, untuned)
            self.assertEqual(source, "untuned")

            # M1-tuned subject: prefers anny_tuned.npz
            np.savez_compressed(tuned, vertices=bv, faces=bf)
            resolved2, source2 = m2_drape.resolve_body_npz(None, subject_dir=subj)
            self.assertEqual(resolved2, tuned)
            self.assertEqual(source2, "tuned")

    def test_evaluate_drape_sanity_clipping_and_floating(self) -> None:
        bv, _ = common.create_synthetic_body_mesh()
        g_ok, g_faces, pinned = m2_drape.build_stock_garment_shell(bv, "tee")
        draped, qa = m2_drape.simulate_drape_pbd(g_ok, g_faces, pinned, bv)
        self.assertTrue(qa["sanity"]["passed"], f"Expected clean drape sanity pass: {qa['sanity']}")
        self.assertFalse(qa["sanity"]["has_clipping"])
        self.assertFalse(qa["sanity"]["has_floating"])

        # Synthetic clipping: shrink garment inside body
        clipped = draped.copy()
        clipped[:, 0] *= 0.45
        clipped[:, 2] *= 0.45
        clip_sanity = m2_drape.evaluate_drape_sanity(clipped, bv)
        self.assertFalse(clip_sanity["passed"])
        self.assertTrue(clip_sanity["has_clipping"])
        self.assertGreater(clip_sanity["clipping_vertex_count"], 0)

        # Synthetic floating: push garment 15cm away from body
        floated = draped.copy()
        floated[:, 0] += 0.15
        float_sanity = m2_drape.evaluate_drape_sanity(floated, bv)
        self.assertFalse(float_sanity["passed"])
        self.assertTrue(float_sanity["has_floating"])
        self.assertGreater(float_sanity["floating_vertex_count"], 0)

    def test_run_drape_4_poses_outputs_glbs_and_contact_sheet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exports_dir = tmp_path / "exports"
            runs_dir = tmp_path / "runs"
            subj = runs_dir / "subject_01"
            subj.mkdir(parents=True)
            bv, bf = common.create_synthetic_body_mesh()
            tuned = subj / "anny_tuned.npz"
            np.savez_compressed(tuned, vertices=bv, faces=bf)

            with mock.patch.object(m2_drape, "DEFAULT_EXPORTS_DIR", exports_dir), mock.patch.object(
                common, "DEFAULT_EXPORTS_DIR", exports_dir
            ), mock.patch.object(
                m2_drape,
                "update_exports_manifest",
                wraps=lambda **kw: common.update_exports_manifest(**kw, exports_dir=exports_dir),
            ):
                res = m2_drape.run_drape(
                    body_npz=tuned,
                    subject_id="subject_01",
                    garment_type="tee",
                    poses=m2_drape.STANDARD_POSES,
                    out_dir=runs_dir,
                    force=True,
                )

            metrics = res["metrics"]
            outputs = res["outputs"]
            self.assertEqual(metrics["body_source"], "tuned")
            self.assertEqual(metrics["garment_source"], "bundled_standin_quad_tee")
            self.assertTrue(metrics["is_stand_in"])
            self.assertEqual(metrics["completed_poses"], 4)
            self.assertEqual(metrics["total_poses"], 4)
            self.assertTrue(metrics["all_poses_complete"])
            self.assertTrue(metrics["sanity_check"]["passed"])

            sheet_path = Path(outputs["contact_sheet_png"])
            self.assertTrue(sheet_path.exists())
            self.assertEqual(sheet_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            for pose in m2_drape.STANDARD_POSES:
                detail = outputs["poses"][pose]
                self.assertEqual(detail["status"], "complete")
                glb_path = Path(detail["draped_glb"])
                self.assertTrue(glb_path.exists())
                # Valid binary glTF 2.0 header magic 'glTF'
                self.assertEqual(glb_path.read_bytes()[:4], b"glTF")

    def test_legacy_poses_backward_compatible(self) -> None:
        bv, _ = common.create_synthetic_body_mesh()
        for legacy_pose in ("a_pose", "t_pose", "relaxed_stand", "quarter_turn"):
            posed, azim = m2_drape.apply_pose_deformation(bv, legacy_pose)
            self.assertEqual(posed.shape, bv.shape)
            self.assertIsInstance(azim, float)

    def test_worker_handles_m2a_and_m2b_and_reports_sanity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            exports_dir = tmp_path / "exports"
            runs_dir = tmp_path / "runs"
            cache_dir = tmp_path / "cache"
            subj = runs_dir / "subject_01"
            subj.mkdir(parents=True)
            bv, bf = common.create_synthetic_body_mesh()
            # M0-only subject (untuned anny_mesh.npz only) to test untuned fallback too
            np.savez_compressed(subj / "anny_mesh.npz", vertices=bv, faces=bf)

            client = FakeSupabaseClient()
            w = worker.SpikeJobWorker(
                client=client,  # type: ignore[arg-type]
                out_dir=runs_dir,
                cache_dir=cache_dir,
                synthetic=True,
                force=False,
            )

            with mock.patch.object(m2_drape, "DEFAULT_EXPORTS_DIR", exports_dir), mock.patch.object(
                common, "DEFAULT_EXPORTS_DIR", exports_dir
            ), mock.patch.object(
                m2_drape,
                "update_exports_manifest",
                wraps=lambda **kw: common.update_exports_manifest(**kw, exports_dir=exports_dir),
            ):
                w.process_job({
                    "id": "job-m2b-12345678",
                    "subject_id": "subject_01",
                    "gate": "M2b",
                    "photo_url": None,
                    "measurements": {},
                })

            self.assertGreaterEqual(len(client.job_updates), 5)
            final_update = client.job_updates[-1]["payload"]
            self.assertEqual(final_update["status"], "complete")
            self.assertIn("Sanity PASS", final_update["progress_message"])

            drape = final_update["artifact_urls"]["drape"]
            self.assertEqual(drape["body_source"], "untuned")
            self.assertTrue(drape["all_poses_complete"])
            self.assertEqual(drape["completed_poses"], 4)
            self.assertEqual(drape["total_poses"], 4)
            self.assertTrue(drape["sanity_check"]["passed"])
            self.assertIsNotNone(drape["contact_sheet_url"])
            self.assertEqual(len(drape["poses"]), 4)
            for p in drape["poses"]:
                self.assertEqual(p["status"], "complete")
                self.assertIsNotNone(p["glb_url"])
                self.assertTrue(p["sanity"]["passed"])

            self.assertEqual(len(client.gate_syncs), 1)
            self.assertEqual(client.gate_syncs[0]["gate"], "M2b")
            self.assertIn("drape", client.gate_syncs[0]["metrics"])


if __name__ == "__main__":
    unittest.main()

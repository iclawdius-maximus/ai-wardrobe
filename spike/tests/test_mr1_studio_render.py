"""Unit & integration tests for M-R1 Studio PBR Renderer & GLB PBR export."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

SPIKE_DIR = Path(__file__).resolve().parents[1]
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

import common  # noqa: E402
import m3_compose  # noqa: E402
import render_studio  # noqa: E402


class TestMR1StudioRenderer(unittest.TestCase):
    def test_aces_narkowicz_bounds_and_monotonic(self) -> None:
        xs = np.linspace(0.0, 10.0, 101, dtype=np.float32)
        ys = render_studio.aces_narkowicz(xs)
        self.assertGreaterEqual(float(ys.min()), 0.0)
        self.assertLessEqual(float(ys.max()), 1.0)
        self.assertTrue(np.all(np.diff(ys) >= -1e-7))
        self.assertAlmostEqual(float(render_studio.aces_narkowicz(np.array([0.0]))[0]), 0.0, places=5)

    def test_render_studio_pixel_determinism_light_and_dark(self) -> None:
        bv, bf = common.create_synthetic_body_mesh()
        panels = [
            {
                "title": "Front View",
                "meshes": [{"name": "anny_body", "vertices": bv, "faces": bf, "color": "#D6BFA9"}],
                "azim": 90.0,
                "elev": 8.0,
            },
            {
                "title": "3/4 View",
                "meshes": [{"name": "anny_body", "vertices": bv, "faces": bf, "color": "#D6BFA9"}],
                "azim": 55.0,
                "elev": 8.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for theme in ("light", "dark"):
                p1 = tmp_path / f"pass1_{theme}.png"
                p2 = tmp_path / f"pass2_{theme}.png"
                diff = tmp_path / f"diff_{theme}.png"
                render_studio.render_studio_panels(
                    panels, p1, suptitle=f"Det Test {theme}", backend="torch", ssaa=1, theme=theme, panel_size=(240, 300)
                )
                render_studio.render_studio_panels(
                    panels, p2, suptitle=f"Det Test {theme}", backend="torch", ssaa=1, theme=theme, panel_size=(240, 300)
                )
                det = m3_compose.verify_pixel_determinism(p1, p2, diff)
                self.assertTrue(det["pixel_hashes_identical"])
                self.assertTrue(det["file_hashes_identical"])
                self.assertEqual(det["max_pixel_diff"], 0)
                self.assertTrue(det["diff_frame_solid_black"])
                # Verify fixed PNG metadata marker
                with Image.open(p1) as img:
                    self.assertEqual(img.info.get("Software"), render_studio.STUDIO_PNG_SOFTWARE)

    def test_export_glb_backward_compat_and_pbr_dict(self) -> None:
        bv, bf = common.create_synthetic_body_mesh(n_rings=10, n_radial=12)
        uv = np.zeros((len(bv), 2), dtype=np.float32)
        albedo = Image.fromarray(np.full((8, 8, 3), [214, 191, 169], dtype=np.uint8), mode="RGB")
        normal = Image.fromarray(np.full((8, 8, 3), [128, 128, 255], dtype=np.uint8), mode="RGB")
        rough = Image.fromarray(np.full((8, 8), 220, dtype=np.uint8), mode="L")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Legacy 4-tuple
            p_legacy = tmp_path / "legacy.glb"
            common.export_glb([("anny_body", bv, bf, (206, 178, 156, 255))], p_legacy, auto_upright=False)
            self.assertEqual(p_legacy.read_bytes()[:4], b"glTF")

            # Upgraded 5-tuple with full PBR dict + textures
            p_pbr = tmp_path / "pbr.glb"
            common.export_glb(
                [
                    (
                        "layer_2_tee",
                        bv,
                        bf,
                        (59, 130, 246, 255),
                        {
                            "roughness": 0.88,
                            "metallic": 0.0,
                            "double_sided": True,
                            "uv": uv,
                            "albedo_image": albedo,
                            "normal_image": normal,
                            "roughness_image": rough,
                        },
                    )
                ],
                p_pbr,
                auto_upright=False,
            )
            sc = trimesh.load(str(p_pbr))
            geom = sc.geometry["layer_2_tee"]
            self.assertAlmostEqual(float(geom.visual.material.roughnessFactor), 0.88, places=2)
            self.assertTrue(bool(geom.visual.material.doubleSided))
            self.assertIsNotNone(geom.visual.material.baseColorTexture)
            self.assertIsNotNone(geom.visual.material.normalTexture)
            self.assertIsNotNone(geom.visual.material.metallicRoughnessTexture)

    def test_render_mesh_panels_routes_studio_and_keeps_rings_matplotlib(self) -> None:
        bv, bf = common.create_synthetic_body_mesh(n_rings=12, n_radial=12)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # No rings -> studio renderer
            p_studio = tmp_path / "studio.png"
            common.render_mesh_panels(
                [{"title": "Body", "meshes": [{"name": "anny_body", "vertices": bv, "faces": bf, "color": "#D6BFA9"}]}],
                p_studio,
                suptitle="Studio Route",
                ssaa=1,
            )
            with Image.open(p_studio) as img:
                self.assertEqual(img.info.get("Software"), render_studio.STUDIO_PNG_SOFTWARE)

            # With rings -> matplotlib overlay renderer preserved (M0c)
            p_rings = tmp_path / "rings.png"
            ring_pts = bv[:12]
            common.render_mesh_panels(
                [
                    {
                        "title": "M0c Rings",
                        "meshes": [{"vertices": bv, "faces": bf, "color": "#D6BFA9"}],
                        "rings": [{"points": ring_pts, "color": "#22D3EE", "label": "chest"}],
                    }
                ],
                p_rings,
                suptitle="Rings Route",
            )
            with Image.open(p_rings) as img:
                self.assertEqual(img.info.get("Software"), "ai-wardrobe-spike-deterministic")


if __name__ == "__main__":
    unittest.main()

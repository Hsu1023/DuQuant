import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from duquant_video.h3 import Geometry
from duquant_video.linear import Config, DTYPE, Int4Linear, pack
from duquant_video.shards import ShardedInt4Linear, fit_shards


class H3ShardTests(unittest.TestCase):
    def test_h3_shapes_and_head_order(self):
        geo = Geometry(**json.loads(Path("examples/h3/dit.json").read_text())["geometry"])
        self.assertEqual(geo.shapes(), {
            "attn.qkv_proj": (21504, 5376, "qkv"), "attn.out_proj": (5376, 7168, "row"),
            "mlp.fc1": (28672, 5376, "gate_up"), "mlp.fc2": (5376, 14336, "row"),
        })
        tiny = Geometry(384, 8, 64, 512)
        w = torch.arange(24).repeat_interleave(64)[:, None].expand(-1, 384)
        parts, reference = tiny.split("attn.qkv_proj", w)
        self.assertEqual(reference[::64, 0].tolist(), [3*h+g for g in range(3) for h in range(8)])
        self.assertEqual(parts[1][::64, 0].tolist(), [6, 9, 7, 10, 8, 11])
        with self.assertRaises(ValueError):
            Geometry(384, 4, 128, 512, ranks=2)
        with self.assertRaises(ValueError):
            tiny.split("attn.out_proj", w)

    def test_group_major_gather(self):
        states = {}
        for rank in range(4):
            codes = torch.zeros(24, 128, dtype=torch.int8)
            codes[:, 0] = torch.arange(24) // 8 + rank
            states[rank] = dict(
                packed=pack(codes), weight_scale=torch.ones(24, 1),
                smoothing=torch.ones(128, dtype=DTYPE),
                rotations=torch.eye(128, dtype=DTYPE).repeat(2, 1, 1),
                permutation=torch.arange(128), weight_clip=torch.tensor(1.0),
                activation_clip=torch.tensor(1.0),
            )
        for name, groups in (("qkv", 3), ("gate_up", 2)):
            y = ShardedInt4Linear(name, states)(torch.ones(2, 3, 128, dtype=DTYPE))
            expected = [r + j // 8 for g in range(groups) for r in range(4)
                        for j in range(g * 24 // groups, (g + 1) * 24 // groups)]
            self.assertTrue(torch.equal(y, torch.tensor(expected, dtype=DTYPE).expand_as(y)))

    def test_cli_both_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model in ("h3", "wan22"):
                output = Path(tmp) / model
                result = json.loads(subprocess.check_output([
                    sys.executable, "-m", "duquant_video", "smoke", "--device", "cpu",
                    "--config", f"examples/{model}/smoke.json", "--output", str(output),
                ]))
                if model == "h3":
                    self.assertEqual(result, json.loads((output / "report.json").read_text()))
                    self.assertEqual(len(result["projections"]), 4)
                    for p in result["projections"].values():
                        self.assertEqual(len(p["shard_errors"]), 4)
                        self.assertTrue(p["exact_reload"])
                        self.assertLess(p["relative_l2"], 0.4)
                else:
                    self.assertEqual([result[side]["projections"] for side in ("high", "low")], [10, 10])

    def test_short_rows_and_chunk_tail(self):
        # A single nonzero channel with identity rotations has an exact BF16 result.
        cases = [("cpu", False)]
        if os.getenv("TRITON_INTERPRET") == "1":
            cases.append(("cpu", True))
        if torch.cuda.is_available():
            cases.extend([("cuda", False), ("cuda", True)])
        for device, use_triton in cases:
            codes = torch.zeros(24, 128, dtype=torch.int8)
            codes[:, 0] = 1
            layer = Int4Linear(dict(
                packed=pack(codes), weight_scale=torch.ones(24, 1),
                smoothing=torch.ones(128, dtype=DTYPE),
                rotations=torch.eye(128, dtype=DTYPE).repeat(2, 1, 1),
                permutation=torch.arange(128), weight_clip=torch.tensor(1.0),
                activation_clip=torch.tensor(1.0),
            )).to(device)
            layer.use_triton = use_triton
            for m in (1, 8, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64,
                      2048, 2049, 2064, 2072, 2081, 2095):
                with self.subTest(device=device, triton=use_triton, rows=m):
                    x = torch.zeros(m, 128, dtype=DTYPE, device=device)
                    x[:, 0] = torch.arange(m, device=device) % 7 + 1
                    torch.testing.assert_close(layer(x), x[:, :1].expand(m, 24), atol=0, rtol=0)

    def test_calibrate_reconstruct_and_reload(self):
        torch.manual_seed(9)
        for layout in ("qkv", "gate_up", "row", "column"):
            weights = [torch.randn(24, 128, dtype=DTYPE) for _ in range(4)]
            width = 512 if layout == "row" else 128
            rows = torch.randn(12, width, dtype=DTYPE)
            proj, errors = fit_shards(weights, rows, layout, Config(rotation_steps=2))
            self.assertTrue(all(r["after_mse"] <= r["before_mse"] for r in errors))
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "projection.safetensors"
                proj.save(path)
                restored = ShardedInt4Linear.load(path)
                x = torch.randn(2, 17, width, dtype=DTYPE)
                torch.testing.assert_close(restored(x), proj(x), atol=0, rtol=0)


@unittest.skipUnless(torch.cuda.is_available() or os.getenv("TRITON_INTERPRET") == "1",
                     "Requires CUDA or the Triton interpreter")
class PackedTests(unittest.TestCase):
    def test_signed_products(self):
        from duquant_video.packed_mm import packed_mm

        torch.manual_seed(42)
        device = "cpu" if os.getenv("TRITON_INTERPRET") == "1" else "cuda"
        for m, n, k in ((1, 8, 128), (17, 24, 128), (35, 48, 256)):
            a = torch.randint(-8, 8, (m, k), device=device, dtype=torch.int8)
            w = torch.randint(-8, 8, (n, k), device=device, dtype=torch.int8)
            actual = packed_mm(a, pack(w))
            expected = a.cpu().int() @ w.cpu().int().T
            self.assertTrue(torch.equal(actual.cpu(), expected))

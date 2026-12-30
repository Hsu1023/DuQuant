"""Offline regression checks. No Wan installation, checkpoint or network required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from duquant_video import Config, Int4Linear, install_expert
from duquant_video.experts import collect, projections, save
from duquant_video.linear import DTYPE, calibrate, pack, reconstruct, unpack
from duquant_video.rotation import calibrate_rotation, transform
from duquant_video.smoke import TinyExpert, run
from duquant_video.wan import attention, evaluate


def setUpModule():
    torch.set_num_threads(1)


class VideoTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_signed_nibble_order(self):
        codes = torch.arange(-8, 8, dtype=torch.int8)
        encoded = pack(codes)
        self.assertEqual(encoded.tolist(), [0x98, 0xBA, 0xDC, 0xFE, 0x10, 0x32, 0x54, 0x76])
        self.assertTrue(torch.equal(unpack(encoded), codes))

    def test_rotation_peak_is_channel_not_token(self):
        x = torch.zeros(4, 256)
        x[2, 57] = 100
        r, p = calibrate_rotation(x, 1, torch.Generator().manual_seed(2))
        r2, p2 = calibrate_rotation(x.flip(0), 1, torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(r, r2) and torch.equal(p, p2))
        self.assertTrue(torch.equal(p.sort().values, torch.arange(256)))
        torch.testing.assert_close(r @ r.mT, torch.eye(128).expand_as(r), atol=1e-5, rtol=1e-5)
        self.assertLess(transform(x, r, p).abs().max().item(), 40)

    def test_rotation_preserves_projection(self):
        x, w = torch.randn(12, 384), torch.randn(32, 384)
        r, p = calibrate_rotation(x, 8, torch.Generator().manual_seed(2))
        a, b = transform(x, r, p), transform(w, r, p)
        torch.testing.assert_close(a @ b.T, x @ w.T, atol=1e-4, rtol=1e-4)

    def test_signed_dot_against_independent_fp32_reference(self):
        for bias in (False, True):
            layer = nn.Linear(256, 128, bias=bias, dtype=DTYPE)
            rows = torch.randn(32, 256, dtype=DTYPE)
            q = calibrate(layer, rows, rows.abs().amax(0), Config(rotation_steps=3), torch.Generator())
            # A non-contiguous input crossing a chunk boundary and a partial 32-row tile.
            x = torch.randn(1, 2051, 512, dtype=DTYPE)[..., ::2]
            x[:, 0] = 0
            value = transform(x / q.smoothing, q.rotations, q.permutation).float()
            scale = (value.abs().amax(-1, keepdim=True) * q.activation_clip / 7).clamp_min(1e-6)
            qa = (value / scale).round().clamp(-8, 7)
            w = transform(layer.weight * q.smoothing, q.rotations, q.permutation).float()
            qw = (w / q.weight_scale).round().clamp(-8, 7)
            ref = ((qa @ qw.T) * scale * q.weight_scale.T).to(DTYPE)
            if bias:
                ref = ref + layer.bias
            self.assertTrue(torch.equal(q(x), ref))
            self.assertEqual(q(x[:, :0]).shape, (1, 0, 128))

    def test_short_cuda_products_and_chunk_tails(self):
        layer = nn.Linear(128, 128, dtype=DTYPE)
        rows = torch.randn(32, 128, dtype=DTYPE)
        q = calibrate(layer, rows, rows.abs().amax(0), Config(rotation_steps=2), torch.Generator())
        x = torch.randn(2064, 128, dtype=DTYPE)
        reference = q(x)
        int_mm = torch._int_mm

        def cuda_guard(a, b):
            self.assertGreater(len(a), 16)
            self.assertEqual(len(a) % 8, 0)
            self.assertEqual(len(a) % 32, 0)
            return int_mm(a, b)

        with patch.object(torch, "_int_mm", cuda_guard):
            for n in (1, 15, 16, 17, 32, 2048, 2049, 2064):
                with self.subTest(rows=n):
                    self.assertTrue(torch.equal(q(x[:n]), reference[:n]))

    def test_clip_search_keeps_fixed_transform_and_biasless_reload(self):
        layer = nn.Linear(128, 128, bias=False, dtype=DTYPE)
        x = torch.randn(32, 128, dtype=DTYPE)
        cfg = Config(activation_clip=0.45, rotation_steps=3)
        q = calibrate(layer, x, x.abs().amax(0), cfg, torch.Generator())
        z, stats = reconstruct(layer, x, q)
        self.assertLess(stats["after_mse"], stats["before_mse"])
        self.assertTrue(torch.equal(q.rotations, z.rotations))
        self.assertTrue(torch.equal(z(x), Int4Linear(z.state_dict())(x)))
        self.assertFalse(torch.equal(z(x), Int4Linear(dict(
            z.state_dict(), activation_clip=q.activation_clip
        ))(x)))
        for field in ("permutation", "weight_scale", "activation_clip"):
            state = z.state_dict()
            state[field] = torch.zeros_like(state[field])
            with self.assertRaises(ValueError):
                Int4Linear(state)

    def test_failed_capture_removes_hooks(self):
        m = TinyExpert().bfloat16()
        x = torch.randn(1, 7, 128, dtype=DTYPE)
        with self.assertRaisesRegex(ValueError, "pair"):
            with collect(m, self.root / "invalid.safetensors", 4):
                m(x, x)
        self.assertFalse(m._forward_pre_hooks)
        self.assertFalse(any(layer._forward_pre_hooks for _, layer in projections(m)))

    def test_two_expert_smoke_and_corrupt_checkpoint(self):
        output = self.root / "fixture"
        cfg = Config(**json.loads(Path("examples/wan22/smoke.json").read_text()))
        result = run(output, "cpu", cfg)
        for side in ("high", "low"):
            self.assertEqual(result[side]["projections"], 10)
            self.assertLess(result[side]["relative_l2"], 0.25)
        expert = TinyExpert().bfloat16()
        folder = output / "reconstructed/high"
        with self.assertRaisesRegex(ValueError, "expert"):
            install_expert(expert, folder, "low")
        (folder / "blocks.0.ffn.2.safetensors").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            install_expert(expert, folder, "high")
        self.assertTrue(all(isinstance(m, nn.Linear) for _, m in projections(expert)))

    def test_attention_mask_and_errors(self):
        q, k, v = torch.randn(3, 1, 17, 2, 64, dtype=DTYPE)
        a, b, c = [x.float().transpose(1, 2) for x in (q, k, v)]
        ref = ((a @ b[:, :, :11].mT / 8).softmax(-1) @ c[:, :, :11]).transpose(1, 2)
        torch.testing.assert_close(attention(q, k, v, [11]).float(), ref, atol=0.01, rtol=0.01)
        with self.assertRaises(ValueError):
            attention(q, k, v, [0])
        with self.assertRaises(ValueError):
            attention(q, k, v, window_size=(8, 8))

    def test_evaluation_requires_matched_latents(self):
        x = torch.zeros(3, 4, 8, 8)
        a, b = self.root / "ref.safetensors", self.root / "test.safetensors"
        meta = dict(prompt_sha256="prompt", settings="settings", latent_sha256="latent")
        save(a, {"video": x}, dict(meta, arm="bf16"))
        save(b, {"video": x + 0.25}, dict(meta, arm="w4a4"))
        self.assertEqual(evaluate(a, b), dict(frames=4, rmse=0.25, max_abs=0.25))
        save(b, {"video": x}, dict(meta, arm="w4a4", latent_sha256="different"))
        with self.assertRaisesRegex(ValueError, "latent_sha256"):
            evaluate(a, b)

    def test_invalid_config_and_width(self):
        for field in ("rotation_steps", "rows_per_call", "weight_clip", "activation_clip"):
            with self.assertRaises(ValueError):
                Config(**{field: 0})
        with self.assertRaisesRegex(ValueError, "128"):
            calibrate_rotation(torch.ones(8, 127), 2, torch.Generator())


if __name__ == "__main__":
    unittest.main()

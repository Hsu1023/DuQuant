import unittest

import torch
from torch import nn

from duquant_video import Config, ShardedInt4Linear, convert_shards
from duquant_video.linear import DTYPE


class ShardTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.layer = nn.Linear(256, 128, dtype=DTYPE)
        self.rows = torch.randn(16, 256, dtype=DTYPE)
        self.x = torch.randn(1, 17, 256, dtype=DTYPE)

    def convert(self, parallel):
        return convert_shards(self.layer, self.rows, self.rows.abs().amax(0),
                              Config(rotation_steps=2), parallel, 2)

    def test_column_gather_in_rank_order(self):
        q = self.convert('column')
        expected = torch.cat([rank(self.x) for rank in q.shards], dim=-1)
        states = {i: q.shards[i].state_dict() for i in (1, 0)}
        loaded = ShardedInt4Linear('column', states)
        self.assertTrue(torch.equal(loaded(self.x), expected))
        self.assertEqual(expected.shape, (1, 17, 128))
        self.assertLess((expected - self.layer(self.x)).float().square().mean(), 0.1)

    def test_row_reduce_and_add_bias_once(self):
        q = self.convert('row')
        left, right = self.x.chunk(2, dim=-1)
        expected = (q.shards[0](left).float() + q.shards[1](right).float()).to(DTYPE) + self.layer.bias
        self.assertTrue(torch.equal(q(self.x), expected))
        self.assertLess((expected - self.layer(self.x)).float().square().mean(), 0.1)
        self.assertTrue(all(rank.bias is None for rank in q.shards))

    def test_incomplete_ranks_and_incompatible_width(self):
        with self.assertRaises(ValueError):
            ShardedInt4Linear('column', {1: {}})
        with self.assertRaises(ValueError):
            convert_shards(self.layer, self.rows, self.rows.abs().amax(0), Config(), 'row', 4)
        with self.assertRaises(ValueError):
            self.convert('unknown')

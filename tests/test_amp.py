"""Offline AMP regression checks. No simulator, rollout or optimizer steps."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from amp import AmpReward, AmpTrainer, frozen_pairs, mirror_features
from config.tasks.velocity.mdp import amp_gate, amp_targets
from config.tasks.velocity.ppo_cfg import AmpCfg


class AmpTests(unittest.TestCase):
    def test_command_snapshot_and_terrain(self):
        # A well-tracked turn has almost no heading error. Pure lateral must not
        # receive credit from a simultaneous heading correction.
        command = torch.tensor([
            [0., .4, -.3], [0., 0., .01], [0., 0., -.2],
            [1., 0., .2], [0., .4, 0.], [0., 0., 0.],
        ])
        term = SimpleNamespace(
            filtered_yaw_rate=torch.tensor([0., .8, .4, 0., 0., 0.]),
            yaw_rate_timer=torch.tensor([0., 1., 0., 0., 0., 0.]),
        )
        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda _: term, get_command=lambda _: command),
            reddog_terrain_category=torch.tensor([0, 0, 0, 0, 1, 0]),
        )
        targets = amp_targets(env)
        gate = amp_gate(env)
        command.zero_()
        term.filtered_yaw_rate.zero_()
        expected = torch.tensor([[.4, 0.], [0., .8], [0., -.2], [0., 0.], [0., 0.], [0., 0.]])
        torch.testing.assert_close(targets, expected)
        torch.testing.assert_close(gate, expected.ne(0).any(1))

    def test_stationary_wrong_way_and_heading_correction(self):
        reward = AmpReward(AmpCfg(), 5, .02, "cpu")
        targets = torch.tensor([[.4, 0.], [-.4, 0.], [.4, 0.], [0., -.8], [0., 0.]])
        frame = torch.zeros(5, 57)
        frame[:, 25] = torch.tensor([0., .4, .01, 0., .4])
        frame[:, 29] = torch.tensor([.8, 0., 0., .8, .8])
        for _ in range(50):
            bonus = reward.compute(targets, frame, torch.ones(5), 2.)
            torch.testing.assert_close(bonus, torch.zeros(5))
        stats = reward.flush_stats(250)
        self.assertEqual(stats["left/style"], 1.)
        self.assertEqual(stats["left/bonus"], 0.)
        self.assertAlmostEqual(stats["gated_fraction"], .8)
        self.assertEqual(reward.flush_stats(250)["left/samples"], 0.)

    def test_progress_dt_symmetry_and_reset(self):
        cfg = AmpCfg()
        targets = torch.tensor([[.4, 0.], [-.4, 0.], [0., .8], [0., -.8]])
        frame = torch.zeros(4, 57)
        frame[:, [25, 29]] = targets
        for dt in (.02, .01):
            reward = AmpReward(cfg, 4, dt, "cpu")
            def score(t):
                return reward.compute(t, frame, torch.ones(4), cfg.reward_weight)

            first = score(targets)
            for _ in range(200):
                bonus = score(targets)
            torch.testing.assert_close(bonus, torch.full((4,), 2 * dt))
            self.assertTrue((first < bonus).all())
            torch.testing.assert_close(score(torch.zeros_like(targets)), torch.zeros(4))
            torch.testing.assert_close(score(targets), first)
            frame.neg_()
            torch.testing.assert_close(score(-targets), first)
            frame.neg_()

    def test_negative_sampling_preserves_real_frames(self):
        cfg = AmpCfg()
        cfg.batch_size, cfg.buffer_size, cfg.hidden_dims = 8, 16, (8,)
        trainer = AmpTrainer(cfg, str(Path(__file__).resolve().parents[1] / cfg.dataset_dir), "cpu")
        pair = trainer.expert[:1].clone()
        trainer.collect(pair[:, :57], pair[:, 57:], torch.tensor([True]))
        trainer._flush_pending()
        negative = trainer._sample_negatives()
        self.assertEqual(negative.shape, (8, 114))
        torch.testing.assert_close(negative[:3], mirror_features(pair.view(1, 2, 57)).reshape(1, 114).expand(3, -1))
        torch.testing.assert_close(negative[3:6], pair.expand(3, -1))
        torch.testing.assert_close(negative[6:], frozen_pairs(negative[6:]))
        torch.testing.assert_close(trainer.buffer[:1], pair)
        torch.testing.assert_close(trainer.expert[:1], pair)
        held = frozen_pairs(pair)
        torch.testing.assert_close(held[:, :57], held[:, 57:])
        torch.testing.assert_close(held[:, :12], pair[:, :12])
        torch.testing.assert_close(held[:, 30:45], pair[:, 30:45])
        self.assertEqual(held[:, 12:30].count_nonzero(), 0)
        self.assertEqual(held[:, 45:57].count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()

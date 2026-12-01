"""Meaningful CPU checks for paired sampling, gradient accumulation and resume."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_sai_x3d_adaptation_pilot as e


class Guard:
    def check(self, boundary=False): pass
    def cache_write(self, path, value): e.runner.atomic_bytes(path, e.runner.tensor_bytes(value))


class Tiny(nn.Module):
    def __init__(self, adapt):
        super().__init__()
        self.suffix = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
        self.head = nn.Linear(4, 4)
        self.suffix.requires_grad_(False); self.suffix[0].requires_grad_(adapt)
        self.train()
    def train(self, mode=True):
        super().train(mode); self.suffix.eval(); return self
    def forward(self, x, mask): return self.head(self.suffix(x))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1); e.runner.torch = torch
        cls.temporary_root = ROOT/'.artifacts/test-x3d-adaptation-pilot'
        cls.temporary_root.mkdir(parents=True, exist_ok=True)

    def test_accumulation_matches_whole_batch_with_unequal_context_weights(self):
        torch.manual_seed(3)
        model = Tiny(True); paired = copy.deepcopy(model)
        x = torch.randn(5, 3); y = torch.randint(0, 2, (5, 4)).float()
        w = torch.rand(5, 4); w[0] = .01; w[1, :2] = 0
        mask = torch.zeros(5, 6, dtype=torch.bool)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        other = torch.optim.SGD(paired.parameters(), lr=.1)
        e.accumulated_step(model, optimizer, list(range(5)), lambda i: (x[i:i+1], mask[i:i+1]), y, w, True, lambda: None)
        loss = (nn.functional.binary_cross_entropy_with_logits(paired(x, mask), y, reduction='none')*w).sum()/w.sum()
        loss.backward(); other.step()
        for a, b in zip(model.parameters(), paired.parameters()): torch.testing.assert_close(a, b, atol=2e-8, rtol=1e-6)
        for a, b in zip(model.suffix.buffers(), paired.suffix.buffers()): self.assertTrue(torch.equal(a, b))

    def test_sampling_is_deterministic_train_only_and_event_spread(self):
        rows, events, labels = [], {}, []
        for i in range(24):
            label = i % 4; video = f'match{i}/half'
            rows.append({'video_path': video, 'match_id': f'match{i}', 'split': 'train', 'start_ms': 0, 'end_ms': 8000})
            events[video] = [{'label': e.parent.CLASSES[label], 'position_ms': 4000}]
            labels.append([float(j == label) if i < 16 else 0. for j in range(4)])
        labels = torch.tensor(labels); weights = torch.ones_like(labels)
        budget = {'seed':42, 'positive_quotas':[2]*4, 'max_train_windows_per_match':1, 'train_windows':12}
        result = e.select_train(rows, labels, weights, events, budget)
        self.assertEqual(result, e.select_train(rows, labels, weights, events, budget))
        self.assertEqual(len(result), 12); self.assertTrue(bool((labels[result].sum(0) >= 2).all()))
        self.assertEqual(len({rows[i]['match_id'] for i in result}), 12)

    def test_calibration_selection_covers_all_reference_events(self):
        rows = [{'video_path':'v', 'start_ms':i*1000, 'end_ms':i*1000+8000} for i in range(30)]
        events = {'v':[{'head':'action', 'label':label, 'position_ms':(i+4)*1000} for i, label in enumerate(e.parent.CLASSES)]}
        labels, _ = e.parent.previous.targets(rows, events)
        selected = e.select_calibration(rows, labels, events, {'seed':42, 'calibration_windows':10})
        self.assertTrue({0, 1, 2, 3}.issubset(selected))
        self.assertEqual(len(selected), 10)

    def test_resume_repeats_interrupted_epoch_and_keeps_optimizer_state(self):
        torch.manual_seed(7); template = Tiny(True)
        x = torch.randn(8, 3); labels = torch.tensor([[float((i+j)%2) for j in range(4)] for i in range(8)])
        items = [{'labels':v.tolist(), 'weights':[1., .5, 1., .25], 'mask':[False]*6} for v in labels]
        budget = {'seed':42, 'head_lr':.01, 'suffix_lr':.003, 'effective_batch_size':4, 'max_epochs':3, 'patience':5}
        plan = {'budget':budget, 'panels':{'train':items, 'calibration':items}, 'initial_model_sha256':e.parent.base.state_digest(template)}
        def factory(plan, adapt):
            model = copy.deepcopy(template); model.suffix[0].requires_grad_(adapt); return model
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root = Path(tmp).resolve(); assert root.is_relative_to(self.temporary_root.resolve())
            complete, resumed = root/'complete', root/'resumed'; complete.mkdir(); resumed.mkdir()
            with patch.object(e, 'make_model', side_effect=factory), patch.object(e, 'load_prefix', side_effect=lambda p,s,i,r: x[i:i+1]):
                with patch.object(e, 'WORK', complete): e.fit_arm(plan, True, 'run', 'cache', Guard(), device='cpu')
                class Interrupted(Guard):
                    calls = 0
                    def check(self, boundary=False):
                        if boundary:
                            self.calls += 1
                            if self.calls == 2: raise e.runner.StopRun('interrupted epoch')
                with patch.object(e, 'WORK', resumed):
                    with self.assertRaises(e.runner.StopRun): e.fit_arm(plan, True, 'run', 'cache', Interrupted(), device='cpu')
                    self.assertEqual(e.runner.load_tensor(resumed/'adapt_suffix/checkpoint.pt')['epoch'], 0)
                    e.fit_arm(plan, True, 'run', 'cache', Guard(), device='cpu')
                a = e.runner.load_tensor(complete/'adapt_suffix/checkpoint.pt')
                b = e.runner.load_tensor(resumed/'adapt_suffix/checkpoint.pt')
                self.assertEqual(a['history'], b['history'])
                for name in a['model']: self.assertTrue(torch.equal(a['model'][name], b['model'][name]))
                for i in a['optimizer']['state']:
                    for k in a['optimizer']['state'][i]:
                        torch.testing.assert_close(a['optimizer']['state'][i][k], b['optimizer']['state'][i][k], atol=0, rtol=0)
                with patch.object(e, 'WORK', resumed), patch.object(e, 'make_model', side_effect=AssertionError('Completed arm must not train')):
                    e.fit_arm(plan, True, 'run', 'cache', Guard(), device='cpu')
        self.assertFalse(torch.cuda.is_initialized())

    def test_pilot_gate_requires_both_gain_and_goal_preservation(self):
        def reports(a): return {'adapt_suffix':{'selected_calibration':{'window_AP':a}}, 'frozen':{'selected_calibration':{'window_AP':[.5]*4}}}
        budget = {'minimum_mean_sub_corner_AP_gain':.05, 'maximum_goal_AP_drop':.03}
        self.assertTrue(e.screen(reports([.5,.6,.6,.5]), budget)['passed'])
        self.assertFalse(e.screen(reports([.4,.6,.6,.5]), budget)['passed'])
        self.assertFalse(e.screen(reports([.5,.5,.5,.9]), budget)['passed'])

    def test_masked_prefix_slots_are_ignored_and_frozen_post_pool_transmits_gradient(self):
        class Head(nn.Module):
            def __init__(self):
                super().__init__(); self.linear = nn.Linear(2048, 4)
            def forward(self, x, mask):
                return self.linear(x.masked_fill(mask.unsqueeze(-1), 0).sum(1)/(~mask).sum(1, keepdim=True))
        model = e.PilotModel(nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 2048)), Head(), True)
        model.train()
        x = torch.randn(6, 3); mask = torch.tensor([[False, False, False, True, False, True]])
        changed = x.clone(); changed[mask[0]] += 10000
        torch.testing.assert_close(model(x, mask), model(changed, mask), atol=0, rtol=0)
        model(x, mask).sum().backward()
        self.assertTrue(all(p.grad is not None for p in model.suffix[0].parameters()))
        self.assertTrue(all(p.grad is None for p in model.suffix[1].parameters()))
        self.assertFalse(model.suffix.training)

    def test_artifact_budget_counts_overwritten_checkpoint_once(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root = Path(tmp).resolve(); assert root.is_relative_to(self.temporary_root.resolve())
            config = {'runtime_cap_seconds':60,'cache_cap_bytes':2**20}; budget = root/'budget.json'
            e.runner.atomic_json(budget, config)
            guard = e.ArtifactBudget(config, 1, work=root, budget_file=budget)
            try:
                path = root/'cache/sample.pt'
                for _ in range(3): guard.cache_write(path, {'x':torch.zeros(100)})
                self.assertEqual(guard.cache_used, path.stat().st_size)
                with self.assertRaises(e.runner.StopRun): guard.cache_write(root/'huge.pt', {'x':torch.zeros(2**20)})
            finally: guard.close()

    def test_legacy_vector_cache_cannot_be_used_as_prefix(self):
        with tempfile.TemporaryDirectory(dir=self.temporary_root) as tmp:
            root = Path(tmp).resolve(); assert root.is_relative_to(self.temporary_root.resolve())
            item = {'row':{'video_path':'v','start_ms':0,'end_ms':8000}, 'mask':[False]*6}
            with patch.object(e, 'WORK', root):
                e.runner.atomic_bytes(e.cache_path('train',0), e.runner.tensor_bytes({'identity':e.identity(['r','train',0]), 'window_key':['v',0,8000], 'mask':[False]*6,'prefix':torch.zeros(6,2048)}))
                with self.assertRaises(ValueError): e.load_prefix({'panels':{'train':[item]},'prefix_shape':[6,96,13,12,12]}, 'train',0,'r')


if __name__ == '__main__': unittest.main()

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch

from fedlearn.algorithm.FedFairPost import Server
from fedlearn.utils.data_utils import Fair_Dataset, get_data_info
from fedlearn.utils.fairness import binary_fairness, finite_max, finite_mean, pool_fairness
from options import arg_parser


def info(groups):
    """Map (A,Y) to (positive count, total count), with DP marginals."""
    support = {}
    positive = {}
    for a in (0, 1):
        for y in (0, 1):
            positive[a, y], support[a, y] = groups.get((a, y), (0, 0))
        positive[a,] = sum(positive[a, y] for y in (0, 1))
        support[a,] = sum(support[a, y] for y in (0, 1))
    return {'positive': positive, 'support': support}


def split(rows):
    datasets = {}
    for name, pairs in rows.items():
        x = np.linspace(-1, 1, len(pairs), dtype=np.float32).reshape(-1, 1)
        a, y = np.asarray(pairs, dtype=np.float32).reshape(-1, 2).T
        datasets[name] = Fair_Dataset(x, y.reshape(-1, 1), a.reshape(-1, 1))
    return {'users': list(datasets), 'user_data': datasets,
            'num_samples': {name: len(dataset) for name, dataset in datasets.items()}}


class SparseCalibration:
    """Fail if the caller attempts to fit or transform an unsupported group."""

    def fit(self, scores, labels):
        assert set(labels) == {0, 1}
        assert len(scores) == len(labels)

    def transform(self, scores):
        assert len(scores) > 0
        return scores


class MissingGroupTests(unittest.TestCase):
    def test_entirely_missing_groups_are_undefined_and_pooled(self):
        left = info({(0, 1): (2, 4)})
        right = info({(1, 1): (3, 4)})
        self.assertTrue(math.isnan(binary_fairness(**left)['DP']))
        self.assertTrue(math.isnan(binary_fairness(**right)['EO']))
        self.assertEqual(pool_fairness([left, right]), {'DP': 0.25, 'EO': 0.25})

    def test_undefined_label_is_omitted_but_zero_rate_is_valid(self):
        partial = info({(0, 0): (0, 3), (1, 0): (2, 4), (0, 1): (4, 4)})
        metrics = binary_fairness(**partial)
        self.assertAlmostEqual(metrics['DP'], abs(4/7 - 2/4))
        self.assertEqual(metrics['EO'], 0.5)
        self.assertEqual(finite_mean([math.nan, 0.0, metrics['EO']]), 0.25)
        self.assertEqual(finite_max([math.nan, 0.0, metrics['EO']]), 0.5)
        self.assertTrue(math.isnan(finite_mean([math.nan])))
        self.assertTrue(math.isnan(finite_max([math.nan])))

    def test_round_with_sparse_validation_groups(self):
        rows = {
            'a_only': [(0, 0), (0, 1), (0, 0), (0, 1)],
            'no_a1_y1': [(0, 0), (0, 1), (1, 0), (1, 0)],
            'observes_a1_y1': [(1, 1), (1, 0), (1, 0), (1, 1)],
        }
        data = tuple(split(rows) for _ in range(3))
        data_info = get_data_info(*data)
        self.assertEqual(data_info['val_Y1_A_info'], {0: 3, 1: 2})
        calibration_module = ModuleType('netcal.scaling')
        calibration_module.BetaCalibration = SparseCalibration
        with patch.dict(sys.modules, {'netcal.scaling': calibration_module}), tempfile.TemporaryDirectory() as target:
            for metric in ('DP', 'EO'):
                with self.subTest(metric=metric):
                    with patch.object(sys, 'argv', ['main.py', '--fairness_metric', metric, '--num_users', '3']):
                        options = vars(arg_parser())
                    options.update(data_info=data_info, device=torch.device('cpu'), data='adult',
                                   gpu=False, num_shape=(1,), sensitive_attr='sex', batch_size=2,
                                   num_round=1, num_local_round=1, post_round=1,
                                   post_local_round_lamb=1, post_local_round_mu=1, fair_save=False,
                                   data_save_path=str(Path(target)) + '/')
                    with patch('fedlearn.algorithm.FedFairPost.Metrics'), patch('fedlearn.algorithm.FedFairPost.tqdm.write'):
                        torch.manual_seed(1)
                        server = Server(data, options)
                        server.train()
                        stats = server.post_test(server.clients, 0)
                    self.assertTrue(math.isfinite(stats['test_fairness'][metric]))
                    self.assertTrue(math.isfinite(stats['test_avg_local_fair']))
                    self.assertEqual(set(server.clients[1].calibrators), {0})
                    self.assertEqual(set(server.clients[0].calibrators), {0})
                    self.assertEqual(set(server.clients[2].calibrators), {1})
                    self.assertTrue(math.isnan(server.clients[0].local_post_eval()['val']['local_fair_measure']))
                    self.assertTrue(math.isfinite(server.clients[1].local_post_eval()['val']['local_fair_measure']))
                    for client in server.clients:
                        local_duals, global_duals = client._post_parameters()
                        self.assertTrue(all(torch.isfinite(dual).all() for dual in (*local_duals, *global_duals)))
                        if client.cid == 'a_only':
                            values = [dual.clone().requires_grad_() for dual in global_duals]
                            loss = client._objective(local_duals, values, smooth=True)
                            gradients = torch.autograd.grad(loss, values)
                            self.assertTrue(any(torch.count_nonzero(g) for g in gradients))


if __name__ == '__main__':
    unittest.main()

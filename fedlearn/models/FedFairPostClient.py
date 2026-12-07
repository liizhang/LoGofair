import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from fedlearn.utils.fairness import COUNT_KEYS, GROUPS, binary_fairness

class FFPClient(object):

    def __init__(self, cid, train_data, val_data, test_data, options={}, model=None):

        # load params
        self.cid = cid
        self.options = options
        self.local_lr = options['local_lr']
        self.wd = options['wd']
        self.sensitive_attr = options['sensitive_attr']
        self.batch_size = options['batch_size']
        self.data_info = options['data_info']
        self.client_num = options['num_users']

        # load data
        self.train_data, self.val_data ,self.test_data = train_data,val_data, test_data
        self.A = self.train_data.A
        self.batch_size = options['batch_size']
        self.fairness_constraints = options['fairness_constraints']
        self.fair_metric = self.fairness_constraints['fairness_measure']
        self.FFP_beta = options['FFP_beta']
        if self.fair_metric == 'DP':
            self.global_lamb = torch.tensor([0.1], requires_grad=False)
            self.local_mu = torch.tensor([0.5, 0.5], requires_grad=False)
        elif self.fair_metric == 'EO':
            self.global_lamb_1 = torch.tensor([0.1], requires_grad=False)
            self.global_lamb_2 = torch.tensor([0.1], requires_grad=False)
            self.local_mu_1 = torch.tensor([0.1, 0.1], requires_grad=False)
            self.local_mu_2 = torch.tensor([0.1, 0.1], requires_grad=False)
        self.post_local_round_mu = options['post_local_round_mu']
        self.post_local_round_lamb= options['post_local_round_lamb']
        self.post_lr = options['post_lr']
        self.calib = options['calibration']
        self.global_delta, self.local_delta = torch.tensor(self.fairness_constraints['global']), torch.tensor(self.fairness_constraints['local'])


        # initilaize local model
        self.model = model
        self.global_params = self.get_model_params()
        self.local_u = torch.zeros_like(self.global_params)
        self.global_fair_score = 0

        if options['criterion'] == 'celoss':
            self.criterion = nn.CrossEntropyLoss()
            self.mission = 'multiclass'
        elif options['criterion'] == 'mseloss':
            self.criterion = nn.MSELoss()
            self.mission = 'reg'
        elif options['criterion'] == 'bceloss':
            self.criterion = nn.BCELoss()
            self.mission = 'binary'
        self.num_local_round = options['num_local_round']

        # use gpu
        self.gpu = options['gpu'] if 'gpu' in options else False
        self.device = options['device']
        
        if 'gpu' in options and (options['gpu'] is True):
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            self.model = self.model.to(self.device)
            # print('>>> Use gpu on self.device {}'.format(self.device.index))

        train_size = len(self.train_data)
        val_size = len(self.val_data)
        test_size = len(self.test_data)
        
        self.train_dataloader = DataLoader(self.train_data, batch_size = self.batch_size, shuffle = True)
        self.train_dataloader_iter = enumerate(self.train_dataloader)
        self.val_dataloader = DataLoader(self.val_data, batch_size = self.batch_size , shuffle = False)
        self.test_dataloader = DataLoader(self.test_data, batch_size = self.batch_size, shuffle = False)

        self.train_samples_num = len(self.train_data)
        self.val_samples_num = len(self.val_data)
        self.test_samples_num = len(self.test_data)

        # optimizer
        if options['local_optimizer'].lower() == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=self.local_lr, weight_decay=self.wd)
        elif options['local_optimizer'].lower() == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.local_lr, weight_decay=self.wd)
        elif options['local_optimizer'].lower() == 'adagrad':
            self.optimizer = optim.adagrad(self.model.parameters(), lr=self.local_lr, weight_decay=self.wd)

        self.val_groups = torch.as_tensor(self.val_data.A).view(-1)
        self.val_labels = torch.as_tensor(self.val_data.Y).view(-1)
        total_validation = self.data_info['val_num']
        self.local_counts = {a: int((self.val_groups == a).sum()) for a in GROUPS}
        self.global_counts = {a: int(np.asarray(self.data_info['val_A_info'].get(a, 0)).item())
                              for a in GROUPS}
        self.local_joint = {
            y: {a: int(((self.val_groups == a) & (self.val_labels == y)).sum())
                for a in GROUPS} for y in GROUPS
        }
        self.global_joint = {
            y: {a: int(np.asarray(self.data_info[f'val_Y{y}_A_info'].get(a, 0)).item())
                for a in GROUPS} for y in GROUPS
        }
        self.val_group_mass = {
            a: self.local_counts[a] / total_validation if total_validation else 0.0
            for a in GROUPS
        }

    @staticmethod
    def move_model_to_gpu(model, options):
        if 'gpu' in options and (options['gpu'] is True):
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if 'device' not in options else options['device']
            # torch.backends.cudnn.deterministic = True
            # torch.backends.cudnn.enabled = True
            # torch.backends.cudnn.benchmark = True
            model.to(device)
            print('>>> Use gpu on self.device {}'.format(device.index))
        else:
            print('>>> Do not use gpu')

    def set_params(self, flat_params):
        '''set model parameters, where input is a flat parameter'''
        self.model.set_params(flat_params)

    def get_model_params(self):
        '''get local flat model parameters, transform torch model parameters into flat tensor'''
        return self.model.get_flat_params()
    
    def get_global_params(self, global_params):
        self.global_params = copy.deepcopy(global_params)

    def get_next_train_batch(self, dataloader=None, dataloader_iter=None):
        if not dataloader:
            dataloader = self.train_dataloader
        if not dataloader_iter:
            dataloader_iter = self.train_dataloader_iter

        try:
            _, batch_data = dataloader_iter.__next__()
        except StopIteration:
            dataloader_iter = enumerate(dataloader)
            _, batch_data = dataloader_iter.__next__()

        return batch_data
    
    def get_val_score(self):
        self.model.eval()
        batches = []
        with torch.no_grad():
            for x, _, _ in self.val_dataloader:
                batches.append(self.model(x.to(self.device)).detach().reshape(-1).cpu())
        self.val_score = torch.cat(batches) if batches else torch.empty(0)
        return self.val_score

    def calibration(self, train=True, test_score=None, group=None):
        if train:
            self.calibrators = {}
            for a in GROUPS:
                mask = self.val_groups == a
                labels = self.val_labels[mask].numpy()
                if np.unique(labels).size < 2:
                    continue
                # Import only when a group has enough label support to fit.
                from netcal.scaling import BetaCalibration
                calibrator = BetaCalibration()
                scores = self.val_score[mask].numpy()
                calibrator.fit(scores, labels)
                self.calibrators[a] = calibrator
                self.val_score[mask] = torch.as_tensor(
                    calibrator.transform(scores), dtype=self.val_score.dtype).view(-1)
            return True

        calibrated = test_score.clone()
        for a, calibrator in self.calibrators.items():
            mask = group == a
            if mask.any():
                calibrated[mask] = torch.as_tensor(
                    calibrator.transform(test_score[mask].numpy()), dtype=test_score.dtype).view(-1)
        return calibrated

    def _supports(self):
        if self.fair_metric == 'DP':
            return (self.global_counts,), (self.local_counts,)
        # LoGoFair stores EO duals in TPR, FPR order.
        return tuple(self.global_joint[y] for y in (1, 0)), tuple(self.local_joint[y] for y in (1, 0))

    def _margin(self, score, group, local_duals, global_duals):
        """The signed Bayes score in Theorem 1, divided by the group mass."""
        margin = 2 * score - 1
        direction = 1 - 2 * group
        global_supports, local_supports = self._supports()
        for index, (global_counts, local_counts) in enumerate(zip(global_supports, local_supports)):
            if self.fair_metric == 'DP':
                weight = 1
                direction = -direction
            else:
                weight = score if index == 0 else 1 - score

            # A client with an incomplete comparison still contributes its samples
            # to globally supported constraints. Local constraints need both sides.
            if all(global_counts.values()):
                global_probability = global_counts[group] / self.data_info['val_num']
                margin = margin + direction * global_duals[index].to(score.device) / global_probability * weight
            if all(local_counts.values()):
                local_probability = local_counts[group] / self.data_info['val_num']
                mu = local_duals[index].to(score.device)
                margin = margin + direction * (mu[0] - mu[1]) / local_probability * weight
        return margin

    def _objective(self, local_duals, global_duals, smooth):
        global_supports, local_supports = self._supports()
        # Retain a zero gradient when all constraints are unusable.
        objective = sum(0 * dual.sum() for dual in (*local_duals, *global_duals))
        for a in GROUPS:
            if self.local_counts[a] == 0:
                continue
            scores = self.val_score[self.val_groups == a]
            margin = self.val_group_mass[a] * self._margin(scores, a, local_duals, global_duals)
            loss = F.softplus(margin, beta=self.FFP_beta) if smooth else F.relu(margin)
            objective = objective + loss.mean()
        for dual, support in zip(global_duals, global_supports):
            if all(support.values()):
                objective = objective + self.global_delta * dual.abs().sum() / self.client_num
        for dual, support in zip(local_duals, local_supports):
            if all(support.values()):
                objective = objective + self.local_delta * dual.sum()
        return objective

    def _post_parameters(self):
        if self.fair_metric == 'DP':
            return (self.local_mu,), (self.global_lamb,)
        return (self.local_mu_1, self.local_mu_2), (self.global_lamb_1, self.global_lamb_2)

    def _set_local_duals(self, duals):
        if self.fair_metric == 'DP':
            self.local_mu = duals[0]
        else:
            self.local_mu_1, self.local_mu_2 = duals

    def _optimize_local(self, local_duals, global_duals, rounds, smooth):
        _, supports = self._supports()
        result = list(local_duals)
        for index, support in enumerate(supports):
            if not all(support.values()):
                continue
            value = result[index].clone().detach().requires_grad_()
            result[index] = value
            for _ in range(rounds):
                loss = self._objective(result, global_duals, smooth)
                gradient, = torch.autograd.grad(loss, value)
                with torch.no_grad():
                    value.mul_(torch.exp(-self.post_lr * gradient))
            result[index] = value.detach()
        return tuple(result)

    def local_fair_post(self):
        local_duals, global_duals = self._post_parameters()
        local_duals = self._optimize_local(
            local_duals, global_duals, self.post_local_round_mu, smooth=True)
        self._set_local_duals(local_duals)

        result = list(global_duals)
        global_supports, _ = self._supports()
        for index, support in enumerate(global_supports):
            if not all(support.values()):
                continue
            value = result[index].clone().detach().requires_grad_()
            result[index] = value
            for _ in range(self.post_local_round_lamb):
                loss = self._objective(local_duals, result, smooth=True)
                gradient, = torch.autograd.grad(loss, value)
                with torch.no_grad():
                    value.sub_(5 * self.post_lr * gradient)
                    if self.fair_metric == 'EO':
                        value.clamp_(min=0)
            result[index] = value.detach()
        return result[0] if self.fair_metric == 'DP' else tuple(result)

    def local_train(self):

        begin_time = time.time()

        for _ in range(self.num_local_round):
            self.model.train()
            (x, y, a) = self.get_next_train_batch()
            x, y = x.to(self.device), y.to(self.device).reshape(-1, 1)
            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = self.criterion(pred, y)
            loss.backward()
            self.optimizer.step() 

        self.local_model = self.get_model_params()

        train_stats = self.model_eval(self.train_dataloader)
        param_dict = {'norm': torch.norm(self.local_model).item(),
            'max': self.local_model.max().item(),
            'min': self.local_model.min().item()}
        
        return_dict = {'loss': train_stats['loss'] / train_stats['num'],
            'acc': train_stats['acc'] / train_stats['num']}
        return_dict.update(param_dict)

        end_time = time.time()
        stats = {'id': self.cid, 'time': round(end_time - begin_time, 2)}
        stats.update(return_dict)
        return (len(self.train_data), self.local_model), stats
    
    def _refine_eo(self, local_duals, global_duals):
        # Keep the original threshold search's rate-based refinement, one
        # label at a time, with a finite iteration budget.
        _, supports = self._supports()
        steps = {
            index: 0.02 * min(support.values()) / self.data_info['val_num']
            for index, support in enumerate(supports) if all(support.values())
        }
        if not steps:
            return local_duals

        signed = [(mu[0] - mu[1]).item() for mu in local_duals]
        duals = local_duals
        max_steps = min(1000, int(1 / max(steps.values())))
        for _ in range(max_steps):
            prediction = torch.zeros_like(self.val_groups, dtype=torch.bool)
            for a in GROUPS:
                mask = self.val_groups == a
                if mask.any():
                    prediction[mask] = self._margin(self.val_score[mask], a, duals, global_duals) >= 0
            changed = False
            for index, step in steps.items():
                y = 1 - index
                rates = [prediction[(self.val_groups == a) & (self.val_labels == y)].float().mean()
                         for a in GROUPS]
                disparity = (rates[1] - rates[0]).item()
                if abs(disparity) > 2 * self.local_delta.item():
                    signed[index] += step if disparity > 0 else -step
                    changed = True
            if not changed:
                break
            duals = tuple(mu.new_tensor([max(value, 0), max(-value, 0)])
                          for mu, value in zip(local_duals, signed))
        return duals

    def local_post_eval(self):
        local_duals, global_duals = self._post_parameters()
        if self.fair_metric == 'DP':
            local_duals = self._optimize_local(
                local_duals, global_duals, 5 * self.post_local_round_mu, smooth=False)
        else:
            local_duals = self._refine_eo(local_duals, global_duals)
        self._set_local_duals(local_duals)

        params = (local_duals, global_duals)
        return {
            'val': self.model_eval(self.val_dataloader, local_fair=True, post_params=params),
            'test': self.model_eval(self.test_dataloader, local_fair=True, post_params=params),
        }

    def model_eval(self, dataLoader, local_fair=False, post_params=None):
        self.model.eval()
        test_loss = test_acc = test_num = 0
        positive = dict.fromkeys(COUNT_KEYS, 0)
        support = dict.fromkeys(COUNT_KEYS, 0)
        with torch.no_grad():
            for x, y, group in dataLoader:
                x = x.to(self.device)
                y = y.to(self.device).reshape(-1, 1)
                group = group.to(self.device).reshape(-1, 1)
                pred = self.model(x)

                if post_params is not None and self.calib:
                    pred = self.calibration(train=False, test_score=pred.cpu(), group=group.cpu()).to(self.device)

                loss = self.criterion(pred, y)
                if self.mission == 'binary':
                    if post_params is None:
                        predicted = pred >= 0.5
                    else:
                        predicted = torch.zeros_like(group, dtype=torch.bool)
                        for a in GROUPS:
                            mask = group == a
                            if mask.any():
                                predicted[mask] = self._margin(pred[mask], a, *post_params) >= 0
                elif self.mission == 'multiclass':
                    predicted = pred.argmax(dim=1, keepdim=True)

                test_loss += loss.item() * y.size(0)
                test_acc += predicted.eq(y).sum().item()
                test_num += y.size(0)
                for a in GROUPS:
                    mask = group == a
                    support[a,] += int(mask.sum())
                    positive[a,] += int((mask & (predicted == 1)).sum())
                    for label in GROUPS:
                        cell = mask & (y == label)
                        support[a, label] += int(cell.sum())
                        positive[a, label] += int((cell & (predicted == 1)).sum())

        result = {'loss': test_loss, 'acc': test_acc, 'num': test_num,
                  'local_fair_info': {'positive': positive, 'support': support}}
        if local_fair:
            result['local_fair_measure'] = binary_fairness(positive, support)[self.fair_metric]
        return result

    def local_eval(self):
        train_data_test = self.model_eval(self.train_dataloader)
        val_data_test = self.model_eval(self.val_dataloader)
        test_data_test  = self.model_eval(self.test_dataloader)
        return {'train':train_data_test, 'val': val_data_test,'test':test_data_test}

        
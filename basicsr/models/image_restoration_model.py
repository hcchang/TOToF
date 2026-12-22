# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from BasicSR (https://github.com/xinntao/BasicSR)
# Copyright 2018-2020 BasicSR Authors
# ------------------------------------------------------------------------
import importlib
from multiprocessing import Value
import torch
from collections import OrderedDict
from copy import deepcopy
from os import path as osp
from tqdm import tqdm
import os
import torchvision.transforms.functional as F

from basicsr.models.archs import define_network
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger, imwrite, tensor2img

loss_module = importlib.import_module('basicsr.models.losses')
metric_module = importlib.import_module('basicsr.metrics')


class ImageRestorationModel(BaseModel):
    """Base Deblur model for single image deblur."""

    def __init__(self, opt):
        super(ImageRestorationModel, self).__init__(opt)

        # define network
        self.net_g = define_network(deepcopy(opt['network_g']))
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        # load pretrained models
        load_path = self.opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            self.load_network(self.net_g, load_path,
                              self.opt['path'].get('strict_load_g', True), param_key=self.opt['path'].get('param_key', 'params'))
        if self.is_train:
            self.init_training_settings()

    def init_training_settings(self):
        self.net_g.train()
        train_opt = self.opt['train']

        # define losses
        if train_opt.get('depth_opt'):
            depth_type = train_opt['depth_opt'].pop('type')
            cri_depth_cls = getattr(loss_module, depth_type)
            self.cri_depth = cri_depth_cls(**train_opt['depth_opt']).to(
                self.device)
        else:
            self.cri_depth = None

        if train_opt.get('mask_opt'):
            mask_type = train_opt['mask_opt'].pop('type')
            cri_mask_cls = getattr(loss_module, mask_type)
            self.cri_mask = cri_mask_cls(
                **train_opt['mask_opt']).to(self.device)
        else:
            self.cri_mask = None

        if self.cri_depth is None and self.cri_mask is None:
            raise ValueError('Both depth and mask losses are None.')

        # set up optimizers and schedulers
        self.setup_optimizers()
        self.setup_schedulers()

    def setup_optimizers(self):
        train_opt = self.opt['train']
        optim_params = []
        optim_params_lowlr = []

        for k, v in self.net_g.named_parameters():
            if v.requires_grad:
                if k.startswith('module.offsets') or k.startswith('module.dcns'):
                    optim_params_lowlr.append(v)
                else:
                    optim_params.append(v)
            else:
                logger = get_root_logger()
                logger.warning(f'Params {k} will not be optimized.')
        # print(optim_params)
        ratio = 0.1

        optim_type = train_opt['optim_g'].pop('type')
        if optim_type == 'Adam':
            self.optimizer_g = torch.optim.Adam([{'params': optim_params}, {'params': optim_params_lowlr, 'lr': train_opt['optim_g']['lr'] * ratio}],
                                                **train_opt['optim_g'])
        # elif optim_type == 'SGD':
        #     self.optimizer_g = torch.optim.SGD(optim_params,
        #                                        **train_opt['optim_g'])
        else:
            raise NotImplementedError(
                f'optimizer {optim_type} is not supperted yet.')
        self.optimizers.append(self.optimizer_g)
        # print(self.optimizer_g)
        # exit(0)

    def feed_data(self, data):
        self.lq = data['lq'].to(self.device)
        if 'gt' in data:
            self.gt = data['gt'].to(self.device)
            self.gt_mask = data['gt_mask'].to(self.device)

    def transpose(self, t, trans_idx):
        # print('transpose jt .. ', t.size())
        if trans_idx >= 4:
            t = torch.flip(t, [3])
        return torch.rot90(t, trans_idx % 4, [2, 3])

    def transpose_inverse(self, t, trans_idx):
        # print( 'inverse transpose .. t', t.size())
        t = torch.rot90(t, 4 - trans_idx % 4, [2, 3])
        if trans_idx >= 4:
            t = torch.flip(t, [3])
        return t

    def grids(self):
        b, c, h, w = self.lq.size()
        self.original_size = self.lq.size()
        assert b == 1
        crop_size = self.opt['val'].get('crop_size')
        # step_j = self.opt['val'].get('step_j', crop_size)
        # step_i = self.opt['val'].get('step_i', crop_size)
        # adaptive step_i, step_j
        num_row = (h - 1) // crop_size + 1
        num_col = (w - 1) // crop_size + 1

        import math
        step_j = crop_size if num_col == 1 else math.ceil(
            (w - crop_size) / (num_col - 1) - 1e-8)
        step_i = crop_size if num_row == 1 else math.ceil(
            (h - crop_size) / (num_row - 1) - 1e-8)

        # print('step_i, stepj', step_i, step_j)
        # exit(0)

        parts = []
        idxes = []

        # cnt_idx = 0

        i = 0  # 0~h-1
        last_i = False
        while i < h and not last_i:
            j = 0
            if i + crop_size >= h:
                i = h - crop_size
                last_i = True

            last_j = False
            while j < w and not last_j:
                if j + crop_size >= w:
                    j = w - crop_size
                    last_j = True
                # from i, j to i+crop_szie, j + crop_size
                # print(' trans 8')
                for trans_idx in range(self.opt['val'].get('trans_num', 1)):
                    parts.append(self.transpose(
                        self.lq[:, :, i:i + crop_size, j:j + crop_size], trans_idx))
                    idxes.append({'i': i, 'j': j, 'trans_idx': trans_idx})
                    # cnt_idx += 1
                j = j + step_j
            i = i + step_i
        if self.opt['val'].get('random_crop_num', 0) > 0:
            for _ in range(self.opt['val'].get('random_crop_num')):
                import random
                i = random.randint(0, h - crop_size)
                j = random.randint(0, w - crop_size)
                trans_idx = random.randint(
                    0, self.opt['val'].get('trans_num', 1) - 1)
                parts.append(self.transpose(
                    self.lq[:, :, i:i + crop_size, j:j + crop_size], trans_idx))
                idxes.append({'i': i, 'j': j, 'trans_idx': trans_idx})

        self.origin_lq = self.lq
        self.lq = torch.cat(parts, dim=0)
        # print('parts .. ', len(parts), self.lq.size())
        self.idxes = idxes

    def grids_inverse(self):
        preds = torch.zeros(self.original_size).to(self.device)
        b, c, h, w = self.original_size

        print('...', self.device)

        count_mt = torch.zeros((b, 1, h, w)).to(self.device)
        crop_size = self.opt['val'].get('crop_size')

        for cnt, each_idx in enumerate(self.idxes):
            i = each_idx['i']
            j = each_idx['j']
            trans_idx = each_idx['trans_idx']
            preds[0, :, i:i + crop_size, j:j + crop_size] += self.transpose_inverse(
                self.output[cnt, :, :, :].unsqueeze(0), trans_idx).squeeze(0)
            count_mt[0, 0, i:i + crop_size, j:j + crop_size] += 1.

        self.output = preds / count_mt
        self.lq = self.origin_lq

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        preds = self.net_g(self.lq)
        if not isinstance(preds, list):
            preds = [preds]

        self.output = preds[-1]

        l_total = 0
        loss_dict = OrderedDict()
        # depth loss
        if self.cri_depth:
            l_depth = 0.
            for i in range(2):
                tmp_gt = F.resize(self.gt, (preds[i].shape[2], preds[i].shape[3]))
                tmp_gt_mask = F.resize(self.gt_mask, (preds[i].shape[2], preds[i].shape[3]))

                l_depth += self.cri_depth(preds[i] * tmp_gt_mask, tmp_gt * tmp_gt_mask)
            # print('l depth ... ', l_depth)
            l_total += l_depth
            loss_dict['l_depth'] = l_depth
        # mask loss
        if self.cri_mask:
            l_mask = 0
            for i in range(2, 3):
                tmp_gt_mask = F.resize(self.gt_mask, (preds[i].shape[2], preds[i].shape[3]))
                l_mask += self.cri_mask(preds[i], tmp_gt_mask)

            if l_mask is not None:
                l_total += l_mask
                loss_dict['l_mask'] = l_mask

        l_total = l_total + 0 * sum(p.sum() for p in self.net_g.parameters())

        l_total.backward()
        use_grad_clip = self.opt['train'].get('use_grad_clip', True)
        if use_grad_clip:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), 0.01)
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self):
        self.net_g.eval()
        with torch.no_grad():
            n = self.lq.size(0)
            outs = []
            m = self.opt['val'].get('max_minibatch', n)
            i = 0
            while i < n:
                j = i + m
                if j >= n:
                    j = n
                pred = self.net_g(self.lq[i:j, :, :, :])
                self.output = pred
                # if isinstance(pred, list):
                #     pred = pred[-1]
                # print('pred .. size', pred.size())
                i = j
            #self.output = torch.cat(outs, dim=0)
        self.net_g.train()

    def single_image_inference(self, img, save_path):
        self.feed_data(data={'lq': img.unsqueeze(dim=0)})

        if self.opt['val'].get('grids') is not None:
            self.grids()

        self.test()

        if self.opt['val'].get('grids') is not None:
            self.grids_inverse()

        visuals = self.get_current_visuals()
        sr_img = tensor2img([visuals['result']])
        imwrite(sr_img, save_path)

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image):
        logger = get_root_logger()
        # logger.info('Only support single GPU validation.')
        import os
        if os.environ['LOCAL_RANK'] == '0':
            return self.nondist_validation(dataloader, current_iter, tb_logger, save_img, rgb2bgr, use_image)
        else:
            return 0.

    def nondist_validation(self, dataloader, current_iter, tb_logger,
                           save_img, rgb2bgr, use_image):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None

        if with_metrics:
            self.metric_results = {}
            for index, dataset in dataloader.dataset.datasets.items():
                for metric in self.opt['val']['metrics'].keys():
                    self.metric_results[index + '_' + metric] = 0
        for index, dataset in dataloader.dataset.datasets.items():
            dataloader.dataset.choose_dataset(index)
            pbar = tqdm(total=len(dataloader), unit='image')
            cnt = 0
            for idx, val_data in enumerate(dataloader):
                img_name = osp.basename(val_data['lq_path'][0]).split('.')[0]
                # if img_name[-1] != '9':
                #     continue

                # print('val_data .. ', val_data['lq'].size(), val_data['gt'].size())

                self.feed_data(val_data)
                if self.opt['val'].get('grids') is not None:
                    self.grids()

                self.test()

                if self.opt['val'].get('grids') is not None:
                    self.grids_inverse()

                visuals = self.get_current_visuals()
                sr_img = tensor2img([visuals['result']], rgb2bgr=rgb2bgr)
                sr_mask = tensor2img([visuals['mask']], rgb2bgr=rgb2bgr)
                if 'gt' in visuals:
                    gt_img = tensor2img([visuals['gt']], rgb2bgr=rgb2bgr)
                    gt_mask = tensor2img([visuals['gt_mask']], rgb2bgr=rgb2bgr)
                    del self.gt
                    del self.gt_mask

                # tentative for out of GPU memory
                del self.lq
                del self.output
                torch.cuda.empty_cache()

                if save_img:

                    if self.opt['is_train']:

                        save_img_path = osp.join(self.opt['path']['visualization'],
                                                    img_name,
                                                    f'{img_name}_{current_iter}.png')

                        save_gt_img_path = osp.join(self.opt['path']['visualization'],
                                                    img_name,
                                                    f'{img_name}_{current_iter}_gt.png')
                        save_img_mask_path = osp.join(self.opt['path']['visualization'],
                                                    img_name,
                                                    f'{img_name}_{current_iter}_mask.png')
                        save_gt_mask_path = osp.join(self.opt['path']['visualization'],
                                                    img_name,
                                                    f'{img_name}_{current_iter}_gt_mask.png')
                    else:

                        save_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}.png')
                        save_gt_img_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_gt.png')
                        save_img_mask_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_mask.png')
                        save_gt_mask_path = osp.join(
                            self.opt['path']['visualization'], dataset_name,
                            f'{img_name}_gt_mask.png')

                    imwrite(sr_img*255, save_img_path)
                    imwrite(sr_mask*255, save_img_mask_path)
                    imwrite(gt_img*255, save_gt_img_path)
                    imwrite(gt_mask*255, save_gt_mask_path)

                if with_metrics:
                    # calculate metrics
                    opt_metric = deepcopy(self.opt['val']['metrics'])
                    if use_image:
                        for name, opt_ in opt_metric.items():
                            metric_type = opt_.pop('type')
                            self.metric_results[index + '_' + name] += getattr(
                                metric_module, metric_type)(sr_img, gt_img, **opt_)
                    else:
                        for name, opt_ in opt_metric.items():
                            metric_type = opt_.pop('type')
                            self.metric_results[index + '_' + name] += getattr(
                                metric_module, metric_type)(visuals['result'], visuals['gt'],
                                                            **opt_)

                pbar.update(1)
                pbar.set_description(f'Val {img_name}')
                cnt += 1
            # if cnt == 300:
            #     break
            pbar.close()

        current_metric = 0.
        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= cnt
                current_metric = self.metric_results[metric]

            self._log_validation_metric_values(current_iter, dataset_name,
                                               tb_logger)
        return current_metric

    def _log_validation_metric_values(self, current_iter, dataset_name,
                                      tb_logger):
        log_str = f'Validation {dataset_name},\t'
        for metric, value in self.metric_results.items():
            log_str += f'\t # {metric}: {value:.4f}'
        logger = get_root_logger()
        logger.info(log_str)
        if tb_logger:
            for metric, value in self.metric_results.items():
                tb_logger.add_scalar(f'metrics/{metric}', value, current_iter)

    def cosine_similarity(self, dataloader, current_iter, tb_logger, rgb2bgr):

        for index, dataset in dataloader.dataset.datasets.items():
            dataloader.dataset.choose_dataset(index)
            # print("aaaaa",index)
            # print(len(dataloader))

            self.metric_results = {
                index + '_cosine_similarity': 0
            }

            pbar = tqdm(total=len(dataloader), unit='image')

            cnt = 0

            for idx, test_data in enumerate(dataloader):
                lq_path = test_data['lq_path'][0]
                save_path = test_data['save_path'][0]
                _dir, filename = osp.splitext(save_path)

                self.feed_data(test_data)
                self.test()

                visuals = self.get_current_visuals()
                sr_img = tensor2img([visuals['result']], rgb2bgr=rgb2bgr)

                # tentative for out of GPU memory
                del self.lq
                del self.output
                torch.cuda.empty_cache()

                imwrite(sr_img, save_path)
                pbar.update(1)
                pbar.set_description(f'Test {filename}')
            cs = get_cosine_similairty(dataset['save_folder'])
            pbar.close()
            current_metric = 0.

            self.metric_results[index + '_cosine_similarity'] = cs
            self._log_validation_metric_values(current_iter, index, tb_logger)
        return current_metric

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['lq'] = self.lq.detach().cpu()
        out_dict['result'] = self.output[0].detach().cpu()
        out_dict['mask'] = self.output[2].detach().cpu()
        if hasattr(self, 'gt'):
            out_dict['gt'] = self.gt.detach().cpu()
            out_dict['gt_mask'] = self.gt_mask.detach().cpu()
        return out_dict

    def save(self, epoch, current_iter):
        self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)

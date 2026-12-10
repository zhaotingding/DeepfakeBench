# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30
# description: training code.

import argparse
import os

# 命令行参数解析器，用于接收训练相关配置
parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='training/config/detector/sbi.yaml',
                    # 想要换backbone，先配置config下的detector的配置文件，然后在这里指定路径
                    help='path to detector YAML file')
parser.add_argument("--train_dataset", nargs="+")
parser.add_argument("--test_dataset", nargs="+",
                    help="test datasets for this run and its mean checkpoint score (default: test_config.yaml)")
parser.add_argument('--no-save_ckpt', dest='save_ckpt', action='store_false', default=True)  # 是否保存模型检查点 默认保存
parser.add_argument('--no-save_feat', dest='save_feat', action='store_false', default=True)  # 是否保存特征 输入--no-save_feat 不保存
parser.add_argument("--ddp", action='store_true', default=False)  # 是否启用分布式数据并行
parser.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int, default=int(os.environ.get('LOCAL_RANK', '0')))  # 分布式训练中的本地进程编号，设备编号
parser.add_argument('--task_target', type=str, default="", help='specify the target of current training task')
if __name__ == '__main__':
    args = parser.parse_args()

from path_config import load_training_configs

from os.path import join
import cv2
import random
import datetime
import logging
import time
from tqdm import tqdm
import numpy as np
from datetime import timedelta
from copy import deepcopy
from PIL import Image as pil_image

import torch
import torch.nn as nn
import torch.nn.parallel  # 用于多GPU并行训练
import torch.backends.cudnn as cudnn  # 提供对NVIDIA cuDNN的支持，加速训练
import torch.utils.data
import torch.optim as optim
from torch.utils.data.distributed import DistributedSampler  # 分布式采样器
import torch.distributed as dist

from optimizor.SAM import SAM  # 引入SAM优化器（Sharpness-Aware Minimization）
from optimizor.LinearLR import LinearDecayLR  # 自定义的线性学习率衰减器

from dataset import *
from metrics.utils import parse_metric_for_print  # 工具函数，用于格式化评价指标输出
from logger import create_logger


def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    if config['cuda']:
        torch.manual_seed(config['manualSeed'])
        torch.cuda.manual_seed_all(config['manualSeed'])


def prepare_training_data(config):
    # Only use the blending dataset class in training
    if 'dataset_type' in config and config['dataset_type'] == 'blend':
        if config['model_name'] == 'facexray':
            train_set = FFBlendDataset(config)
        elif config['model_name'] == 'fwa':
            train_set = FWABlendDataset(config)
        elif config['model_name'] == 'sbi':
            train_set = SBIDataset(config, mode='train')
        elif config['model_name'] == 'lsda':
            train_set = LSDADataset(config, mode='train')
        else:
            raise NotImplementedError(
                'Only facexray, fwa, sbi, and lsda are currently supported for blending dataset'
            )
    elif 'dataset_type' in config and config['dataset_type'] == 'pair':
        train_set = pairDataset(config, mode='train')  # Only use the pair dataset class in training
    elif 'dataset_type' in config and config['dataset_type'] == 'iid':
        train_set = IIDDataset(config, mode='train')
    elif 'dataset_type' in config and config['dataset_type'] == 'I2G':
        train_set = I2GDataset(config, mode='train')
    elif 'dataset_type' in config and config['dataset_type'] == 'lrl':
        train_set = LRLDataset(config, mode='train')
    else:
        train_set = DeepfakeAbstractBaseDataset(
                    config=config,
                    mode='train',
                )
    if config['model_name'] == 'lsda':  # 根据模型名称或配置决定是否使用自定义采样器或分布式采样器
        from dataset.lsda_dataset import CustomSampler
        custom_sampler = CustomSampler(num_groups=train_set.num_groups, n_frame_per_vid=config['frame_num']['train'], batch_size=config['train_batchSize'], videos_per_group=train_set.videos_per_group)  # 实例化一个自定义采样器，CustomSampler 可以控制如何在每个批次中选择视频和帧
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                num_workers=int(config['workers']),
                sampler=custom_sampler, 
                collate_fn=train_set.collate_fn,
            )
    elif config['ddp']:  # 如果启用分布式数据并行
        sampler = DistributedSampler(train_set)  # 使用分布式采样器
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                num_workers=int(config['workers']),
                collate_fn=train_set.collate_fn,
                sampler=sampler
            )
    else:  # 单GPU或普通训练
        train_data_loader = \
            torch.utils.data.DataLoader(
                dataset=train_set,
                batch_size=config['train_batchSize'],
                shuffle=True,
                num_workers=int(config['workers']),  #控制多少个子进程并行准备数据
                collate_fn=train_set.collate_fn,  # 这时默认拼接可能失败，因此 Dataset 自己提供：collate_fn 告诉 DataLoader 应该怎样把单样本合并成 batch。
                )
    return train_data_loader  #  注意这里返回的不是全部图像 Tensor。它返回的是一个可迭代的数据供应器。此创建 DataLoader 时，一般没有立刻把所有图像读入内存。


def prepare_testing_data(config):
    def get_test_data_loader(config, test_name):
        # update the config dictionary with the specific testing dataset
        # 创建配置的副本，防止修改原始配置 create a copy of config to avoid altering the original one
        config = config.copy()  # create a copy of config to avoid altering the original one
        config['test_dataset'] = test_name  # specify the current test dataset
        if test_name in config.get('rgb_test_datasets', ()):
            config['lmdb'] = False
        if not config.get('dataset_type', None) == 'lrl':
            test_set = DeepfakeAbstractBaseDataset(
                    config=config,
                    mode='test',
            )
        else:
            test_set = LRLDataset(
                config=config,
                mode='test',
            )

        test_data_loader = \
            torch.utils.data.DataLoader(
                dataset=test_set,
                batch_size=config['test_batchSize'],
                shuffle=False,  # 测试时不打乱数据
                num_workers=int(config['workers']),
                collate_fn=test_set.collate_fn,
                drop_last = False,  # 分组评测保留最后一批，保证预测与样本一一对应
            )

        return test_data_loader

    test_data_loaders = {}
    for one_test_name in config['test_dataset']:  # 创建多个测试数据加载器
        test_data_loaders[one_test_name] = get_test_data_loader(config, one_test_name)
    return test_data_loaders


def choose_optimizer(model, config):  # 选择优化器 梯度告诉你往哪个方向走，优化器决定具体怎样走、走多远
    opt_name = config['optimizer']['type']
    if opt_name == 'sgd':
        optimizer = optim.SGD(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
            weight_decay=config['optimizer'][opt_name]['weight_decay']
        )
        return optimizer
    elif opt_name == 'adam':
        optimizer = optim.Adam(
            params=model.parameters(),
            lr=config['optimizer'][opt_name]['lr'],
            weight_decay=config['optimizer'][opt_name]['weight_decay'],
            betas=(config['optimizer'][opt_name]['beta1'], config['optimizer'][opt_name]['beta2']),
            eps=config['optimizer'][opt_name]['eps'],
            amsgrad=config['optimizer'][opt_name]['amsgrad'],
        )
        return optimizer
    elif opt_name == 'sam':
        optimizer = SAM(
            model.parameters(), 
            optim.SGD, 
            lr=config['optimizer'][opt_name]['lr'],
            momentum=config['optimizer'][opt_name]['momentum'],
        )
    else:
        raise NotImplementedError('Optimizer {} is not implemented'.format(config['optimizer']))
    return optimizer


def choose_scheduler(config, optimizer):  # 学习率调度器 优化器决定怎么更新，scheduler决定学习率如何随训练变化。Scheduler 并不直接更新模型参数 scheduler → optimizer.param_groups[i]['lr'] → 影响下一次 optimizer.step() 的步长
    if config['lr_scheduler'] is None:
        return None
    elif config['lr_scheduler'] == 'step':  # 说明要使用StepLR调度器 作用：每隔固定的 step_size 个 epoch，将学习率乘以一个因子 gamma，用于控制的优化器，每隔多少个 epoch 调整一次学习率，学习率缩放因子
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config['lr_step'],
            gamma=config['lr_gamma'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['lr_T_max'],
            eta_min=config['lr_eta_min'],
        )
        return scheduler
    elif config['lr_scheduler'] == 'linear':  # 如果配置中 lr_scheduler 被设置为 'linear'，说明要使用LinearDecayLR调度器。
        scheduler = LinearDecayLR(
            optimizer,
            config['nEpochs'],
            int(config['nEpochs']/4),
        )
        return scheduler
    else:
        raise NotImplementedError('Scheduler {} is not implemented'.format(config['lr_scheduler']))


def choose_metric(config):  # 选择评价指标
    metric_scoring = config['metric_scoring']  #selection metric 用哪个指标挑选最佳 checkpoint
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def prepare_run_logger(config):
    # 全部进程使用 rank 0 的实验时间。只有主进程打开日志文件、写入配置头。
    primary = not config['ddp'] or dist.get_rank() == 0
    stamp = [datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S') if primary else None]
    if config['ddp']:
        dist.broadcast_object_list(stamp, src=0)
    timenow = stamp[0]
    if not primary:
        logger = logging.getLogger('deepfakebench.worker')
        logger.disabled = True
        return logger, timenow
    task_str = f"_{config['task_target']}" if config.get('task_target', None) is not None else ""
    logger_path =  os.path.join(
                config['log_dir'],
                config['model_name'] + task_str + '_' + timenow
            )
    os.makedirs(logger_path, exist_ok=True)
    logger = create_logger(os.path.join(logger_path, 'training.log'))
    logger.info('Save log to {}'.format(logger_path))
    return logger, timenow


def main(args):
    # parse options and load config
    config, test_config = load_training_configs(args.detector_path, args.test_dataset, train_datasets=args.train_dataset)
    torch.cuda.set_device(args.local_rank)  # 设置当前进程的CUDA设备
    config['local_rank']=args.local_rank
    if config['dry_run']:
        config['nEpochs'] = 0
        config['save_feat']=False
    # If arguments are provided, they will overwrite the yaml settings
    config['save_ckpt'] = args.save_ckpt
    config['save_feat'] = args.save_feat
    config['ddp'] = args.ddp
    if config['ddp']:  # 如果启用分布式数据并行（DDP），在所有 rank 开始记录前初始化通信组。
        dist.init_process_group(backend='nccl', timeout=timedelta(minutes=config.get('ddp_timeout_minutes', 180)))
    logger, timenow = prepare_run_logger(config)
    # print configuration
    logger.info("--------------- Configuration ---------------")
    params_string = "Parameters: \n"
    for key, value in config.items():
        params_string += "{}: {}".format(key, value) + "\n"
    logger.info(params_string)

    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True
    # prepare the training data loader
    train_data_loader = prepare_training_data(config)

    # 按本次选定的测试集创建加载器，各库使用自己的 test 划分和存储后端。
    test_data_loaders = None
    if not config['ddp'] or dist.get_rank() == 0:
        test_data_loaders = prepare_testing_data(test_config)

    # prepare the model (detector)
    from detectors import DETECTOR  # 检测器模块
    from trainer.trainer import Trainer
    model_class = DETECTOR[config['model_name']]
    model = model_class(config)  # 实例化模型  这就是大型框架常见的“插件化”设计：

    # prepare the optimizer
    optimizer = choose_optimizer(model, config)

    # prepare the scheduler
    scheduler = choose_scheduler(config, optimizer)

    # prepare the metric
    metric_scoring = choose_metric(config)

    # prepare the trainer
    trainer = Trainer(config, model, optimizer, scheduler, logger, metric_scoring, time_now=timenow)

    # start training
    for epoch in range(config['start_epoch'], config['nEpochs'] + 1):
        trainer.model.epoch = epoch  # 更新模型当前训练的 epoch
        best_metric = trainer.train_epoch(
                    epoch=epoch,
                    train_data_loader=train_data_loader,
                    test_data_loaders=test_data_loaders,
                )
        if best_metric is not None:
            logger.info(f"===> Epoch[{epoch}] end with test {metric_scoring}: {parse_metric_for_print(best_metric)}!")
        if scheduler is not None and not config['SWA']:
            scheduler.step()  # StepLR、余弦与线性调度器按已完成的 epoch 更新。
    logger.info("Best test results over the scheduled evaluations {}".format(parse_metric_for_print(best_metric)))
    # update
    if 'svdd' in config['model_name']:
        model.update_R(epoch)

    # close the tensorboard writers
    for writer in trainer.writers.values():
        writer.close()



if __name__ == '__main__':
    main(args)

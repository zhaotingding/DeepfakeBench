"""
eval pretained model.
"""
import argparse

parser = argparse.ArgumentParser(description='Process some paths.')
parser.add_argument('--detector_path', type=str,
                    default='training/config/detector/resnet34.yaml',
                    help='path to detector YAML file')
parser.add_argument("--test_dataset", nargs="+")
parser.add_argument('--weights_path', type=str,
                    required=True, help='checkpoint to evaluate (relative to repository root or absolute)')
#parser.add_argument("--lmdb", action='store_true', default=False)
if __name__ == '__main__':
    args = parser.parse_args()

import os
from path_config import load_config, project_path
import numpy as np
from os.path import join
import cv2
import random
import datetime
import time
import pickle
from tqdm import tqdm
from copy import deepcopy
from PIL import Image as pil_image
from metrics.utils import average_test_metrics, get_test_metrics
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import torch.utils.data
import torch.optim as optim

from train import prepare_testing_data

from metrics.base_metrics_class import Recorder
from collections import defaultdict


from logger import create_logger

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def init_seed(config):
    if config['manualSeed'] is None:
        config['manualSeed'] = random.randint(1, 10000)
    random.seed(config['manualSeed'])
    torch.manual_seed(config['manualSeed'])
    if config['cuda']:
        torch.cuda.manual_seed_all(config['manualSeed'])


def choose_metric(config):
    metric_scoring = config['metric_scoring']
    if metric_scoring not in ['eer', 'auc', 'acc', 'ap']:
        raise NotImplementedError('metric {} is not implemented'.format(metric_scoring))
    return metric_scoring


def test_one_dataset(model, data_loader, *, collect_features=True):
    prediction_lists = []
    feature_lists = []
    label_lists = []
    for i, data_dict in tqdm(enumerate(data_loader), total=len(data_loader)):
        data_dict['label'] = torch.where(data_dict['label'] != 0, 1, 0)
        for key, value in data_dict.items():
            if torch.is_tensor(value):
                data_dict[key] = value.to(device)

        # model forward without considering gradient computation
        predictions = inference(model, data_dict)
        label_lists += list(data_dict['label'].cpu().detach().numpy())
        prediction_lists += list(predictions['prob'].cpu().detach().numpy())
        if collect_features:
            feature_lists.extend(predictions['feat'].cpu().detach().numpy())
    
    features = np.array(feature_lists) if collect_features else None
    return np.array(prediction_lists), np.array(label_lists), features
    
def test_epoch(model, test_data_loaders):
    # set model to eval mode
    model.eval()

    # define test recorder
    metrics_all_datasets = {}

    # testing for all test data
    keys = test_data_loaders.keys()
    for key in keys:
        data_dict = test_data_loaders[key].dataset.data_dict
        # compute loss for each dataset
        predictions_nps, label_nps, _ = test_one_dataset(model, test_data_loaders[key], collect_features=False)
        
        # compute metric for each dataset
        metric_one_dataset = get_test_metrics(y_pred=predictions_nps, y_true=label_nps,
                                              img_names=data_dict['image'], group_ids=data_dict.get('group'),
                                              group_labels=test_data_loaders[key].dataset.group_labels,
                                              dataset_name=key)
        metrics_all_datasets[key] = metric_one_dataset
        
        # info for each dataset
        tqdm.write(f"dataset: {key}")
        for k, v in metric_one_dataset.items():
            tqdm.write(f"{k}: {v}")

    return metrics_all_datasets

@torch.no_grad()
def inference(model, data_dict):
    predictions = model(data_dict, inference=True)
    return predictions


def main(args):
    # parse options and load config
    config = load_config(args.detector_path, 'test', test_datasets=args.test_dataset)
    weights_path = str(project_path(args.weights_path))
    config['weights_path'] = weights_path
    
    # init seed
    init_seed(config)

    # set cudnn benchmark if needed
    if config['cudnn']:
        cudnn.benchmark = True

    # prepare the testing data loader
    test_data_loaders = prepare_testing_data(config)
    
    # prepare the model (detector)
    from detectors import DETECTOR
    model_class = DETECTOR[config['model_name']]
    model = model_class(config).to(device)
    ckpt = torch.load(weights_path, map_location=device)
    # DistributedDataParallel checkpoints from Bench may carry the wrapper's prefix.
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(ckpt, 'module.')
    model.load_state_dict(ckpt, strict=True)
    print('===> Load checkpoint done!')

    # start testing
    results = test_epoch(model, test_data_loaders)
    if len(results) > 1:
        metric = choose_metric(config)
        mean = average_test_metrics(results, config['test_dataset'], metric)
        print(f"Mean {metric} over {', '.join(results)}: {mean[metric]:.6f}")
    print('===> Test Done!')

if __name__ == '__main__':
    main(args)

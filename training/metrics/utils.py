from sklearn import metrics
import numpy as np


def parse_metric_for_print(metric_dict):
    if metric_dict is None:
        return "\n"
    str = "\n"
    str += "================================ Individual dataset bests across evaluations ================================ \n"
    for key, value in metric_dict.items():
        if key != 'avg':
            str= str+ f"| {key}: "
            for k,v in value.items():
                str = str + f" {k}={v} "
            str= str+ "| \n"
        else:
            str += "============================================================================================= \n"
            str += "================================== Best test mean and scores from that evaluation ====================================== \n"
            avg_dict = value
            for avg_key, avg_value in avg_dict.items():
                if avg_key == 'dataset_dict':
                    for key,value in avg_value.items():
                        str = str + f"| {key}: {value} | \n"
                else:
                    str = str + f"| avg {avg_key}: {avg_value} | \n"
    str += "============================================================================================="
    return str


def average_test_metrics(per_dataset, targets, selection_metric):
    """Equal weight per dataset at one evaluation point, with scores from that same model."""
    if not targets or len(targets) != len(set(targets)) or set(per_dataset) != set(targets):
        raise ValueError(f"Incomplete test average: expected {list(targets)}, got {list(per_dataset)}.")
    scores = {name: float(per_dataset[name][selection_metric]) for name in targets}
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError(f"Non-finite {selection_metric} in test average: {scores}")
    # Only combine quantities present at the same aggregation level in every domain.
    mean = {metric: float(np.mean([per_dataset[name][metric] for name in targets]))
            for metric in ('auc', 'acc', 'eer', 'ap', 'video_auc', 'sequence_auc')
            if all(metric in per_dataset[name] for name in targets)}
    mean['dataset_dict'] = scores
    return mean


def get_test_metrics(y_pred, y_true, img_names, group_ids=None, group_labels=None, dataset_name=None):
    y_pred = y_pred.squeeze()
    # For UCF, where labels for different manipulations are not consistent.
    y_true[y_true >= 1] = 1
    # auc
    fpr, tpr, thresholds = metrics.roc_curve(y_true, y_pred, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    # eer
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
    # ap
    ap = metrics.average_precision_score(y_true, y_pred)
    # acc
    prediction_class = (y_pred > 0.5).astype(int)
    correct = (prediction_class == np.clip(y_true, a_min=0, a_max=1)).sum().item()
    acc = correct / len(prediction_class)
    if group_ids is None and not isinstance(img_names[0], list):
        # Backwards-compatible grouping for callers that only supply image paths.
        group_ids = [name.replace(chr(92), '/').split('/')[-2] for name in img_names]
    if group_ids is None:
        v_auc = auc
    else:
        if len(group_ids) != len(y_true):
            raise ValueError("Each prediction needs one evaluation group.")
        grouped = {}
        for group, score, truth in zip(group_ids, y_pred, y_true):
            values = grouped.setdefault(group, [0.0, 0, 0])
            values[0] += float(score)
            values[1] += int(truth)
            values[2] += 1
        scores = [total / count for total, _, count in grouped.values()]
        truths = [group_labels[group] if group_labels is not None else int(total / count)
                  for group, (_, total, count) in grouped.items()]
        fpr, tpr, _ = metrics.roc_curve(truths, scores)
        v_auc = metrics.auc(fpr, tpr)

    group_metric = 'sequence_auc' if dataset_name == 'WildDeepfake' else 'video_auc'
    return {'acc': acc, 'auc': auc, 'eer': eer, 'ap': ap, 'pred': y_pred, group_metric: v_auc, 'label': y_true}

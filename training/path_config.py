"""Resolve the repository, experiment assets and output locations on the current host."""
import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def data_path(value):
    root = project_path(os.environ.get("DEEPFAKE_DATA_ROOT") or "datasets")
    return root / Path(value).expanduser()


def _read_yaml(path):
    with project_path(path).open(encoding="utf-8") as source:
        return yaml.safe_load(source)


def dataset_index_dir(configured=None):
    """Resolve the JSON directory independently of the RGB or LMDB storage backend."""
    folder = os.environ.get("DEEPFAKE_INDEX_ROOT") or configured
    if folder is None:
        folder = _read_yaml("preprocessing/config.yaml")["rearrange"]["output_file_path"]["default"]
    return data_path(folder).resolve()


def pretrained_path(value):
    root = project_path(os.environ.get("DEEPFAKE_PRETRAINED_ROOT") or "training/pretrained")
    return root / Path(value).expanduser()


def _phase_configs(detector_path):
    detector = _read_yaml(detector_path)
    train = _read_yaml("training/config/train_config.yaml")
    test = _read_yaml("training/config/test_config.yaml")
    if "label_dict" in detector:
        train["label_dict"] = detector["label_dict"]
    if detector.get("model_name") == "ucf":
        # UCF 的类别来自方法标签。选取的数据目录数量不决定分类头宽度。
        if detector.get("label_dict"):
            detector["num_specific_classes"] = max(detector["label_dict"].values()) + 1
        if train.get("train_dataset") == ["FaceForensics++"] and detector.get("train_dataset"):
            train["train_dataset"] = list(detector["train_dataset"])
    test["train_dataset"] = list(train.get("train_dataset", detector.get("train_dataset", [])))
    # Legacy YAMLs may specify an index path in just one phase. Both readers use it.
    train_dir, test_dir = train.get("dataset_json_folder"), test.get("dataset_json_folder")
    if train_dir and test_dir and dataset_index_dir(train_dir) != dataset_index_dir(test_dir):
        raise ValueError("Conflicting dataset_json_folder settings in train_config.yaml and test_config.yaml. "
                         "Set DEEPFAKE_INDEX_ROOT or make the two paths agree.")
    index_dir = dataset_index_dir(train_dir or test_dir or detector.get("dataset_json_folder"))
    # 公共配置中的同名键覆盖检测器配置，训练和测试使用各自的标签映射。
    return {
        "train": _resolve_paths({**detector, **train}, index_dir),
        "test": _resolve_paths({**deepcopy(detector), **test}, index_dir),
    }


def _resolve_paths(config, index_dir):
    for name in ("rgb_dir", "lmdb_dir"):
        config[name] = str(data_path(config[name]))
    config["dataset_json_folder"] = str(index_dir)
    output_root = project_path(os.environ.get("DEEPFAKE_OUTPUT_ROOT") or ".")
    if "log_dir" in config:
        config["log_dir"] = str(output_root / Path(config["log_dir"]).expanduser())

    # Only local weight paths use the asset root. Model identifiers and URLs retain their meaning.
    for key in ("pretrained", "explicit_extractor_pretrained"):
        weight = config.get(key)
        if isinstance(weight, str):
            path = Path(weight).expanduser()
            if path.parts[:2] == ("training", "pretrained"):
                config[key] = str(pretrained_path(Path(*path.parts[2:])))
            elif weight.startswith(("./", "../", "~")):
                config[key] = str(project_path(path))
    return config


def dataset_name(name):
    return "WildDeepfake" if name == "WDF" else name


def _select_test_datasets(config, override):
    names = config["test_dataset"] if override is None else override
    targets = [dataset_name(name) for name in names]
    if not targets or len(targets) != len(set(targets)):
        raise ValueError("Select a nonempty list of distinct test datasets.")
    config["test_dataset"] = targets
    if "rgb_test_datasets" in config:
        config["rgb_test_datasets"] = [dataset_name(name) for name in config["rgb_test_datasets"]]
    return targets


def load_training_configs(detector_path, test_datasets=None, *, train_datasets=None):
    """Use the same selected datasets in the test loaders and the checkpoint score."""
    configs = _phase_configs(detector_path)
    train, test = configs['train'], configs['test']
    targets = _select_test_datasets(test, test_datasets)
    if train_datasets is not None:
        train['train_dataset'] = list(train_datasets)
        test['train_dataset'] = list(train_datasets)
    overlap = set(train['train_dataset']).intersection(targets)
    # An explicit test list may include the held-out test split of a training corpus.
    if test_datasets is None and overlap:
        raise ValueError(f"Training and test domains overlap in the default protocol: {', '.join(sorted(overlap))}. "
                         "Pass --test_dataset to select the intended test splits.")
    train['test_dataset'] = list(targets)
    return train, test


def load_config(detector_path, phase, *, test_datasets=None):
    """Return effective settings, including the shared target list when inspecting training."""
    if phase == 'train':
        train, _ = load_training_configs(detector_path, test_datasets)
        return train
    config = _phase_configs(detector_path)[phase]
    _select_test_datasets(config, test_datasets)
    return config


def frame_name(value):
    """Read both the distributed Windows index and portable POSIX index paths."""
    name = os.fspath(value).replace("\\", "/")
    for prefix in ("./datasets/rgb/", "./datasets/", "./"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def lmdb_key(value):
    return frame_name(value).replace("/", "\\").encode("utf-8")


def read_lmdb_value(transaction, value):
    # Released databases use backslashes. Older POSIX conversions used mixed or forward slashes.
    name = frame_name(value)
    for key in dict.fromkeys((lmdb_key(name), name.encode("utf-8"), name.replace("/", "\\", 1).encode("utf-8"))):
        data = transaction.get(key)
        if data is not None:
            return data
    return None


@lru_cache(maxsize=None)
def _open_lmdb(pid, path):
    import lmdb
    return lmdb.open(path, create=False, subdir=True, readonly=True, lock=False)


def dataset_lmdb(path):
    """Share each read-only database inside a worker and keep handles out of pickled datasets."""
    return _open_lmdb(os.getpid(), os.path.realpath(path))

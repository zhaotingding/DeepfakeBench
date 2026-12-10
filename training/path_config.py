"""Resolve the repository, experiment assets and output locations on the current host."""
import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def data_path(value):
    root = project_path(os.environ.get("DEEPFAKE_DATA_ROOT") or "datasets")
    return root / Path(value).expanduser()


def pretrained_path(value):
    root = project_path(os.environ.get("DEEPFAKE_PRETRAINED_ROOT") or "training/pretrained")
    return root / Path(value).expanduser()


def load_config(detector_path, phase):
    """Load detector settings followed by the shared train or test configuration."""
    with project_path(detector_path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    with (PROJECT_ROOT / "training" / "config" / (phase + "_config.yaml")).open(encoding="utf-8") as source:
        common = yaml.safe_load(source)
    if phase == "train" and "label_dict" in config:
        common["label_dict"] = config["label_dict"]
    # 存在，则 config 中该键的值会被 公共配置 中对应的值替换。不存在，则会将该键值对添加到 config 中。
    config.update(common)

    for name in ("rgb_dir", "lmdb_dir", "dataset_json_folder"):
        config[name] = str(data_path(config[name]))
    output_root = project_path(os.environ.get("DEEPFAKE_OUTPUT_ROOT") or ".")
    if "log_dir" in config:
        config["log_dir"] = str(output_root / Path(config["log_dir"]).expanduser())

    # Only local weight paths use the asset root. Model identifiers and URLs retain their meaning.
    weight = config.get("pretrained")
    if isinstance(weight, str):
        path = Path(weight).expanduser()
        if path.parts[:2] == ("training", "pretrained"):
            config["pretrained"] = str(pretrained_path(Path(*path.parts[2:])))
        elif weight.startswith(("./", "../", "~")):
            config["pretrained"] = str(project_path(path))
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

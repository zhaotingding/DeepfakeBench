'''
# author: Zhiyuan Yan
# email: zhiyuanyan@link.cuhk.edu.cn
# date: 2023-03-30

The code is specifically designed for generating nearest sample pairs for Face X-ray. 
Build the auxiliary cache from the declared FF++ training split.
'''

import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from path_config import data_path, dataset_lmdb, frame_name, load_config, read_lmdb_value


def _cache_dir(config):
    return data_path("auxiliary/FaceForensics++") / config["compression"] / "train"


def _training_keys(config):
    index = Path(config["dataset_json_folder"]) / "FaceForensics++.json"
    with index.open(encoding="utf-8") as source:
        videos = json.load(source)["FaceForensics++"]["FF-real"]["train"][config["compression"]]
    return [frame.replace("frames", "landmarks").replace(".png", ".npy")
            for video in videos.values() for frame in video["frames"]]


def load_training_landmarks(config):
    folder = _cache_dir(config)
    with (folder / "landmark_dict.pkl").open("rb") as source:
        landmarks = pickle.load(source)
    with (folder / "nearest_face_info.pkl").open("rb") as source:
        nearest = pickle.load(source)
    allowed = set(_training_keys(config))
    if not landmarks or set(landmarks) != set(nearest) or not set(landmarks) <= allowed:
        raise ValueError("Face blending assets must contain only FF++ training frames.")
    if any(not candidates or any(key not in landmarks for key in candidates) for candidates in nearest.values()):
        raise ValueError("A face blending neighbor is outside the training cache.")
    return nearest, landmarks


def get_landmark_dict(dataset_folder, config=None):
    if config is None:
        config = load_config("training/config/detector/facexray.yaml", "train")
    config = dict(config, dataset_json_folder=dataset_folder)
    keys = _training_keys(config)
    if not config["lmdb"]:
        return {key: np.load(Path(config["rgb_dir"]) / frame_name(key)).astype(np.float32) for key in keys}
    env = dataset_lmdb(os.path.join(config["lmdb_dir"], "FaceForensics++_lmdb"))
    with env.begin() as txn:
        landmarks = {}
        for key in tqdm(keys):
            value = read_lmdb_value(txn, key)
            if value is None:
                raise FileNotFoundError(key)
            landmarks[key] = np.frombuffer(value, dtype=np.uint32).reshape(81, 2).astype(np.float32)
    return landmarks


def get_nearest_faces_fixed_pair(landmark_info, num_neighbors):
    '''
    Using KDTree to find the nearest faces for each image (Much faster!!)
    '''
    random.seed(1024)  # Fix the random seed for reproducibility

    # Check if the dictionary has already been created

    landmarks_array = np.array([lmk.flatten() for lmk in landmark_info.values()])
    landmark_ids = list(landmark_info.keys())

    # Build a KDTree using the flattened landmarks
    tree = KDTree(landmarks_array)

    nearest_faces = {}
    for idx, this_lmk in tqdm(enumerate(landmarks_array), total=len(landmarks_array)):
        # Query the KDTree for the nearest neighbors (excluding itself)
        dists, indices = tree.query(this_lmk, k=num_neighbors + 1)
        # Randomly pick one from the nearest N neighbors (excluding itself)
        picked_idx = random.choice(indices[1:])
        nearest_faces[landmark_ids[idx]] = landmark_ids[picked_idx]

    # Save the dictionary to a pickle file

    return nearest_faces


def get_nearest_faces(landmark_info, num_neighbors):
    '''
    Using KDTree to find the nearest faces for each image (Much faster!!)
    '''
    random.seed(1024)  # Fix the random seed for reproducibility

    # Check if the dictionary has already been created

    landmarks_array = np.array([lmk.flatten() for lmk in landmark_info.values()])
    landmark_ids = list(landmark_info.keys())

    # Build a KDTree using the flattened landmarks
    tree = KDTree(landmarks_array)

    nearest_faces = {}
    for idx, this_lmk in tqdm(enumerate(landmarks_array), total=len(landmarks_array)):
        # Query the KDTree for the nearest neighbors (excluding itself)
        dists, indices = tree.query(this_lmk, k=num_neighbors + 1)
        # Store the nearest N neighbors (excluding itself)
        nearest_faces[landmark_ids[idx]] = [landmark_ids[i] for i in indices[1:]]

    # Save the dictionary to a pickle file

    return nearest_faces

# Load the landmark dictionary and obtain the landmark dict

if __name__ == "__main__":
    config = load_config("training/config/detector/facexray.yaml", "train")
    landmarks = get_landmark_dict(config["dataset_json_folder"], config)
    neighbors = get_nearest_faces(landmarks, 100)
    destination = _cache_dir(config)
    destination.mkdir(parents=True, exist_ok=True)
    for name, records in (("landmark_dict.pkl", landmarks), ("nearest_face_info.pkl", neighbors)):
        with (destination / name).open("wb") as out:
            pickle.dump(records, out)

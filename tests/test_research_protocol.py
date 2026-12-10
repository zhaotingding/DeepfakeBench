import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from training.path_config import load_config, load_training_configs


SCRIPT = Path(__file__).resolve().parents[1] / "preprocessing" / "rearrange.py"


def run_rearrange(root, *args, check=True, index_dir=None):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=root,
                          env=dict(os.environ, DEEPFAKE_DATA_ROOT=str(root), PYTHONUTF8="1",
                                   DEEPFAKE_INDEX_ROOT=str(index_dir or root / "config" / "dataset_json")),
                          capture_output=True, text=True, encoding="utf-8", check=check)


class ResearchDataProtocolTests(unittest.TestCase):
    def test_shared_configs_override_detector_dataset_lists(self):
        detector = "training/config/detector/xception.yaml"
        train, test = load_training_configs(detector)
        targets = ["Celeb-DF-v2", "DFDC", "FFIW10K", "WildDeepfake"]
        self.assertEqual(train["train_dataset"], ["FaceForensics++"])
        self.assertNotIn("val_dataset", train)
        self.assertTrue(train["save_avg"])
        self.assertFalse(train["SWA"])
        self.assertEqual(train["metric_scoring"], "auc")
        self.assertEqual(train["test_dataset"], targets)
        self.assertEqual(load_config(detector, "train")["test_dataset"], targets)
        self.assertEqual(test, load_config(detector, "test"))
        self.assertEqual(test["test_dataset"], targets)
        self.assertEqual(set(test["rgb_test_datasets"]), {"FFIW10K", "WildDeepfake"})
        self.assertEqual(test["label_dict"]["FFIW_fake"], 1)
        self.assertEqual(test["label_dict"]["WDF_real"], 0)
        with self.assertRaisesRegex(ValueError, "Training and test domains overlap"):
            load_training_configs(detector, train_datasets=["Celeb-DF-v2"])

    def test_ucf_training_and_inference_use_the_same_specific_head(self):
        detector = "training/config/detector/ucf.yaml"
        methods = ["FF-F2F", "FF-DF", "FF-FS", "FF-NT"]
        train, during = load_training_configs(detector)
        standalone = load_config(detector, "test")
        for cfg in (train, during, standalone):
            self.assertEqual(cfg["train_dataset"], methods)
            self.assertEqual(cfg["num_specific_classes"], 5)
        self.assertEqual(train["label_dict"]["FF-NT"], 4)
        self.assertEqual(standalone["label_dict"]["FF-NT"], 1)
        custom, during = load_training_configs(detector, ["DFDC"], train_datasets=["FF-NT"])
        self.assertEqual(custom["num_specific_classes"], standalone["num_specific_classes"])
        self.assertEqual(custom["train_dataset"], during["train_dataset"])

    def test_explicit_extractor_uses_external_weights_from_either_phase(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, DEEPFAKE_PRETRAINED_ROOT=tmp):
            for phase in ("train", "test"):
                cfg = load_config("training/config/detector/iid.yaml", phase)
                self.assertEqual(Path(cfg["explicit_extractor_pretrained"]), Path(tmp) / "backbone.pth")

    def test_aliases_and_duplicates_are_checked_before_either_loader(self):
        detector = "training/config/detector/xception.yaml"
        for names in ([], ["DFDC", "DFDC"], ["WildDeepfake", "WDF"]):
            with self.subTest(names=names):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    load_training_configs(detector, names)
                with self.assertRaisesRegex(ValueError, "distinct"):
                    load_config(detector, "test", test_datasets=names)
        train, during = load_training_configs(detector, ["WDF", "FFIW10K"])
        for cfg in (train, during, load_config(detector, "test", test_datasets=["WDF", "FFIW10K"])):
            self.assertEqual(cfg["test_dataset"], ["WildDeepfake", "FFIW10K"])
        self.assertIn("WildDeepfake", during["rgb_test_datasets"])

    @unittest.skipUnless(find_spec("lmdb") and find_spec("torch"), "requires the full Research runtime")
    def test_lmdb_required_frame_and_optional_mask_and_landmarks(self):
        import cv2
        import lmdb
        import numpy as np
        from unittest.mock import patch
        with patch.object(sys, "path", [str(SCRIPT.parents[1] / "training"), *sys.path]):
            from dataset import DeepfakeAbstractBaseDataset, FFBlendDataset
        with tempfile.TemporaryDirectory() as tmp, lmdb.open(tmp, map_size=1 << 20) as db:
            mask = cv2.imencode(".png", np.full((4, 4), 255, dtype=np.uint8))[1]
            with db.begin(write=True) as txn:
                txn.put(b"mask.png", mask.tobytes())
            for cls in (DeepfakeAbstractBaseDataset, FFBlendDataset):
                ds = cls.__new__(cls)
                ds.config = {"resolution": 8}
                ds.lmdb = True
                with self.subTest(dataset=cls.__name__), patch.object(cls, "env", property(lambda _: db)):
                    with self.assertRaisesRegex(FileNotFoundError, "missing.png"):
                        ds.load_rgb("missing.png")
                    for key, expected in (("missing.png", 0), ("mask.png", 1)):
                        value = ds.load_mask(key)
                        self.assertEqual(value.shape, (8, 8, 1))
                        self.assertEqual(value.dtype, np.float32)
                        self.assertTrue((value == expected).all())
                    points = ds.load_landmark("missing.npy")
                    self.assertEqual(points.shape, (81, 2))
                    self.assertTrue((points == 0).all())

    @unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "requires the full Research runtime")
    def test_lsda_pairs_from_the_selected_index_without_raw_rgb_split(self):
        from unittest.mock import patch
        with patch.object(sys, "path", [str(SCRIPT.parents[1] / "training"), *sys.path]):
            from dataset.lsda_dataset import LSDADataset, CustomSampler
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, DEEPFAKE_DATA_ROOT=tmp, DEEPFAKE_INDEX_ROOT=tmp):
                cfg = load_config("training/config/detector/lsda.yaml", "train")
            cfg["frame_num"] = {"train": 2, "test": 2}
            cfg["compression"] = "c40"
            index = {}
            for label in LSDADataset.transfer_dict.values():
                names = ["001", "002"] if label == "FF-real" else ["001_002", "002_001"]
                videos = {name: {"frames": [f"{label}/{name}/0.png"], "label": label} for name in names}
                index[label] = {"train": {"c40": videos}}
            (root / "FaceForensics++.json").write_text(json.dumps({"FaceForensics++": index}))
            ds = LSDADataset(cfg, mode="train")
            self.assertEqual((ds.num_groups, ds.videos_per_group, len(ds)), (2, 5, 20))
            sampler = CustomSampler(ds.num_groups, 2, ds.videos_per_group, batch_size=10)
            self.assertEqual(len(list(sampler)), 10)
            self.assertTrue(all(0 <= i < len(ds) for i in sampler))
            with patch.object(ds, "load_rgb", side_effect=lambda path: path):
                self.assertEqual(ds.load_image("Deepfakes/001_002", 1), "FF-DF/001_002/0.png")

    def test_explicit_test_list_drives_both_loaders_and_model_selection(self):
        detector = "training/config/detector/xception.yaml"
        for targets in (["DFDC"], ["WildDeepfake", "Celeb-DF-v2"], ["FaceForensics++"]):
            with self.subTest(targets=targets):
                train, test = load_training_configs(detector, targets)
                self.assertEqual(train["test_dataset"], targets)
                self.assertEqual(test["test_dataset"], targets)
        for invalid in ([], ["DFDC", "DFDC"]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "distinct"):
                load_training_configs(detector, invalid)

    def test_index_directory_is_shared_across_training_testing_and_rearrangement(self):
        from unittest.mock import patch

        detector = "training/config/detector/xception.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for label in ("real_test", "fake_test"):
                frame = root / "rgb" / "WildDeepfake" / label / "seq" / "0.png"
                frame.parent.mkdir(parents=True)
                frame.touch()
            # A versioned index directory can be selected once for all three entry points.
            with patch.dict(os.environ, DEEPFAKE_DATA_ROOT=str(root), DEEPFAKE_INDEX_ROOT="indexes/v3"):
                run_rearrange(root, "WDF", index_dir="indexes/v3")
                train, during_training = load_training_configs(detector, ["DFDC"])
                standalone = load_config(detector, "test")
                chosen = root / "indexes" / "v3"
                self.assertTrue((chosen / "WildDeepfake.json").is_file())
                for config in (train, during_training, standalone):
                    self.assertTrue(config["lmdb"])
                    self.assertEqual(Path(config["dataset_json_folder"]), chosen)

    def test_legacy_phase_index_override_is_shared_or_reports_a_conflict(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            configs = repo / "training" / "config"
            configs.mkdir(parents=True)
            (repo / "detector.yaml").write_text("rgb_dir: rgb\nlmdb_dir: lmdb\n"
                                                "train_dataset: [FaceForensics++]\ntest_dataset: [DFDC]\n")
            (configs / "train_config.yaml").write_text("dataset_json_folder: indexes/v3\n")
            testing = configs / "test_config.yaml"
            testing.write_text("{}")
            with (patch("training.path_config.PROJECT_ROOT", repo),
                  patch.dict(os.environ, DEEPFAKE_DATA_ROOT=tmp, DEEPFAKE_INDEX_ROOT="")):
                for phase in ("train", "test"):
                    self.assertEqual(Path(load_config("detector.yaml", phase)["dataset_json_folder"]),
                                     repo / "indexes" / "v3")
                testing.write_text("dataset_json_folder: indexes/old\n")
                for phase in ("train", "test"):
                    with self.assertRaisesRegex(ValueError, "Conflicting dataset_json_folder"):
                        load_config("detector.yaml", phase)
                with patch.dict(os.environ, DEEPFAKE_INDEX_ROOT=str(repo / "matching-indexes")):
                    for phase in ("train", "test"):
                        self.assertEqual(Path(load_config("detector.yaml", phase)["dataset_json_folder"]),
                                         repo / "matching-indexes")

    @unittest.skipUnless(find_spec("sklearn"), "requires evaluation metrics")
    def test_selected_auc_and_wild_sequence_or_ffiw_video_scores(self):
        import numpy as np
        from training.metrics.utils import average_test_metrics, get_test_metrics

        groups = ["real", "real", "forged", "forged"]
        truths = {"real": 0, "forged": 1}

        def score(name, scores, labels):
            return get_test_metrics(np.array(scores), np.array(labels), groups, group_ids=groups,
                                    group_labels=truths, dataset_name=name)

        wild = score("WildDeepfake", [.2, .8, .4, .8], [0, 0, 1, 1])
        # The forged video contains both a real and a fake face.
        ffiw = score("FFIW10K", [.4, .4, .8, .3], [0, 0, 0, 1])
        self.assertEqual((wild["auc"], wild["sequence_auc"]), (.625, 1.0))
        self.assertEqual((ffiw["auc"], ffiw["video_auc"]), (0.0, 1.0))
        results = {"WildDeepfake": wild, "FFIW10K": ffiw}
        for names, expected in [(["WildDeepfake"], .625), (["FFIW10K", "WildDeepfake"], .3125)]:
            train, _ = load_training_configs("training/config/detector/xception.yaml", names)
            selected = {name: results[name] for name in names}
            avg = average_test_metrics(selected, train["test_dataset"], "auc")
            self.assertEqual(avg["auc"], expected)
            self.assertEqual(list(avg["dataset_dict"]), names)

    @unittest.skipUnless(find_spec("torch") and find_spec("sklearn"), "requires the full Research runtime")
    def test_checkpoint_is_the_model_with_the_best_simultaneous_four_domain_mean(self):
        import logging
        import pickle
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np
        import torch
        with patch.object(sys, "path", [str(SCRIPT.parents[1] / "training"), *sys.path]):
            from trainer.trainer import Trainer
            from metrics.utils import average_test_metrics

        train, test = load_training_configs("training/config/detector/xception.yaml")
        targets = test["test_dataset"]
        # Different corpus sizes expose pooled-sample averaging. The final two candidates tie.
        aucs = [(1, 1, .5, .5), (.5, .5, 1, .5), (1, .5, 1, 1), (.5, 1, 1, 1)]
        sample_scores = {1: [.1, .2, .8, .9], .5: [.1, .9, .2, .8]}
        loads = {}
        for domain, name in enumerate(targets):
            copies = domain + 1
            labels = np.array([0, 0, 1, 1] * copies)
            groups = [str(i) for i in range(len(labels))]
            dataset = SimpleNamespace(data_dict={"image": groups, "group": groups},
                                      group_labels=dict(zip(groups, labels)))
            loads[name] = SimpleNamespace(dataset=dataset, name=name, labels=labels, copies=copies)

        with tempfile.TemporaryDirectory() as tmp, patch("trainer.trainer.device", torch.device("cpu")):
            train.update(log_dir=tmp, ddp=False, save_ckpt=True)
            model = torch.nn.Linear(1, 1, bias=False)
            trainer = Trainer(train, model, object(), None, logging.getLogger(__name__), time_now="test")

            def controlled_predictions(loader, *, collect_features=True):
                self.assertFalse(collect_features)
                candidate = int(model.weight.item())
                auc = aucs[candidate][targets.index(loader.name)]
                return {}, np.array(sample_scores[auc] * loader.copies), loader.labels.copy(), None

            def check_winners(current_trainer, selected_loaders, winners):
                weights = Path(current_trainer.log_dir) / "test" / "avg" / "ckpt_best.pth"
                with (patch.object(current_trainer, "test_one_dataset", side_effect=controlled_predictions),
                      patch.object(current_trainer, "get_writer", return_value=Mock())):
                    for candidate, expected in enumerate(winners):
                        with torch.no_grad():
                            model.weight.fill_(candidate)
                        current_trainer.test_epoch(candidate, 0, selected_loaders, candidate * 10)
                        saved = torch.load(weights, map_location="cpu", weights_only=True)
                        self.assertEqual(saved["weight"].item(), expected)
                return weights

            run = Path(trainer.log_dir) / "test"
            weights = check_winners(trainer, loads, [0, 0, 2, 2])
            with (patch.object(trainer, "test_one_dataset", side_effect=controlled_predictions),
                  patch.object(trainer, "get_writer", return_value=Mock())):
                with self.assertRaisesRegex(ValueError, "Incomplete test average"):
                    trainer.test_epoch(4, 0, {k: v for k, v in loads.items() if k != "DFDC"}, 40)
                self.assertEqual(torch.load(weights, weights_only=True)["weight"].item(), 2)
            with (run / "avg" / "metric_dict_best.pickle").open("rb") as source:
                best = pickle.load(source)
            self.assertEqual(best["dataset_dict"], dict(zip(targets, aucs[2])))
            self.assertEqual((best["auc"], best["epoch"], best["step"]), (.875, 2, 20))
            self.assertNotIn("video_auc", best)
            self.assertNotIn("sequence_auc", best)
            self.assertEqual(list(run.rglob("ckpt_best.pth")), [weights])

            def interrupted_save(_, path):
                Path(path).write_bytes(b"incomplete")
                raise OSError("interrupted save")

            with patch.object(torch, "save", side_effect=interrupted_save), self.assertRaises(OSError):
                trainer.save_ckpt("test", "avg")
            self.assertEqual(torch.load(weights, weights_only=True)["weight"].item(), 2)
            with (run / "WildDeepfake" / "metric_dict_best.pickle").open("rb") as source:
                wdf = pickle.load(source)
            self.assertIn("sequence_auc", wdf)
            self.assertNotIn("video_auc", wdf)
            bad = {name: {"auc": np.nan if name == "DFDC" else .5} for name in targets}
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                average_test_metrics(bad, targets, "auc")

            for names, winners in [(["DFDC"], [0, 0, 0, 0]), (["DFDC", "FFIW10K"], [0, 0, 0, 3])]:
                with self.subTest(selected=names):
                    config, _ = load_training_configs("training/config/detector/xception.yaml", names)
                    config.update(log_dir=tmp, ddp=False, save_ckpt=True)
                    selected_trainer = Trainer(config, model, object(), None, logging.getLogger(__name__),
                                               time_now=f"subset-{len(names)}")
                    weights = check_winners(selected_trainer, {name: loads[name] for name in names}, winners)
                    with weights.with_name("metric_dict_best.pickle").open("rb") as source:
                        record = pickle.load(source)
                    expected = {name: aucs[winners[-1]][targets.index(name)] for name in names}
                    self.assertEqual(record["dataset_dict"], expected)
                    self.assertEqual(record["auc"], sum(expected.values()) / len(expected))

    @unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "requires the full Research runtime")
    def test_target_crop_without_mask_supports_the_lrl_test_loader(self):
        from unittest.mock import patch
        from PIL import Image

        with patch.object(sys, "path", [str(SCRIPT.parents[1] / "training"), *sys.path]):
            from dataset import prepare_testing_data
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, DEEPFAKE_DATA_ROOT=tmp, DEEPFAKE_INDEX_ROOT=str(Path(tmp) / "config" / "dataset_json")
        ):
            root = Path(tmp)
            for label in ("real", "fake"):
                folder = root / "rgb" / "WildDeepfake" / (label + "_test") / "seq"
                folder.mkdir(parents=True)
                Image.new("RGB", (16, 16), (150, 90, 20)).save(folder / "000.png")
            run_rearrange(root, "WildDeepfake")
            _, config = load_training_configs("training/config/detector/lrl.yaml")
            config.update(test_dataset=["WildDeepfake"], workers=0, test_batchSize=2)
            loader = prepare_testing_data(config)["WildDeepfake"]
            self.assertEqual(loader.dataset.split, "test")
            self.assertFalse(loader.dataset.lmdb)
            batch = next(iter(loader))
            self.assertEqual(batch["idct"].shape[:2], (2, 1))
            self.assertEqual(batch["mask"].shape[:2], (2, 1))
            self.assertEqual(batch["mask"].count_nonzero().item(), 0)

    def test_default_config_still_builds_ffpp_and_its_subsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ff = root / "rgb" / "FaceForensics++"
            for folder in ("original_sequences/youtube/c23/frames/001", "original_sequences/actors/c23/frames/actor",
                           "manipulated_sequences/Deepfakes/c23/frames/001_002",
                           "manipulated_sequences/DeepFakeDetection/c23/frames/actor_fake",
                           "manipulated_sequences/FaceShifter/c23/frames/001_002"):
                directory = ff / folder
                directory.mkdir(parents=True)
                (directory / "000.png").touch()
            for split in ("train", "val", "test"):
                (ff / (split + ".json")).write_text(json.dumps([["001", "002"]] if split == "train" else []))
            run_rearrange(root)
            output = root / "config" / "dataset_json"
            data = json.loads((output / "FaceForensics++.json").read_text(encoding="utf-8"))["FaceForensics++"]
            subset = json.loads((output / "FF-DF.json").read_text(encoding="utf-8"))["FF-DF"]
            self.assertEqual(subset["FF-DF"], data["FF-DF"])
            self.assertEqual(data["FF-real"]["train"]["c23"]["001"]["frames"],
                             ["FaceForensics++/original_sequences/youtube/c23/frames/001/000.png"])

    @unittest.skipUnless(find_spec("cv2"), "DeeperForensics validates images with OpenCV")
    def test_deeperforensics_checks_images_under_the_configured_rgb_root(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "rgb" / "DeeperForensics-1.0"
            splits = data / "lists" / "splits"
            splits.mkdir(parents=True)
            for name in ("train", "val", "test"):
                (splits / (name + ".txt")).write_text("fake0.mp4\n" if name == "test" else "")
            png = cv2.imencode(".png", np.zeros((1, 1, 3), dtype=np.uint8))[1].tobytes()
            for path in ("manipulated_videos/end_to_end/frames/fake0", "source_videos/actor/frames/real0"):
                frames = data / path
                frames.mkdir(parents=True)
                (frames / "000.png").write_bytes(b"broken")
                (frames / "001.png").write_bytes(b"broken")
                (frames / "002.png").write_bytes(png)
            run_rearrange(root, "DeeperForensics-1.0")
            output = root / "config" / "dataset_json" / "DeeperForensics-1.0.json"
            index = json.loads(output.read_text(encoding="utf-8"))["DeeperForensics-1.0"]
            self.assertEqual(index["DF_fake"]["test"]["fake0"]["frames"],
                             ["DeeperForensics-1.0/manipulated_videos/end_to_end/frames/fake0/002.png"])
            self.assertEqual(index["DF_real"]["test"]["real0"]["frames"],
                             ["DeeperForensics-1.0/source_videos/actor/frames/real0/002.png"])

    def test_wilddeepfake_only_indexes_test_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in ("real_test", "fake test", "real_train", "fake_train"):
                folder = root / "rgb" / "WildDeepfake" / group / "shard0" / "seq"
                folder.mkdir(parents=True)
                for name in ("10.png", "2.png"):
                    (folder / name).touch()
            run_rearrange(root, "WDF")
            result = root / "config" / "dataset_json" / "WildDeepfake.json"
            labels = json.loads(result.read_text(encoding="utf-8"))["WildDeepfake"]
            self.assertEqual(set(labels), {"WDF_real", "WDF_fake"})
            frames = labels["WDF_real"]["test"]["shard0/seq"]["frames"]
            self.assertEqual(frames, ["WildDeepfake/real_test/shard0/seq/2.png",
                                      "WildDeepfake/real_test/shard0/seq/10.png"])

    def test_ffiw_preserves_face_and_video_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            crops = root / "rgb" / "FFIW10K"
            crops.mkdir(parents=True)
            manifest = root / "annotations.csv"
            fields = "split video_id video_label track_id face_label frame_index frame_path".split()
            with manifest.open("w", newline="", encoding="utf-8") as dest:
                writer = csv.writer(dest)
                writer.writerow(fields)
                for i, (video, video_label, track, face) in enumerate(
                        [("v0", 0, "p0", 0), ("v1", 1, "p0", 0), ("v1", 1, "p1", 1)]):
                    (crops / f"{i}.png").touch()
                    writer.writerow(["test", video, video_label, track, face, i, f"FFIW10K/{i}.png"])
                writer.writerow(["val", "unused", 1, "p0", 1, 0, "unused.png"])
            missing = run_rearrange(root, "FFIW10K", check=False)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("--manifest", missing.stderr)
            run_rearrange(root, "FFIW10K", "--manifest", manifest)
            result = root / "config" / "dataset_json" / "FFIW10K.json"
            saved = result.read_bytes()
            index = json.loads(saved)["FFIW10K"]
            real_faces = list(index["FFIW_real"]["test"].values())
            self.assertEqual(sorted((rec["video_id"], rec["video_label"]) for rec in real_faces),
                             [("v0", 0), ("v1", 1)])
            self.assertEqual(len(index["FFIW_fake"]["test"]), 1)
            manifest.write_text(manifest.read_text().replace("test,", "val,"), encoding="utf-8")
            invalid = run_rearrange(root, "FFIW10K", "--manifest", manifest, check=False)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("annotated real and fake", invalid.stderr)
            self.assertEqual(result.read_bytes(), saved)


if __name__ == "__main__":
    unittest.main()

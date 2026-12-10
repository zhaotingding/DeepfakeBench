"""CPU regressions for distributed evaluation, checkpoint portability and epoch scheduling."""
import logging
import os
import sys
import tempfile
import unittest
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

TRAINING = Path(__file__).resolve().parents[1] / "training"


def distributed_worker(rank, directory):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    sys.path.insert(0, str(TRAINING))
    from optimizor.SAM import SAM
    from train import prepare_run_logger
    from trainer.trainer import Trainer

    class Detector(torch.nn.Linear):
        def forward(self, values, inference=False):
            return {"prob": super().forward(values["image"]).flatten().sigmoid()}

        def get_losses(self, values, predictions):
            return {"overall": (predictions["prob"] - values["label"].float()).square().mean()}

        def get_train_metrics(self, values, predictions):
            return {"acc": 0.5}

    class Frames(torch.utils.data.Dataset):
        data_dict = {"image": ["v0/0", "v1/0"], "group": ["v0", "v1"]}
        group_labels = {"v0": 0, "v1": 1}

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {"image": torch.tensor([float(idx)]), "label": idx}

    root = Path(directory)
    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        cfg = dict(ddp=True, local_rank=rank, model_name="tiny", log_dir=directory,
                   train_dataset=["train"], test_dataset=["test"], optimizer={"type": "sam"},
                   SWA=False, save_ckpt=True, save_avg=True)
        with patch("train.datetime") as clock:
            clock.datetime.now.return_value.strftime.return_value = f"rank-{rank}"
            logger, stamp = prepare_run_logger(cfg)
        if stamp != "rank-0":
            raise AssertionError("Run timestamps diverged")
        logger.info("distributed configuration header")
        model = Detector(1, 1)
        optimizer = SAM(model.parameters(), torch.optim.SGD, rho=.05, lr=.01)
        # The production forward and gradient collectives run on CPU with Gloo.
        with patch.object(Trainer, "speed_up", lambda inst: setattr(inst, "model", DDP(inst.model))):
            trainer = Trainer(cfg, model, optimizer, None, logger, time_now=stamp)
        loader = torch.utils.data.DataLoader(Frames(), batch_size=2)
        with (patch.object(trainer, "get_writer", return_value=Mock()),
              patch("trainer.trainer.device", torch.device("cpu")),
              patch.object(torch.Tensor, "cuda", lambda tensor: tensor)):
            result = trainer.train_epoch(0, loader, {"test": loader} if rank == 0 else None)
        if (result is not None) != (rank == 0):
            raise AssertionError("Only rank zero should evaluate")
        weights = Path(trainer.log_dir) / "test" / "avg" / "ckpt_best.pth"
        trainer.load_ckpt(weights)
        holder = Trainer.__new__(Trainer)
        holder.model = Detector(1, 1)
        holder.logger = logger
        holder.load_ckpt(weights)
        torch.testing.assert_close(holder.model.weight, trainer.model.module.weight)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(find_spec("torch"), "requires the full Research runtime")
class TrainerRuntimeTests(unittest.TestCase):
    def test_two_rank_sam_evaluation_and_portable_checkpoint(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(distributed_worker, args=(tmp,), nprocs=2, join=True)
            logs = list(Path(tmp).rglob("training.log"))
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0].parent.name, "tiny_rank-0")
            self.assertEqual(logs[0].read_text(encoding="utf-8").count("distributed configuration header"), 1)

    def test_epoch_scheduler_advances_once_per_completed_epoch(self):
        import torch
        with patch.object(sys, "path", [str(TRAINING), *sys.path]):
            import train
            from trainer.trainer import Trainer

        detector = "training/config/detector/xception.yaml"
        cfg, evaluation = train.load_training_configs(detector, ["DFDC"])
        cfg.update(model_name="tiny", cuda=False, start_epoch=0, nEpochs=2, lr_scheduler="step",
                   lr_step=1, lr_gamma=.5, SWA=False, optimizer={"type": "sgd", "sgd": {
                       "lr": .1, "weight_decay": 0., "momentum": 0.}})
        registry = ModuleType("detectors")
        registry.DETECTOR = {"tiny": lambda _: torch.nn.Linear(1, 1)}
        rates = []

        def one_epoch(trainer, **kwargs):
            rates.append(trainer.optimizer.param_groups[0]["lr"])
            trainer.optimizer.step()

        args = train.parser.parse_args(["--detector_path", detector, "--test_dataset", "DFDC"])
        with tempfile.TemporaryDirectory() as tmp:
            cfg["log_dir"] = tmp
            with (patch.dict(sys.modules, {"detectors": registry}),
                  patch.object(train, "load_training_configs", return_value=(cfg, evaluation)),
                  patch.object(train, "prepare_training_data"), patch.object(train, "prepare_testing_data"),
                  patch.object(train, "prepare_run_logger", return_value=(logging.getLogger(__name__), "test")),
                  patch.object(torch.cuda, "set_device"), patch.object(Trainer, "speed_up"),
                  patch.object(Trainer, "train_epoch", one_epoch)):
                train.main(args)
        self.assertEqual(rates, [.1, .05, .025])
        cfg["lr_scheduler"] = "linear"
        opt = torch.optim.SGD(torch.nn.Linear(1, 1).parameters(), lr=.1)
        self.assertIsNotNone(train.choose_scheduler(cfg, opt))


if __name__ == "__main__":
    unittest.main()

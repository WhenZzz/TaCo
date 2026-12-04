"""Paper-facing TaCo trainer for limited-modality segmentation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import (
    ConfigurationManager,
    PlansManager,
)

from .taco_config import resolve_task_config
from .taco_modules import TaCoCriterion, TaCoStudentNetwork, freeze_as_teacher


DEFAULT_LAMBDA_EDGE = 0.25
DEFAULT_LAMBDA_HIER = 0.05
DEFAULT_LAMBDA_CALIB = 0.05
DEFAULT_CONFIDENCE_THRESHOLD = 0.60
DEFAULT_MARGIN_TOLERANCE = 0.05
DEFAULT_RESIDUAL_SCALE = 0.50
DEFAULT_GRAPH_DIM = 32
DEFAULT_FEATURE_INDICES = (-3, -2)


def _validate_channels(
    channels: Iterable[int],
    name: str,
    num_channels: int,
) -> Tuple[int, ...]:
    result = tuple(int(channel) for channel in channels)
    if not result:
        raise ValueError(f"{name} cannot be empty")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate channel indices: {result}")
    invalid = [channel for channel in result if channel < 0 or channel >= num_channels]
    if invalid:
        raise ValueError(
            f"{name} contains indices {invalid} outside an input with "
            f"{num_channels} channels"
        )
    return result


def _configured_channels(
    preferred_name: str,
    legacy_name: str,
    defaults: Iterable[int],
    num_channels: int,
) -> Tuple[int, ...]:
    value = os.environ.get(preferred_name, os.environ.get(legacy_name, ""))
    if value:
        try:
            channels = tuple(int(item.strip()) for item in value.split(",") if item.strip())
        except ValueError as error:
            raise ValueError(
                f"{preferred_name} must be a comma-separated list of integer indices"
            ) from error
    else:
        channels = tuple(defaults)
    return _validate_channels(channels, preferred_name, num_channels)


def get_student_channels(num_channels: int) -> Tuple[int, ...]:
    defaults = (1, 2, 3) if num_channels == 4 else (0,)
    return _configured_channels(
        "TACO_STUDENT_CHANNELS",
        "STUDENT_CHANNELS",
        defaults,
        num_channels,
    )


def get_teacher_channels(num_channels: int) -> Tuple[int, ...]:
    defaults = (0, 1) if num_channels == 3 else tuple(range(num_channels))
    return _configured_channels(
        "TACO_TEACHER_CHANNELS",
        "TEACHER_CHANNELS",
        defaults,
        num_channels,
    )


def _select_channels(x: torch.Tensor, channels: Iterable[int]) -> torch.Tensor:
    channels = tuple(int(channel) for channel in channels)
    if channels == tuple(range(x.shape[1])):
        return x
    index = torch.as_tensor(channels, dtype=torch.long, device=x.device)
    return x.index_select(1, index)


class nnUNetTrainerTaCo(nnUNetTrainer):
    """Selective evidence transfer over target-confuser relations.

    The full-modality teacher is frozen and used only by ``train_step``. The
    deployable student consumes the configured limited modalities during
    training, validation, and inference.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.task_config = resolve_task_config(
            dataset_json,
            has_regions=self.label_manager.has_regions,
            num_heads=self.label_manager.num_segmentation_heads,
        )
        self.num_epochs = 1000 if self.task_config.name == "brats_regions" else 200
        self.lambda_edge = DEFAULT_LAMBDA_EDGE
        self.lambda_hier = DEFAULT_LAMBDA_HIER
        self.lambda_calib = DEFAULT_LAMBDA_CALIB
        self.teacher_network: nn.Module | None = None
        self.teacher_checkpoint_path: str | None = None
        self.taco_criterion: TaCoCriterion | None = None

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        student_channels = get_student_channels(num_input_channels)
        base = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            input_channels=len(student_channels),
            output_channels=num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        feature_channels = tuple(int(value) for value in base.encoder.output_channels)
        feature_indices = []
        for raw_index in DEFAULT_FEATURE_INDICES:
            index = raw_index if raw_index >= 0 else len(feature_channels) + raw_index
            if index < 0 or index >= len(feature_channels):
                raise ValueError(
                    f"TaCo feature index {raw_index} is invalid for "
                    f"{len(feature_channels)} encoder levels"
                )
            if index not in feature_indices:
                feature_indices.append(index)

        return TaCoStudentNetwork(
            encoder=base.encoder,
            decoder=base.decoder,
            feature_channels=feature_channels,
            student_channels=student_channels,
            num_heads=num_output_channels,
            spatial_dims=len(configuration_manager.patch_size),
            feature_indices=tuple(feature_indices),
            graph_dim=DEFAULT_GRAPH_DIM,
            residual_scale=DEFAULT_RESIDUAL_SCALE,
            relation_enabled=True,
        )

    def initialize(self):
        super().initialize()
        self.taco_criterion = TaCoCriterion(
            self.task_config,
            confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            margin_tolerance=DEFAULT_MARGIN_TOLERANCE,
            reliability_enabled=True,
            reliability_mode="full",
            hierarchy_enabled=True,
            calibration_enabled=True,
        ).to(self.device)
        self.print_to_log_file(
            f"[TaCo] task={self.task_config.name}, epochs={self.num_epochs}, "
            f"student_channels={get_student_channels(self.num_input_channels)}, "
            f"teacher_channels={get_teacher_channels(self.num_input_channels)}, "
            f"lambda_edge={self.lambda_edge}, lambda_hier={self.lambda_hier}, "
            f"lambda_calib={self.lambda_calib}, teacher=lazy-load-on-train"
        )

    def _teacher_candidates(self) -> list[Path]:
        if self.output_folder_base is None:
            return []
        dataset_results = Path(self.output_folder_base).parent
        plans = self.plans_manager.plans_name
        config = self.configuration_name
        fold = f"fold_{self.fold}"
        checkpoint_name = os.environ.get(
            "TACO_TEACHER_CHECKPOINT_NAME",
            "checkpoint_best.pth",
        )
        configured_trainer = os.environ.get("TACO_TEACHER_TRAINER", "")
        trainer_names = [configured_trainer] if configured_trainer else []
        trainer_names.extend(["nnUNetTrainer", "nnUNetTrainerScarBest"])
        unique_names = list(dict.fromkeys(name for name in trainer_names if name))
        return [
            dataset_results / f"{name}__{plans}__{config}" / fold / checkpoint_name
            for name in unique_names
        ]

    def _resolve_teacher_checkpoint(self) -> str:
        explicit = os.environ.get(
            "TACO_TEACHER_CHECKPOINT",
            os.environ.get(
                "DIGRAPH_TEACHER_CHECKPOINT",
                os.environ.get(
                    "SENSE_TEACHER_CHECKPOINT",
                    os.environ.get("KD_TEACHER_CHECKPOINT", ""),
                ),
            ),
        )
        if explicit:
            if os.path.isfile(explicit):
                return explicit
            raise RuntimeError(f"TaCo teacher checkpoint does not exist: {explicit}")

        candidates = self._teacher_candidates()
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        attempted = "\n  ".join(str(candidate) for candidate in candidates)
        if not attempted:
            attempted = "<no nnUNet_results output folder is configured>"
        raise RuntimeError(
            "TaCo requires a frozen full-modality teacher checkpoint during "
            "training. Set TACO_TEACHER_CHECKPOINT to its absolute path. "
            f"Automatically checked:\n  {attempted}"
        )

    def _load_teacher(self) -> None:
        teacher_path = self._resolve_teacher_checkpoint()
        teacher = get_network_from_plans(
            self.configuration_manager.network_arch_class_name,
            self.configuration_manager.network_arch_init_kwargs,
            self.configuration_manager.network_arch_init_kwargs_req_import,
            input_channels=len(get_teacher_channels(self.num_input_channels)),
            output_channels=self.label_manager.num_segmentation_heads,
            allow_init=False,
            deep_supervision=self.enable_deep_supervision,
        )
        checkpoint = torch.load(teacher_path, map_location=self.device, weights_only=False)
        weights = checkpoint.get("network_weights", checkpoint.get("state_dict", checkpoint))
        teacher.load_state_dict(weights)
        self.teacher_network = freeze_as_teacher(teacher.to(self.device))
        self.teacher_checkpoint_path = teacher_path

    def _ensure_teacher(self) -> None:
        if self.teacher_network is None:
            self._load_teacher()

    @staticmethod
    def _top(output):
        return output[0] if isinstance(output, (list, tuple)) else output

    def train_step(self, batch: dict) -> dict:
        self._ensure_teacher()
        full_data = batch["data"].to(self.device, non_blocking=True)
        student_data = _select_channels(
            full_data,
            get_student_channels(full_data.shape[1]),
        )
        teacher_data = _select_channels(
            full_data,
            get_teacher_channels(full_data.shape[1]),
        )
        target = batch["target"]
        if isinstance(target, list):
            target = [value.to(self.device, non_blocking=True) for value in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        autocast = (
            torch.autocast(self.device.type, enabled=True)
            if self.device.type == "cuda"
            else dummy_context()
        )
        with autocast:
            details = self.network(student_data, return_details=True)
            segmentation_loss = self.loss(details["seg_output"], target)
            with torch.no_grad():
                teacher_logits = self._top(self.teacher_network(teacher_data))
            graph = self.taco_criterion(
                details["logits"],
                teacher_logits,
                target,
            )
            edge_loss = graph["edge"]
            hierarchy_loss = graph["hier"]
            calibration_loss = graph["calib"]
            total_loss = (
                segmentation_loss
                + self.lambda_edge * edge_loss
                + self.lambda_hier * hierarchy_loss
                + self.lambda_calib * calibration_loss
            )

        if self.grad_scaler is not None:
            self.grad_scaler.scale(total_loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        result = {
            "loss": total_loss.detach().cpu().numpy(),
            "taco_seg": segmentation_loss.detach().cpu().numpy(),
            "taco_edge": edge_loss.detach().cpu().numpy(),
            "taco_hier": hierarchy_loss.detach().cpu().numpy(),
            "taco_calib": calibration_loss.detach().cpu().numpy(),
            "taco_residual_abs": details["residual"].detach().abs().mean().cpu().numpy(),
        }
        for key in (
            "valid_edge_ratio",
            "reliable_ratio",
            "teacher_margin",
            "student_margin",
            "fp_transfer_ratio",
            "fn_transfer_ratio",
            "conflict_reject_ratio",
        ):
            result[f"taco_{key}"] = graph[key].detach().cpu().numpy()
        return result

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        if self.teacher_network is not None:
            self.teacher_network.eval()

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if not train_outputs:
            return
        keys = [key for key in train_outputs[0] if key.startswith("taco_")]
        summary = " ".join(
            f"{key.removeprefix('taco_')}="
            f"{float(np.mean([item[key] for item in train_outputs])):.4f}"
            for key in keys
        )
        self.print_to_log_file(f"[TaCo] {summary}")

    def save_checkpoint(self, filename: str) -> None:
        super().save_checkpoint(filename)
        if self.local_rank != 0 or self.disable_checkpointing or not os.path.isfile(filename):
            return
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        checkpoint["taco"] = {
            "task": self.task_config.name,
            "edges": [edge.name for edge in self.task_config.edges],
            "teacher_frozen": True,
            "lambda_edge": self.lambda_edge,
            "lambda_hier": self.lambda_hier,
            "lambda_calib": self.lambda_calib,
        }
        torch.save(checkpoint, filename)

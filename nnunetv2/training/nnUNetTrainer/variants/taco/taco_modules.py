from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .taco_config import TaCoTaskConfig, GraphEdge


def freeze_as_teacher(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad = False
    return module


def _interpolate(x: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    mode = "trilinear" if x.ndim == 5 else "bilinear"
    return F.interpolate(x, size=size, mode=mode, align_corners=False)


class TaCoStudentNetwork(nn.Module):
    """nnU-Net student with a lightweight student-only relation residual."""

    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        feature_channels: Sequence[int],
        student_channels: Sequence[int],
        num_heads: int,
        spatial_dims: int,
        feature_indices: Sequence[int],
        graph_dim: int = 32,
        residual_scale: float = 0.5,
        relation_enabled: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.student_channels = tuple(int(i) for i in student_channels)
        self.feature_indices = tuple(int(i) for i in feature_indices)
        self.num_heads = int(num_heads)
        self.residual_scale = float(residual_scale)
        self.relation_enabled = bool(relation_enabled)
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.projectors = nn.ModuleList(
            conv(int(feature_channels[i]), graph_dim, kernel_size=1) for i in self.feature_indices
        )
        self.evidence_head = conv(graph_dim, self.num_heads, kernel_size=1)
        self.query_norm = nn.LayerNorm(graph_dim)
        self.relation = nn.Sequential(
            nn.Linear(graph_dim, graph_dim),
            nn.GELU(),
            nn.Linear(graph_dim, graph_dim),
        )
        self.relation_scale = nn.Parameter(torch.zeros(self.num_heads, graph_dim))
        nn.init.zeros_(self.evidence_head.weight)
        nn.init.zeros_(self.evidence_head.bias)

    @staticmethod
    def _top(output):
        return output[0] if isinstance(output, (list, tuple)) else output

    def forward_with_details(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.shape[1] != len(self.student_channels):
            if max(self.student_channels) >= x.shape[1]:
                raise ValueError(
                    f"TaCo student channels {self.student_channels} are incompatible "
                    f"with an input containing {x.shape[1]} channels"
                )
            index = torch.as_tensor(self.student_channels, dtype=torch.long, device=x.device)
            x = x.index_select(1, index)
        skips = self.encoder(x)
        decoded = self.decoder(skips)
        base_logits = self._top(decoded)
        projected = []
        for projector, index in zip(self.projectors, self.feature_indices):
            value = projector(skips[index])
            if value.shape[2:] != base_logits.shape[2:]:
                value = _interpolate(value, base_logits.shape[2:])
            projected.append(value)
        fused = torch.stack(projected, dim=0).mean(dim=0)
        evidence = self.evidence_head(fused)
        weights = torch.softmax(base_logits.flatten(2), dim=-1)
        queries = torch.einsum("bhn,bdn->bhd", weights, fused.flatten(2))
        queries = self.query_norm(queries)
        if self.relation_enabled:
            messages = self.relation(queries)
            relation_bias = torch.einsum("bhd,hd->bh", messages, self.relation_scale)
            relation_bias = relation_bias.view(relation_bias.shape[:2] + (1,) * (base_logits.ndim - 2))
            evidence = evidence + relation_bias
        residual = self.residual_scale * torch.tanh(evidence)
        logits = base_logits + residual
        if isinstance(decoded, tuple):
            seg_output = (logits,) + tuple(decoded[1:])
        elif isinstance(decoded, list):
            seg_output = [logits] + list(decoded[1:])
        else:
            seg_output = logits
        return {
            "logits": logits,
            "base_logits": base_logits,
            "seg_output": seg_output,
            "evidence": evidence,
            "residual": residual,
            "queries": queries,
        }

    def forward(self, x: torch.Tensor, return_details: bool = False):
        details = self.forward_with_details(x)
        return details if return_details else details["seg_output"]


class TaCoCriterion(nn.Module):
    def __init__(
        self,
        config: TaCoTaskConfig,
        confidence_threshold: float = 0.60,
        margin_tolerance: float = 0.05,
        reliability_enabled: bool = True,
        reliability_mode: str = "full",
        hierarchy_enabled: bool = True,
        calibration_enabled: bool = True,
    ):
        super().__init__()
        self.config = config
        self.confidence_threshold = float(confidence_threshold)
        self.margin_tolerance = float(margin_tolerance)
        self.reliability_enabled = bool(reliability_enabled)
        allowed_modes = {"full", "confidence", "confidence_correctness"}
        if reliability_mode not in allowed_modes:
            raise ValueError(f"Unsupported TaCo reliability_mode={reliability_mode!r}; expected one of {sorted(allowed_modes)}")
        self.reliability_mode = reliability_mode
        self.hierarchy_enabled = bool(hierarchy_enabled)
        self.calibration_enabled = bool(calibration_enabled)

    @staticmethod
    def _metric_target(target):
        return target[0] if isinstance(target, (list, tuple)) else target

    def _region_masks(self, target: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.config.has_regions:
            if target.shape[1] < self.config.num_heads:
                raise ValueError("Region target has fewer channels than configured TaCo heads")
            return tuple(target[:, i:i + 1].float() > 0.5 for i in range(self.config.num_heads))
        labels = target[:, 0] if target.ndim >= 4 and target.shape[1] == 1 else target
        return tuple((labels == i).unsqueeze(1) for i in range(self.config.num_heads))

    def _edge_masks(self, edge: GraphEdge, regions: Tuple[torch.Tensor, ...]):
        target = regions[edge.target]
        if edge.confuser == "background":
            confuser = ~regions[0] if self.config.has_regions else regions[0]
        elif edge.confuser == "foreground_non_target":
            foreground = torch.stack(regions[1:], dim=0).any(dim=0)
            confuser = foreground & ~target
        elif edge.confuser == "parent_minus_target":
            confuser = regions[edge.parent] & ~target
        elif edge.confuser == "outer_minus_parent":
            confuser = regions[edge.outer] & ~regions[edge.parent]
        elif isinstance(edge.confuser, int):
            confuser = regions[edge.confuser]
        else:
            raise ValueError(f"Unsupported confuser kind: {edge.confuser}")
        return target, confuser

    def _probabilities(self, logits: torch.Tensor):
        return torch.sigmoid(logits) if self.config.has_regions else torch.softmax(logits, dim=1)

    def _evidence(self, logits: torch.Tensor, channel: int):
        if self.config.has_regions:
            return logits[:, channel:channel + 1]
        target = logits[:, channel:channel + 1]
        others = torch.cat((logits[:, :channel], logits[:, channel + 1:]), dim=1)
        return target - torch.logsumexp(others, dim=1, keepdim=True)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        target,
    ) -> Dict[str, torch.Tensor]:
        target = self._metric_target(target)
        if target.shape[2:] != student_logits.shape[2:]:
            target = F.interpolate(target.float(), size=student_logits.shape[2:], mode="nearest")
        regions = self._region_masks(target)
        teacher_prob = self._probabilities(teacher_logits)
        teacher_pred = (teacher_prob > 0.5) if self.config.has_regions else None
        zero = student_logits.sum() * 0.0
        edge_losses = []
        valid_edges = 0
        reliable_total = zero
        support_total = zero
        teacher_margin_sum = zero
        student_margin_sum = zero
        fp_weight_sum = zero
        fn_weight_sum = zero
        conflict_reject_sum = zero

        for edge in self.config.edges:
            target_mask, confuser_mask = self._edge_masks(edge, regions)
            support = target_mask | confuser_mask
            if not bool(target_mask.any()) or not bool(confuser_mask.any()):
                continue
            student_evidence = self._evidence(student_logits, edge.target)
            teacher_evidence = self._evidence(teacher_logits, edge.target).detach()
            sign = target_mask.float() - confuser_mask.float()
            student_margin = sign * student_evidence
            teacher_margin = sign * teacher_evidence
            if self.config.has_regions:
                teacher_correct = teacher_pred[:, edge.target:edge.target + 1] == target_mask
                confidence = torch.maximum(
                    teacher_prob[:, edge.target:edge.target + 1],
                    1.0 - teacher_prob[:, edge.target:edge.target + 1],
                )
            else:
                teacher_class = teacher_logits.argmax(dim=1, keepdim=True)
                teacher_correct = torch.where(target_mask, teacher_class == edge.target, teacher_class != edge.target)
                confidence = teacher_prob.max(dim=1, keepdim=True).values
            if self.reliability_enabled:
                confident = confidence >= self.confidence_threshold
                if self.reliability_mode == "confidence":
                    reliable = support & confident
                elif self.reliability_mode == "confidence_correctness":
                    conflict_reject_sum = conflict_reject_sum + (support & ~teacher_correct).float().sum()
                    reliable = support & teacher_correct & confident
                else:
                    conflict_reject_sum = conflict_reject_sum + (support & ~teacher_correct).float().sum()
                    reliable = support & teacher_correct & confident
                    reliable = reliable & (teacher_margin > student_margin.detach() + self.margin_tolerance)
            else:
                reliable = support
            count = reliable.float().sum()
            support_count = support.float().sum()
            support_total = support_total + support_count
            reliable_total = reliable_total + count
            if float(count.detach().cpu()) <= 0:
                continue
            edge_losses.append(F.smooth_l1_loss(student_margin[reliable], teacher_margin[reliable]))
            teacher_margin_sum = teacher_margin_sum + teacher_margin[reliable].mean()
            student_margin_sum = student_margin_sum + student_margin[reliable].mean()
            false_positive = confuser_mask & (self._probabilities(student_logits)[:, edge.target:edge.target + 1] > 0.5)
            false_negative = target_mask & (self._probabilities(student_logits)[:, edge.target:edge.target + 1] <= 0.5)
            fp_weight_sum = fp_weight_sum + (reliable & false_positive).float().sum()
            fn_weight_sum = fn_weight_sum + (reliable & false_negative).float().sum()
            valid_edges += 1

        edge_loss = torch.stack(edge_losses).mean() if edge_losses else zero
        probs = self._probabilities(student_logits)
        hier_terms = []
        if self.hierarchy_enabled:
            for parent, child in self.config.hierarchical_edges:
                hier_terms.append(F.relu(probs[:, child:child + 1] - probs[:, parent:parent + 1]).mean())
        hier_loss = torch.stack(hier_terms).mean() if hier_terms else zero

        calib_terms = []
        if self.calibration_enabled:
            for channel in self.config.target_channels:
                gt = regions[channel].float()
                pred_volume = probs[:, channel:channel + 1].flatten(1).mean(dim=1)
                gt_volume = gt.flatten(1).mean(dim=1)
                calib_terms.append(F.smooth_l1_loss(pred_volume, gt_volume))
        calib_loss = torch.stack(calib_terms).mean() if calib_terms else zero
        denom = support_total.clamp_min(1.0)
        valid_denom = max(valid_edges, 1)
        return {
            "edge": edge_loss,
            "hier": hier_loss,
            "calib": calib_loss,
            "valid_edge_ratio": student_logits.new_tensor(valid_edges / max(len(self.config.edges), 1)),
            "reliable_ratio": reliable_total / denom,
            "teacher_margin": teacher_margin_sum / valid_denom,
            "student_margin": student_margin_sum / valid_denom,
            "fp_transfer_ratio": fp_weight_sum / reliable_total.clamp_min(1.0),
            "fn_transfer_ratio": fn_weight_sum / reliable_total.clamp_min(1.0),
            "conflict_reject_ratio": conflict_reject_sum / denom,
        }

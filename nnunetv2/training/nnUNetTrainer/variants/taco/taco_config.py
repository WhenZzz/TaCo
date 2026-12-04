"""Dataset-specific target-confuser relations used by TaCo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union


ConfuserKind = Union[int, str]


@dataclass(frozen=True)
class GraphEdge:
    target: int
    confuser: ConfuserKind
    parent: int = -1
    outer: int = -1
    name: str = ""


@dataclass(frozen=True)
class TaCoTaskConfig:
    name: str
    has_regions: bool
    num_heads: int
    target_channels: Tuple[int, ...]
    edges: Tuple[GraphEdge, ...]
    hierarchical_edges: Tuple[Tuple[int, int], ...]
    checkpoint_metric: str


def _integer_label(labels: dict, *names: str) -> int | None:
    normalized = {str(key).lower(): value for key, value in labels.items()}
    for name in names:
        value = normalized.get(name)
        if isinstance(value, int) and value > 0:
            return value
    return None


def resolve_task_config(
    dataset_json: dict,
    has_regions: bool,
    num_heads: int,
) -> TaCoTaskConfig:
    """Resolve the paper's relation graph from nnU-Net dataset metadata."""
    labels = dataset_json.get("labels", {})
    normalized_names = {str(key).lower() for key in labels}
    is_brats = has_regions and {
        "whole tumor",
        "tumor core",
        "enhancing tumor",
    }.issubset(normalized_names)

    if is_brats:
        if num_heads != 3:
            raise ValueError(f"BraTS TaCo requires three region heads, got {num_heads}")
        return TaCoTaskConfig(
            name="brats_regions",
            has_regions=True,
            num_heads=3,
            target_channels=(0, 1, 2),
            edges=(
                GraphEdge(0, "background", name="wt_vs_background"),
                GraphEdge(1, "parent_minus_target", parent=0, name="tc_vs_wt_minus_tc"),
                GraphEdge(2, "parent_minus_target", parent=1, name="et_vs_tc_minus_et"),
                GraphEdge(2, "outer_minus_parent", parent=1, outer=0, name="et_vs_wt_minus_tc"),
            ),
            hierarchical_edges=((0, 1), (1, 2)),
            checkpoint_metric="region_mean",
        )

    if has_regions:
        raise ValueError(
            "TaCo supports region-based labels only for BraTS WT/TC/ET datasets"
        )

    myocardium = _integer_label(labels, "myocardium", "myo")
    scar = _integer_label(labels, "scar", "lesion")
    if myocardium is None or scar is None:
        raise ValueError(
            "Cardiac TaCo requires integer myocardium/myo and scar/lesion labels"
        )
    if max(myocardium, scar) >= num_heads:
        raise ValueError(
            f"myocardium/scar labels {(myocardium, scar)} are incompatible "
            f"with {num_heads} segmentation heads"
        )
    return TaCoTaskConfig(
        name="cardiac_myo_scar",
        has_regions=False,
        num_heads=num_heads,
        target_channels=(myocardium, scar),
        edges=(
            GraphEdge(myocardium, "background", name="myo_vs_background"),
            GraphEdge(scar, myocardium, name="scar_vs_myo"),
            GraphEdge(scar, "background", name="scar_vs_background"),
        ),
        hierarchical_edges=(),
        checkpoint_metric="myo_scar_mean",
    )

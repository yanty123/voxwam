"""VoxWAM: 4D Semantic Occupancy Fields for World-Action Manipulation (Inference Release)."""
from __future__ import annotations

from voxwam.taxonomy import ROBOT_CHANNEL_INDEX, STRICT19_NAMES, STRICT19_RGB, WorkspaceGrid
from voxwam.pipelines import VoxWAMPerception, VoxWAMWorldModel, VoxWAMPolicyPipeline
from voxwam.viz.export_html import export_voxel_html

__all__ = [
    "ROBOT_CHANNEL_INDEX",
    "STRICT19_NAMES",
    "STRICT19_RGB",
    "WorkspaceGrid",
    "VoxWAMPerception",
    "VoxWAMWorldModel",
    "VoxWAMPolicyPipeline",
    "export_voxel_html",
]

__version__ = "0.1.0"

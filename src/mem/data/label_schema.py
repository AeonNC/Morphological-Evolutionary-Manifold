"""Label schema and task configuration for multi-task learning.

Missing labels are represented as -1 (missing_label_value) and are never
silently converted to class 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import yaml


@dataclass
class TaskConfig:
    """Configuration for a single task."""
    enabled: bool = True
    type: str = "multiclass"  # multiclass, binary, multilabel
    num_classes: int = 2
    missing_label_value: int = -1
    loss_weight: float = 1.0

    def validate(self) -> None:
        """Validate task configuration."""
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        if self.loss_weight < 0:
            raise ValueError(f"loss_weight must be >= 0, got {self.loss_weight}")
        if self.type not in ("multiclass", "binary", "multilabel"):
            raise ValueError(f"Unknown task type: {self.type}")


@dataclass
class LabelSchema:
    """Multi-task label schema."""
    tasks: Dict[str, TaskConfig] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate all task configurations."""
        for name, task in self.tasks.items():
            task.validate()

    def get_enabled_tasks(self) -> Dict[str, TaskConfig]:
        """Get only enabled tasks."""
        return {name: task for name, task in self.tasks.items() if task.enabled}

    def get_task(self, name: str) -> Optional[TaskConfig]:
        """Get task by name."""
        return self.tasks.get(name)

    @classmethod
    def from_yaml(cls, path: str) -> "LabelSchema":
        """Load label schema from YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f)

        tasks = {}
        for name, task_data in data.get("tasks", {}).items():
            tasks[name] = TaskConfig(**task_data)

        return cls(tasks=tasks)

    @classmethod
    def default_schema(cls) -> "LabelSchema":
        """Create default label schema."""
        return cls(tasks={
            "morphology": TaskConfig(
                enabled=True, type="multiclass", num_classes=5, loss_weight=0.5
            ),
            "disease": TaskConfig(
                enabled=True, type="binary", num_classes=2, loss_weight=1.0
            ),
            "leukemia_category": TaskConfig(
                enabled=False, type="multiclass", num_classes=5, loss_weight=1.0
            ),
            "genetic_entity": TaskConfig(
                enabled=False, type="multiclass", num_classes=5, loss_weight=1.0
            ),
        })

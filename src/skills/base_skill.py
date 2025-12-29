"""
Base Skill

Foundation class for all data analytics skills.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import pandas as pd


@dataclass
class SkillResult:
    """Result of a skill execution."""
    success: bool
    message: str
    data: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        result = {
            "success": self.success,
            "message": self.message,
            "metadata": self.metadata
        }
        if self.data is not None:
            if isinstance(self.data, pd.DataFrame):
                result["data"] = {
                    "type": "dataframe",
                    "shape": self.data.shape,
                    "preview": self.data.head().to_dict()
                }
            else:
                result["data"] = self.data
        if self.error:
            result["error"] = self.error
        return result


class BaseSkill(ABC):
    """Base class for all analytics skills."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    def execute(self, *args, **kwargs) -> SkillResult:
        """Execute the skill's main operation."""
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"


from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClusterProbe:

    label: int
    compatible: bool
    score: float
    distance: float
    radius: float
    is_novel: bool = False
    is_noise: bool = False


class StreamClusterer(ABC):
    name: str

    @abstractmethod
    def fit_predict_one(self, x: np.ndarray, timestamp: int) -> int:
        pass

    def probe(self, x: np.ndarray, timestamp: int = 0) -> ClusterProbe:
        label = self.predict_label_without_update(x)
        return ClusterProbe(
            label=label,
            compatible=label != -1,
            score=0.0 if label != -1 else float("inf"),
            distance=0.0,
            radius=1.0,
            is_novel=label == -1,
            is_noise=label == -1,
        )


    def commit_from_probe(self, x: np.ndarray, timestamp: int, probe: ClusterProbe) -> int:
        del probe
        return self.fit_predict_one(x, timestamp)

    def predict_label_without_update(self, x: np.ndarray) -> int:
        return -1

    @abstractmethod
    def reset(self) -> None:
        pass

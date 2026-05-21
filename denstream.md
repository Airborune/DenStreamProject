# DenStream Project Snapshot

Current project state after replacing CluStream with DenStream.

## Files Included

- `README.md`
- `main.py`
- `src/stream_ts_clustering/algorithms/__init__.py`
- `src/stream_ts_clustering/algorithms/denstream.py`
- `src/stream_ts_clustering/experiments.py`

## README.md

# DenStreamProj

Streaming time-series clustering project based on DenStream.

## Project layout

- `main.py` - entry point for running experiments and demos
- `src/stream_ts_clustering/` - core clustering, preprocessing, evaluation, and visualization code
- legacy code snapshots kept in the repo

## Requirements

- Python 3.9+
- `numpy`
- `matplotlib`

## Run

`python main.py`

## Notes

- Generated outputs are written to `results/`
- Local virtual environments are ignored through `.gitignore`

## main.py

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from src.stream_ts_clustering.data_loader import list_synthetic_dataset_specs
from src.stream_ts_clustering.experiments import (
    run_all_synthetic_realtime,
    run_batch,
    run_realtime_true,
    run_synthetic_full_metrics_benchmark,
    run_synthetic_recommended_metrics_benchmark,
    run_synthetic_realtime_metrics_benchmark,
    run_synthetic_validation,
)


@dataclass(frozen=True)
class RunPreset:
    name: str
    dataset: str
    series_count: int
    classic_window_size: int
    adaptive_window_size: int
    step: int
    window_mode: str
    feature_profile: str
    balanced: bool = False
    max_points_default: int | None = None


PYCHARM_PRESETS = [
    *[
        RunPreset(spec.name, f"synthetic:{spec.key}", 1, 10, 10, 1, "expanding", "basic")
        for spec in list_synthetic_dataset_specs()
    ],
]


def main() -> None:
    _configure_console()
    project_root = Path(__file__).resolve().parent
    mode = select_mode()

    if mode == "synthetic-validation":
        validation_dir = project_root / "results" / "SyntheticValidation"
        summaries = run_synthetic_validation(
            validation_dir,
            standardize=True,
            include_first_window=True,
        )
        passed = sum(1 for summary in summaries if summary.passed)
        print(f"Synthetic validation report saved to: {validation_dir}")
        print(f"Passed checks: {passed}/{len(summaries)}")
        return

    if mode == "synthetic-recommended-metrics":
        report_dir = project_root / "results" / "SyntheticRecommendedMetricsBenchmark"
        run_synthetic_recommended_metrics_benchmark(
            report_dir,
            runs_per_dataset=30,
            window_size=10,
            step=1,
            include_first_window=True,
        )
        print(f"Synthetic recommended benchmark saved to: {report_dir}")
        return

    if mode == "synthetic-realtime-metrics":
        report_dir = project_root / "results" / "SyntheticTrueRealtimeMetricsBenchmark"
        run_synthetic_realtime_metrics_benchmark(
            report_dir,
            runs_per_dataset=30,
            window_size=10,
            step=1,
            include_first_window=True,
        )
        print(f"Synthetic true realtime benchmark saved to: {report_dir}")
        return

    if mode == "synthetic-full-metrics":
        report_dir = project_root / "results" / "SyntheticFullMetricsBenchmark"
        run_synthetic_full_metrics_benchmark(
            report_dir,
            runs_per_dataset=20,
            window_size=10,
            step=1,
            include_first_window=True,
        )
        print(f"Synthetic full-metrics benchmark saved to: {report_dir}")
        return

    if mode == "synthetic-realtime-all":
        run_all_synthetic_realtime(
            standardize=True,
            include_first_window=True,
        )
        return

    preset = select_preset(project_root)
    max_points = select_max_points(preset)
    window_size = resolve_preset_window_size(preset, max_points)
    window_profile = "auto" if window_size <= 0 else f"w{window_size}"
    dataset_ref = resolve_dataset_ref(project_root, preset.dataset)
    output_dir = project_root / "results" / build_result_name(
        preset.name,
        window_profile,
        max_points,
    )

    print(f"Using window size: {'auto' if window_size <= 0 else window_size}")
    if max_points is not None:
        print(f"Using max points: {max_points}")

    if mode == "batch":
        run_batch(
            dataset_path=dataset_ref,
            output_dir=output_dir,
            series_index=0,
            series_count=preset.series_count,
            window_size=window_size,
            step=preset.step,
            balanced=preset.balanced,
            show=True,
            window_mode=preset.window_mode,
            feature_profile=preset.feature_profile,
            standardize=True,
            include_first_window=True,
            max_points=max_points,
        )
    elif mode == "realtime":
        run_realtime_true(
            dataset_path=dataset_ref,
            series_index=0,
            series_count=preset.series_count,
            window_size=window_size,
            step=preset.step,
            delay=0.08,
            balanced=preset.balanced,
            window_mode=preset.window_mode,
            feature_profile=preset.feature_profile,
            standardize=True,
            include_first_window=True,
            max_points=max_points,
        )
```

## src/stream_ts_clustering/algorithms/__init__.py

```python
from .denstream import DenStream
```

## src/stream_ts_clustering/algorithms/denstream.py

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import ClusterProbe, StreamClusterer


@dataclass
class DensityMicroCluster:
    cluster_id: int
    weight: float
    linear_sum: np.ndarray
    squared_sum: np.ndarray
    creation_time: int
    last_update: int

    @property
    def center(self) -> np.ndarray:
        return self.linear_sum / max(self.weight, 1e-12)

    @property
    def radius(self) -> float:
        variance = self.squared_sum / max(self.weight, 1e-12) - self.center**2
        return float(np.sqrt(np.maximum(variance, 0.0).sum()))

    def decay_to(self, timestamp: int, lambd: float) -> None:
        if timestamp <= self.last_update:
            return
        factor = 2.0 ** (-lambd * (timestamp - self.last_update))
        self.weight *= factor
        self.linear_sum *= factor
        self.squared_sum *= factor
        self.last_update = timestamp

    def radius_after_add(self, x: np.ndarray, timestamp: int, lambd: float) -> float:
        factor = 2.0 ** (-lambd * max(0, timestamp - self.last_update))
        weight = self.weight * factor + 1.0
        linear_sum = self.linear_sum * factor + x
        squared_sum = self.squared_sum * factor + x**2
        center = linear_sum / max(weight, 1e-12)
        variance = squared_sum / max(weight, 1e-12) - center**2
        return float(np.sqrt(np.maximum(variance, 0.0).sum()))

    def add(self, x: np.ndarray, timestamp: int, lambd: float) -> None:
        self.decay_to(timestamp, lambd)
        self.weight += 1.0
        self.linear_sum += x
        self.squared_sum += x**2
        self.last_update = timestamp


class DenStream(StreamClusterer):
    name = "DenStream"

    def __init__(
        self,
        epsilon: float = 2.0,
        beta: float = 0.35,
        mu: float = 2.0,
        lambd: float = 0.002,
        prune_interval: int = 10,
        radius_tolerance: float = 1.15,
        emit_noise: bool = True,
        grace_period: int = 2,
        outlier_radius_tolerance: float = 1.20,
        outlier_promote_weight: float = 2.0,
        outlier_promote_age: int = 1,
        min_points_before_noise: int = 4,
        noise_score_threshold: float = 2.45,
    ) -> None:
        self.epsilon = epsilon
        self.beta = beta
        self.mu = mu
        self.lambd = lambd
        self.prune_interval = prune_interval
        self.radius_tolerance = radius_tolerance
        self.emit_noise = emit_noise
        self.grace_period = max(0, grace_period)
        self.outlier_radius_tolerance = max(1.0, outlier_radius_tolerance)
        self.outlier_promote_weight = max(0.0, outlier_promote_weight)
        self.outlier_promote_age = max(0, outlier_promote_age)
        self.min_points_before_noise = max(self.grace_period, int(min_points_before_noise))
        self.noise_score_threshold = max(1.0, float(noise_score_threshold))
        self.p_microclusters: list[DensityMicroCluster] = []
        self.o_microclusters: list[DensityMicroCluster] = []
        self._next_id = 0
        self._seen_points = 0

    def reset(self) -> None:
        self.p_microclusters = []
        self.o_microclusters = []
        self._next_id = 0
        self._seen_points = 0

    def probe(self, x: np.ndarray, timestamp: int = 0) -> ClusterProbe:
        return ClusterProbe(
            label=0,
            compatible=True,
            score=0.0,
            distance=0.0,
            radius=max(self.epsilon * self.radius_tolerance, 1e-6),
            is_novel=False,
            is_noise=False,
        ) if not self.p_microclusters and not self.o_microclusters else self._probe_existing(x, timestamp)

    def predict_label_without_update(self, x: np.ndarray) -> int:
        return self.predict_visible_label(np.asarray(x, dtype=float), include_outliers=True)

    def commit_from_probe(self, x: np.ndarray, timestamp: int, probe: ClusterProbe) -> int:
        return self._commit(x, timestamp, probe)

    def fit_predict_one(self, x: np.ndarray, timestamp: int) -> int:
        return self._commit(np.asarray(x, dtype=float), timestamp, None)

    def predict_visible_label(self, x: np.ndarray, include_outliers: bool = False) -> int:
        clusters = list(self.p_microclusters)
        if include_outliers:
            clusters.extend(self.o_microclusters)
        if not clusters:
            return -1
        nearest = min(clusters, key=lambda cluster: float(np.linalg.norm(x - cluster.center)))
        distance = float(np.linalg.norm(x - nearest.center))
        if self.emit_noise and distance > self.epsilon * self.radius_tolerance:
            return -1
        return int(nearest.cluster_id)

    def finalize(self) -> None:
        return
```

## src/stream_ts_clustering/experiments.py

```python
from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .algorithms.base import StreamClusterer
from .algorithms.denstream import DenStream
from .data_loader import (
    StreamSignal,
    list_synthetic_dataset_specs,
    list_synthetic_validation_dataset_specs,
    make_synthetic_segmentation_stream,
)


def create_default_clusterers(
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardized_features: bool = False,
    real_stream_profile: bool = False,
) -> list[StreamClusterer]:
    adaptive_mode = window_mode == "expanding"
    del real_stream_profile
    if standardized_features:
        clusterer = DenStream(
            epsilon=0.72 if adaptive_mode else 2.25,
            beta=0.35 if adaptive_mode else 0.40,
            mu=1.8 if adaptive_mode else 2.5,
            lambd=0.0015 if adaptive_mode else 0.002,
            prune_interval=8 if adaptive_mode else 15,
            radius_tolerance=1.16 if adaptive_mode else 1.18,
            emit_noise=True,
            grace_period=2 if adaptive_mode else 3,
            outlier_radius_tolerance=1.16 if adaptive_mode else 1.22,
            outlier_promote_weight=1.10 if adaptive_mode else 2.5,
            outlier_promote_age=1 if adaptive_mode else 2,
            min_points_before_noise=3 if adaptive_mode else 6,
            noise_score_threshold=3.40 if adaptive_mode else 3.20,
        )
    else:
        clusterer = DenStream(
            epsilon=1.8 if adaptive_mode else 3.0,
            beta=0.35 if adaptive_mode else 0.40,
            mu=2.0 if adaptive_mode else 2.5,
            lambd=0.002 if adaptive_mode else 0.0025,
            prune_interval=10 if adaptive_mode else 15,
            radius_tolerance=1.12 if adaptive_mode else 1.22,
            emit_noise=True,
            grace_period=2 if adaptive_mode else 3,
            outlier_radius_tolerance=1.15 if adaptive_mode else 1.25,
            outlier_promote_weight=1.05 if adaptive_mode else 2.5,
            outlier_promote_age=1 if adaptive_mode else 2,
        )
    return [clusterer]
```

## Notes

- This snapshot reflects the active DenStream-based implementation.
- Legacy CluStream runtime code has been removed from `src/stream_ts_clustering/algorithms/`.

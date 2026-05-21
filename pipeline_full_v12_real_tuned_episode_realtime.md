# Full Pipeline Snapshot - v12 real-tuned episode realtime

This document contains the full current project code snapshot.

## main.py

```python

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from src.stream_ts_clustering.data_loader import (
    list_synthetic_dataset_specs,
)
from src.stream_ts_clustering.experiments import (
    run_all_synthetic_realtime,
    run_all_time_series_realtime,
    run_batch,
    run_realtime,
    run_realtime_true,
    run_synthetic_full_metrics_benchmark,
    run_synthetic_recommended_metrics_benchmark,
    run_synthetic_realtime_metrics_benchmark,
    run_synthetic_boundary_metrics_benchmark,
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
    RunPreset("ИПЦ Томской области", "datasets/Time_series/ИПЦ Томской области.csv", 1, 54, 0, 1, "expanding", "basic"),
    RunPreset("Мегафон", "datasets/Time_series/Мегафон.csv", 1, 54, 0, 1, "expanding", "basic"),
    RunPreset("COVID-19 в России", "datasets/Time_series/Новые случаи заражения COVID-19 в России.csv", 1, 54, 0, 1, "expanding", "basic"),
    RunPreset("Сбербанк", "datasets/Time_series/Сбербанк.csv", 1, 54, 0, 1, "expanding", "basic"),
    RunPreset(
        "HAR",
        "datasets/UCI/har/UCI HAR Dataset",
        1,
        54,
        9,
        1,
        "expanding",
        "basic",
        max_points_default=10000,
    ),
    RunPreset(
        "MEx",
        "datasets/UCI/mex/act",
        1,
        54,
        9,
        1,
        "expanding",
        "basic",
        max_points_default=6000,
    ),
    RunPreset(
        "Gas Sensor Drift",
        "datasets/UCI/gas_drift",
        1,
        54,
        9,
        1,
        "expanding",
        "basic",
        max_points_default=5000,
    ),
    RunPreset(
        "Air Quality",
        "datasets/UCI/air_quality/AirQualityUCI.csv",
        1,
        54,
        9,
        1,
        "expanding",
        "basic",
        max_points_default=4000,
    ),
    RunPreset(
        "Electricity Load",
        "datasets/UCI/electricity_load/LD2011_2014.txt",
        1,
        54,
        12,
        1,
        "expanding",
        "basic",
        max_points_default=5000,
    ),
]


def main() -> None:
    _configure_console()
    project_root = Path(__file__).resolve().parent
    mode = select_mode()
    # Recommended default: keep expanding-window segmentation driven by feature distance.
    # RSS/CUSUM is still available inside the benchmark grid, but it is not exposed
    # as a normal run-mode switch because it improves variance shifts while adding
    # false cuts on several amplitude/shape scenarios.
    use_detectors = False

    if mode == "synthetic-validation":
        validation_dir = project_root / "results" / "SyntheticValidation"
        summaries = run_synthetic_validation(
            validation_dir,
            standardize=True,
            include_first_window=True,
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        passed = sum(1 for summary in summaries if summary.passed)
        print(f"Synthetic validation report saved to: {validation_dir}")
        print(f"Passed checks: {passed}/{len(summaries)}")
        return

    if mode == "synthetic-boundary-benchmark":
        benchmark_dir = project_root / "results" / "SyntheticBoundaryBenchmark"
        run_synthetic_boundary_metrics_benchmark(
            benchmark_dir,
            runs_per_dataset=10,
            window_size=10,
            step=1,
            standardize=True,
            include_first_window=True,
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        print(f"Synthetic boundary benchmark saved to: {benchmark_dir}")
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
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        return

    if mode == "time-series-realtime-all":
        run_all_time_series_realtime(
            project_root=project_root,
            standardize=True,
            include_first_window=True,
            use_rss=use_detectors,
            use_cusum=use_detectors,
            window_profile="auto",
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
        suffix="raw" if mode == "batch-raw" else None,
    )
    print(f"Using window size: {'auto' if window_size <= 0 else window_size}")
    if max_points is not None:
        print(f"Using max points: {max_points}")
    print("Using detectors: RSS/CUSUM" if use_detectors else "Using detectors: algorithm-owned probe-only windows")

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
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        print(f"Batch results saved to: {output_dir}")
    elif mode == "batch-raw":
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
            standardize=False,
            include_first_window=True,
            max_points=max_points,
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        print(f"Raw batch results saved to: {output_dir}")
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
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
    else:
        debug_dir = output_dir / "realtime_frames"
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
            debug_frames_dir=debug_dir,
            max_points=max_points,
            use_rss=use_detectors,
            use_cusum=use_detectors,
        )
        print(f"Realtime debug frames saved to: {debug_dir}")
        print(f"Using window size: {window_size}")




def resolve_preset_window_size(preset: RunPreset, max_points: int | None) -> int:
    if preset.dataset.startswith("synthetic:"):
        return preset.adaptive_window_size or preset.classic_window_size or 10
    if max_points is not None and max_points <= 240:
        return preset.adaptive_window_size or min(preset.classic_window_size, 12) or 10
    if preset.adaptive_window_size <= 0:
        return 0
    if preset.adaptive_window_size <= 12:
        return 0
    return preset.adaptive_window_size


def resolve_dataset_ref(project_root: Path, dataset: str) -> str:
    if dataset.startswith("synthetic:"):
        return dataset
    return str(project_root / dataset)


def build_result_name(
    name: str,
    window_profile: str,
    max_points: int | None,
    suffix: str | None = None,
) -> str:
    safe_name = name.replace(" ", "")
    if suffix:
        safe_name = f"{safe_name}_{suffix}"
    if max_points is None:
        return f"{safe_name}_{window_profile}"
    return f"{safe_name}_{window_profile}_p{max_points}"


def select_preset(project_root: Path) -> RunPreset:
    print("Select dataset:")
    for index, preset in enumerate(PYCHARM_PRESETS, start=1):
        exists = "ok" if preset.dataset.startswith("synthetic:") or (project_root / preset.dataset).exists() else "missing"
        adaptive_text = "auto" if preset.adaptive_window_size == 0 else str(preset.adaptive_window_size)
        points_text = "" if preset.max_points_default is None else f", max_points={preset.max_points_default}"
        print(
            f"{index} - {preset.name} ({exists}, classic={preset.classic_window_size}, "
            f"adaptive={adaptive_text}{points_text}, mode={preset.window_mode}, features={preset.feature_profile})"
        )

    selected = safe_input(f"Dataset [1-{len(PYCHARM_PRESETS)}, Enter=1]: ").strip()
    try:
        preset_index = int(selected) - 1 if selected else 0
    except ValueError:
        preset_index = 0
    if preset_index < 0 or preset_index >= len(PYCHARM_PRESETS):
        preset_index = 0
    return PYCHARM_PRESETS[preset_index]


def select_max_points(preset: RunPreset) -> int | None:
    if preset.max_points_default is None:
        return None
    prompt = f"Max points [Enter={preset.max_points_default}, 0=all]: "
    selected = safe_input(prompt).strip()
    if not selected:
        return preset.max_points_default
    try:
        value = int(selected)
    except ValueError:
        return preset.max_points_default
    if value <= 0:
        return None
    return value


def select_mode() -> str:
    print("Select run mode:")
    print("1 - Batch recommended: normalized features, expanding windows, no RSS/CUSUM")
    print("2 - Batch raw: raw-feature ablation for comparison")
    print("3 - True realtime: algorithm-owned expanding windows, fixed full-signal axes")
    print("4 - Synthetic validation: quick strict checks")
    print("5 - Batch synthetic metrics: 30 runs, normalized, no RSS/CUSUM")
    print("6 - Algorithm-owned realtime synthetic metrics: 30 runs, normalized, no RSS/CUSUM")
    print("7 - Full synthetic metrics grid: raw/normalized and RSS/CUSUM on/off")
    print("8 - True realtime debug: save frame-by-frame PNGs")
    selected = safe_input("Mode [1/2/3/4/5/6/7/8, Enter=1]: ").strip()
    if selected == "2":
        return "batch-raw"
    if selected == "3":
        return "realtime"
    if selected == "4":
        return "synthetic-validation"
    if selected == "5":
        return "synthetic-recommended-metrics"
    if selected == "6":
        return "synthetic-realtime-metrics"
    if selected == "7":
        return "synthetic-full-metrics"
    if selected == "8":
        return "realtime-debug"
    return "batch"


def safe_input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        print()
        return ""


def _configure_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


if __name__ == "__main__":
    main()
```

## src/stream_ts_clustering/__init__.py

```python

"""Streaming clustering of time-series windows."""
```

## src/stream_ts_clustering/algorithms/__init__.py

```python

"""Streaming clustering algorithms."""
```

## src/stream_ts_clustering/algorithms/base.py

```python

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClusterProbe:
    """Side-effect-free compatibility signal for an open expanding window."""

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
        """Update the model with one committed feature vector and return a label."""

    def probe(self, x: np.ndarray, timestamp: int = 0) -> ClusterProbe:
        """Estimate cluster ownership for an open candidate window without updating state."""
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
        """Commit exactly the candidate that produced ``probe``.

        This joins the boundary decision and cluster assignment: concrete
        algorithms can update the cluster selected by ``probe`` instead of
        re-clustering the same window from scratch after it is closed.
        """
        del probe
        return self.fit_predict_one(x, timestamp)

    def predict_label_without_update(self, x: np.ndarray) -> int:
        return -1

    @abstractmethod
    def reset(self) -> None:
        """Reset accumulated model state."""
```

## src/stream_ts_clustering/algorithms/clustream.py

```python

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import ClusterProbe, StreamClusterer


@dataclass
class MicroCluster:
    cluster_id: int
    n: int
    linear_sum: np.ndarray
    squared_sum: np.ndarray
    last_update: int

    @property
    def center(self) -> np.ndarray:
        return self.linear_sum / self.n

    @property
    def radius(self) -> float:
        if self.n <= 1:
            return 0.0
        variance = self.squared_sum / self.n - self.center**2
        return float(np.sqrt(np.maximum(variance, 0.0).sum()))

    def add(self, x: np.ndarray, timestamp: int) -> None:
        self.n += 1
        self.linear_sum += x
        self.squared_sum += x**2
        self.last_update = timestamp


@dataclass(frozen=True)
class MacroCluster:
    cluster_id: int
    center: np.ndarray
    weight: float


class CluStream(StreamClusterer):
    name = "CluStream"

    def __init__(
        self,
        max_micro_clusters: int = 32,
        radius_factor: float = 1.35,
        min_radius: float = 1.10,
        stale_after: int = 120,
        macro_rebuild_interval: int = 2,
        tentative_distance: float = 2.50,
        emit_micro_labels: bool = False,
    ) -> None:
        self.max_micro_clusters = max_micro_clusters
        self.radius_factor = radius_factor
        self.min_radius = min_radius
        self.stale_after = stale_after
        self.macro_rebuild_interval = max(1, macro_rebuild_interval)
        self.tentative_distance = float(tentative_distance)
        self.emit_micro_labels = bool(emit_micro_labels)
        self.microclusters: list[MicroCluster] = []
        self._next_id = 0
        self._next_macro_id = 0
        self._macro_cache: list[MacroCluster] = []
        self._macro_cache_signature: tuple[tuple[int, int, int], ...] | None = None

    def reset(self) -> None:
        self.microclusters = []
        self._next_id = 0
        self._next_macro_id = 0
        self._macro_cache = []
        self._macro_cache_signature = None


    def probe(self, x: np.ndarray, timestamp: int = 0) -> ClusterProbe:
        """Return CluStream compatibility for an open candidate window.

        This method is deliberately side-effect free. It lets the realtime window
        controller decide whether the current expanding window still fits the
        model before the segment is committed.
        """
        del timestamp
        x = np.asarray(x, dtype=float)
        if not self.microclusters:
            return ClusterProbe(
                label=0,
                compatible=True,
                score=0.0,
                distance=0.0,
                radius=max(self.min_radius, 1e-6),
                is_novel=False,
                is_noise=False,
            )
        nearest = self._nearest_cluster(x)
        distance = float(np.linalg.norm(x - nearest.center))
        threshold = max(self._absorption_threshold(nearest), 1e-6)
        score = distance / threshold
        if x.shape[0] >= 11:
            scale_idx = np.array([1, 3, 4, 6, 10], dtype=int)
            scale_distance = float(np.linalg.norm(x[scale_idx] - nearest.center[scale_idx]))
            score = max(score, scale_distance / max(threshold * 0.62, 1e-6))
            level_idx = np.array([0, 2], dtype=int)
            level_distance = float(np.linalg.norm(x[level_idx] - nearest.center[level_idx]))
            score = max(score, level_distance / max(threshold * 0.48, 1e-6))
        macro_label = int(nearest.cluster_id) if self.emit_micro_labels else self.predict_visible_label(x)
        soft_limit = 1.12 if len(self.microclusters) <= 2 else 1.05
        compatible = score <= soft_limit
        return ClusterProbe(
            label=int(macro_label),
            compatible=bool(compatible),
            score=float(score),
            distance=distance,
            radius=threshold,
            is_novel=bool(score > 1.35),
            is_noise=False,
        )

    def predict_label_without_update(self, x: np.ndarray) -> int:
        return self.predict_visible_label(np.asarray(x, dtype=float))

    def commit_from_probe(self, x: np.ndarray, timestamp: int, probe: ClusterProbe) -> int:
        """Update the CluStream structure selected by ``probe``.

        A committed window is not classified again after the controller closes it.
        If the side-effect-free probe assigned the window to an existing visible
        cluster, we update the nearest compatible microcluster and emit that same
        label. If the probe marked the window as novel/incompatible, CluStream
        creates a new microcluster as the algorithm-owned transition decision.
        """
        x = np.asarray(x, dtype=float)
        if not self.microclusters:
            created = self._create_cluster(x, timestamp)
            self._invalidate_macro_cache()
            if self.emit_micro_labels:
                return int(created.cluster_id)
            return self.predict_visible_label(x)

        if probe.compatible and probe.label != -1:
            nearest = self._nearest_cluster(x)
            nearest.add(x, timestamp)
            self._invalidate_macro_cache()
            return int(probe.label)

        nearest = self._nearest_cluster(x)
        distance = float(np.linalg.norm(x - nearest.center))
        threshold = self._absorption_threshold(nearest)
        if distance <= threshold:
            nearest.add(x, timestamp)
            self._invalidate_macro_cache()
            return int(nearest.cluster_id) if self.emit_micro_labels else self.predict_visible_label(x)

        level_distance = 0.0
        scale_distance = distance
        if x.shape[0] >= 11:
            level_idx = np.array([0, 2], dtype=int)
            scale_idx = np.array([1, 3, 4, 6, 10], dtype=int)
            level_distance = float(np.linalg.norm(x[level_idx] - nearest.center[level_idx]))
            scale_distance = float(np.linalg.norm(x[scale_idx] - nearest.center[scale_idx]))

        created = self._create_cluster(x, timestamp)
        if len(self.microclusters) > self.max_micro_clusters:
            self._reduce_microclusters(timestamp)
        self._invalidate_macro_cache()

        # A strong level/scale jump is emitted as a new online cluster immediately.
        # Weaker novelty is still stored as a microcluster, but the visible label is
        # allowed to come from the macro layer so that repeated high-variance pieces
        # of the same regime do not become a new label every time.
        if self.emit_micro_labels or level_distance >= 1.35 or scale_distance >= 3.10:
            return int(created.cluster_id)
        return self.predict_visible_label(x)

    def fit_predict_one(self, x: np.ndarray, timestamp: int) -> int:
        x = np.asarray(x, dtype=float)
        if not self.microclusters:
            created = self._create_cluster(x, timestamp)
            self._invalidate_macro_cache()
            return int(created.cluster_id) if self.emit_micro_labels else self.predict_visible_label(x)

        nearest = self._nearest_cluster(x)
        distance = float(np.linalg.norm(x - nearest.center))
        threshold = self._absorption_threshold(nearest)

        if distance <= threshold:
            nearest.add(x, timestamp)
            self._invalidate_macro_cache()
            return int(nearest.cluster_id) if self.emit_micro_labels else self.predict_visible_label(x)

        previous_macroclusters = self.macrocluster_centers()
        delayed_label = self._tentative_existing_label(x, previous_macroclusters, distance)
        created = self._create_cluster(x, timestamp)
        if len(self.microclusters) > self.max_micro_clusters:
            self._reduce_microclusters(timestamp)
        self._invalidate_macro_cache()
        if self.emit_micro_labels:
            return int(created.cluster_id)
        if delayed_label is not None:
            return delayed_label
        return self.predict_visible_label(x)


    def _tentative_existing_label(
        self,
        x: np.ndarray,
        previous_macroclusters: list[MacroCluster],
        distance_to_nearest_micro: float,
    ) -> int | None:
        """Delay weak novelty without changing past labels.

        A single expanding segment can be a transition fragment. If a new
        microcluster is only moderately far from the existing model, the current
        point is emitted as the nearest existing macrocluster while the
        microcluster is still kept internally. If later points support the new
        area, it becomes a normal visible cluster online.
        """
        if not previous_macroclusters:
            return None
        nearest_macro = min(
            previous_macroclusters,
            key=lambda cluster: float(np.linalg.norm(x - cluster.center)),
        )
        nearest_distance = float(np.linalg.norm(x - nearest_macro.center))
        if nearest_distance >= self.tentative_distance:
            return None
        if len(previous_macroclusters) >= 2:
            macro_centers = np.array([cluster.center for cluster in previous_macroclusters], dtype=float)
            pairwise = np.linalg.norm(macro_centers[:, None, :] - macro_centers[None, :, :], axis=2)
            nonzero = pairwise[pairwise > 1e-12]
            typical_macro_gap = float(np.median(nonzero)) if nonzero.size else 0.0
            if typical_macro_gap > 0.0 and nearest_distance >= typical_macro_gap * 0.52:
                return None
        if distance_to_nearest_micro >= self.tentative_distance * 0.95 and len(previous_macroclusters) >= 2:
            return None
        return int(nearest_macro.cluster_id)

    def predict_visible_label(self, x: np.ndarray) -> int:
        macroclusters = self.macrocluster_centers()
        if not macroclusters:
            return -1
        nearest = min(
            macroclusters,
            key=lambda cluster: float(np.linalg.norm(x - cluster.center)),
        )
        return int(nearest.cluster_id)

    def macrocluster_centers(self) -> list[MacroCluster]:
        """Collapse microclusters into macroclusters without a fixed upper limit.

        The number of macroclusters is selected from the current microcluster geometry.
        Labels are matched to the previous macro layout to avoid visual label switching.
        """
        if not self.microclusters:
            self._macro_cache = []
            self._macro_cache_signature = None
            return []

        signature = tuple(
            (cluster.cluster_id, cluster.n, cluster.last_update)
            for cluster in self.microclusters
        )
        if self._macro_cache_signature == signature:
            return list(self._macro_cache)

        centers = np.array([cluster.center for cluster in self.microclusters], dtype=float)
        weights = np.array([cluster.n for cluster in self.microclusters], dtype=float)
        max_k = len(self.microclusters)

        if max_k == 1:
            raw_macroclusters = [
                MacroCluster(
                    cluster_id=-1,
                    center=np.average(centers, axis=0, weights=weights),
                    weight=float(weights.sum()),
                )
            ]
        else:
            best_result: tuple[float, int, np.ndarray, np.ndarray] | None = None
            for k in range(1, max_k + 1):
                centroids, assignments, inertia = _weighted_kmeans(centers, weights, k)
                score = _macro_partition_score(centers, weights, assignments, inertia, k)
                if best_result is None or score > best_result[0]:
                    best_result = (score, k, centroids, assignments)

            assert best_result is not None
            _, k, centroids, assignments = best_result
            raw_macroclusters = []
            for cluster_index in range(k):
                mask = assignments == cluster_index
                if not np.any(mask):
                    continue
                raw_macroclusters.append(
                    MacroCluster(
                        cluster_id=-1,
                        center=centroids[cluster_index].copy(),
                        weight=float(weights[mask].sum()),
                    )
                )

        stable_macroclusters = self._assign_stable_macro_ids(raw_macroclusters)
        self._macro_cache = stable_macroclusters
        self._macro_cache_signature = signature
        return list(stable_macroclusters)

    def _assign_stable_macro_ids(self, raw_macroclusters: list[MacroCluster]) -> list[MacroCluster]:
        if not raw_macroclusters:
            return []
        if not self._macro_cache:
            assigned: list[MacroCluster] = []
            for raw in sorted(raw_macroclusters, key=lambda cluster: -cluster.weight):
                assigned.append(
                    MacroCluster(
                        cluster_id=self._next_macro_id,
                        center=raw.center,
                        weight=raw.weight,
                    )
                )
                self._next_macro_id += 1
            return sorted(assigned, key=lambda cluster: cluster.cluster_id)

        # Match new macrocenters to old macrocenters by the smallest geometric
        # movement first. This prevents ID stealing in sparse streams: when a
        # third macrocluster appears, an old stable macrocenter should keep its
        # ID if a raw center is still located on it, while the genuinely new
        # center receives a new ID. This is part of online label stability, not
        # a post-hoc correction of already emitted labels.
        reuse_limit = max(self.min_radius * 1.35, 1.5)
        raw_count = len(raw_macroclusters)
        old_clusters = list(self._macro_cache)
        pair_candidates: list[tuple[float, int, int]] = []
        for raw_index, raw in enumerate(raw_macroclusters):
            for old_index, old in enumerate(old_clusters):
                distance = float(np.linalg.norm(raw.center - old.center))
                if distance <= reuse_limit:
                    pair_candidates.append((distance, raw_index, old_index))
        pair_candidates.sort(key=lambda item: item[0])

        raw_to_old: dict[int, MacroCluster] = {}
        used_raw: set[int] = set()
        used_old: set[int] = set()
        for _distance, raw_index, old_index in pair_candidates:
            if raw_index in used_raw or old_index in used_old:
                continue
            raw_to_old[raw_index] = old_clusters[old_index]
            used_raw.add(raw_index)
            used_old.add(old_index)

        assigned: list[MacroCluster] = []
        for raw_index, raw in enumerate(raw_macroclusters):
            old = raw_to_old.get(raw_index)
            if old is None:
                cluster_id = self._next_macro_id
                self._next_macro_id += 1
            else:
                cluster_id = old.cluster_id
            assigned.append(MacroCluster(cluster_id=cluster_id, center=raw.center, weight=raw.weight))
        return sorted(assigned, key=lambda cluster: cluster.cluster_id)

    def _invalidate_macro_cache(self) -> None:
        self._macro_cache_signature = None

    def _create_cluster(self, x: np.ndarray, timestamp: int) -> MicroCluster:
        cluster = MicroCluster(
            cluster_id=self._next_id,
            n=1,
            linear_sum=x.copy(),
            squared_sum=x**2,
            last_update=timestamp,
        )
        self._next_id += 1
        self.microclusters.append(cluster)
        return cluster

    def _nearest_cluster(self, x: np.ndarray) -> MicroCluster:
        return min(self.microclusters, key=lambda mc: float(np.linalg.norm(x - mc.center)))

    def _absorption_threshold(self, cluster: MicroCluster) -> float:
        if cluster.n > 1:
            return min(
                max(self.min_radius, self.radius_factor * cluster.radius),
                self.min_radius * 1.45,
            )
        return max(self.min_radius * 0.95, 0.45)

    def _reduce_microclusters(self, timestamp: int) -> None:
        stale = [
            (index, cluster)
            for index, cluster in enumerate(self.microclusters)
            if timestamp - cluster.last_update >= self.stale_after
        ]
        if stale:
            stale.sort(key=lambda item: (item[1].n, item[1].last_update))
            self.microclusters.pop(stale[0][0])
            return
        if len(self.microclusters) < 2:
            return

        best_pair = (0, 1)
        best_distance = float("inf")
        for i in range(len(self.microclusters)):
            for j in range(i + 1, len(self.microclusters)):
                distance = float(np.linalg.norm(self.microclusters[i].center - self.microclusters[j].center))
                if distance < best_distance:
                    best_distance = distance
                    best_pair = (i, j)

        merge_limit = max(self.min_radius * 2.5, 0.75)
        if best_distance <= merge_limit:
            self._merge_pair(best_pair)
            return

        # Protect very recent weak clusters: they may represent a newly appearing regime.
        fresh_horizon = max(2, self.stale_after // 4)
        candidates = [
            idx for idx, cluster in enumerate(self.microclusters)
            if timestamp - cluster.last_update >= fresh_horizon
        ]
        if not candidates:
            candidates = list(range(len(self.microclusters)))
        removable_index = min(
            candidates,
            key=lambda idx: (
                self.microclusters[idx].n,
                self.microclusters[idx].last_update,
            ),
        )
        self.microclusters.pop(removable_index)

    def _merge_pair(self, pair: tuple[int, int]) -> None:
        i, j = pair
        first = self.microclusters[i]
        second = self.microclusters[j]
        merged = MicroCluster(
            cluster_id=min(first.cluster_id, second.cluster_id),
            n=first.n + second.n,
            linear_sum=first.linear_sum + second.linear_sum,
            squared_sum=first.squared_sum + second.squared_sum,
            last_update=max(first.last_update, second.last_update),
        )
        for index in sorted(pair, reverse=True):
            self.microclusters.pop(index)
        self.microclusters.append(merged)


def _macro_partition_score(
    points: np.ndarray,
    weights: np.ndarray,
    assignments: np.ndarray,
    inertia: float,
    k: int,
) -> float:
    if k <= 1:
        spread = float(np.sum(weights * np.linalg.norm(points - np.average(points, axis=0, weights=weights), axis=1)))
        return -0.05 * np.log1p(spread)

    if k == len(points) and len(points) <= 3:
        pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        nonzero = pairwise[pairwise > 1e-12]
        if nonzero.size == 0:
            return -0.25 * (k - 1)
        nearest = float(np.min(nonzero))
        median_distance = float(np.median(nonzero))
        if nearest < 0.42:
            return -0.30 * (k - 1)
        separation_balance = nearest / max(median_distance, 1e-6)
        # Expanding-window streams can have only two or three closed segments. In
        # that sparse regime a distance around 0.5-0.7 in the normalized feature
        # space is already meaningful; otherwise real two-regime cases are hidden
        # as one macrocluster. This is macro selection, not label postprocessing.
        absolute_separation = np.tanh(nearest / 0.70)
        entropy = _cluster_weight_entropy(weights, assignments)
        return float(0.72 * absolute_separation + 0.18 * separation_balance + 0.10 * entropy - 0.04 * (k - 1))

    silhouette = _weighted_silhouette_score(points, weights, assignments)
    entropy = _cluster_weight_entropy(weights, assignments)
    singleton_penalty = _separation_aware_singleton_penalty(points, assignments)
    inertia_penalty = 0.01 * np.log1p(max(inertia, 0.0))
    return float(
        silhouette
        + 0.04 * entropy
        - 0.30 * (k - 1)
        - 1.20 * singleton_penalty
        - 1.0 * inertia_penalty
    )


def _separation_aware_singleton_penalty(points: np.ndarray, assignments: np.ndarray) -> float:
    cluster_ids = sorted(set(int(label) for label in assignments))
    if len(cluster_ids) <= 1 or len(points) <= 2:
        return 0.0
    pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    nonzero = pairwise[pairwise > 1e-12]
    typical = float(np.median(nonzero)) if nonzero.size else 0.0
    penalty = 0.0
    for cluster_id in cluster_ids:
        mask = assignments == cluster_id
        if np.count_nonzero(mask) != 1:
            continue
        index = int(np.where(mask)[0][0])
        other_mask = ~mask
        if not np.any(other_mask):
            continue
        nearest = float(np.min(pairwise[index, other_mask]))
        if typical > 0.0 and nearest >= typical * 0.85:
            continue
        penalty += 0.65
    return penalty


def _weighted_farthest_initialization(
    points: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> np.ndarray:
    first_index = int(np.argmax(weights))
    centroids = [points[first_index].copy()]
    while len(centroids) < k:
        distances = np.min(
            np.linalg.norm(points[:, None, :] - np.array(centroids)[None, :, :], axis=2),
            axis=1,
        )
        score = distances * np.sqrt(weights)
        next_index = int(np.argmax(score))
        centroids.append(points[next_index].copy())
    return np.array(centroids, dtype=float)


def _weighted_kmeans(
    points: np.ndarray,
    weights: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if k <= 1:
        centroid = np.average(points, axis=0, weights=weights)
        distances = np.linalg.norm(points - centroid, axis=1)
        inertia = float(np.sum(weights * distances**2))
        return np.array([centroid], dtype=float), np.zeros(len(points), dtype=int), inertia

    centroids = _weighted_farthest_initialization(points, weights, k)
    assignments = np.zeros(len(points), dtype=int)
    for _ in range(12):
        distances = np.linalg.norm(points[:, None, :] - centroids[None, :, :], axis=2)
        new_assignments = np.argmin(distances, axis=1)
        if np.array_equal(assignments, new_assignments):
            break
        assignments = new_assignments
        for cluster_index in range(k):
            mask = assignments == cluster_index
            if np.any(mask):
                centroids[cluster_index] = np.average(points[mask], axis=0, weights=weights[mask])

    distances = np.linalg.norm(points - centroids[assignments], axis=1)
    inertia = float(np.sum(weights * distances**2))
    return centroids, assignments, inertia


def _weighted_silhouette_score(
    points: np.ndarray,
    weights: np.ndarray,
    assignments: np.ndarray,
) -> float:
    cluster_ids = sorted(set(int(label) for label in assignments))
    if len(cluster_ids) <= 1:
        return 0.0

    total_weight = float(weights.sum())
    if total_weight <= 1e-12:
        return 0.0

    pairwise_distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    silhouette_sum = 0.0
    for index, cluster_id in enumerate(assignments):
        same_mask = assignments == cluster_id
        same_mask[index] = False
        if np.count_nonzero(same_mask) == 0:
            continue
        same_weights = weights[same_mask]
        same_distances = pairwise_distances[index, same_mask]
        a = float(np.average(same_distances, weights=same_weights))

        b = float("inf")
        for other_cluster in cluster_ids:
            if other_cluster == cluster_id:
                continue
            other_mask = assignments == other_cluster
            if np.count_nonzero(other_mask) == 0:
                continue
            candidate = float(np.average(pairwise_distances[index, other_mask], weights=weights[other_mask]))
            if candidate < b:
                b = candidate

        if not np.isfinite(b):
            continue
        denom = max(a, b)
        silhouette = 0.0 if denom <= 1e-12 else (b - a) / denom
        silhouette_sum += silhouette * float(weights[index])

    return float(silhouette_sum / total_weight)


def _cluster_weight_entropy(weights: np.ndarray, assignments: np.ndarray) -> float:
    cluster_weights = np.array(
        [float(weights[assignments == cluster_id].sum()) for cluster_id in sorted(set(int(label) for label in assignments))],
        dtype=float,
    )
    total_weight = float(cluster_weights.sum())
    if total_weight <= 1e-12 or len(cluster_weights) <= 1:
        return 0.0
    probabilities = cluster_weights / total_weight
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    return float(entropy / np.log(len(cluster_weights)))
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


    def _outlier_would_promote_after_add(self, cluster: DensityMicroCluster, timestamp: int) -> bool:
        factor = 2.0 ** (-self.lambd * max(0, timestamp - cluster.last_update))
        projected_weight = cluster.weight * factor + 1.0
        if projected_weight < max(self.beta * self.mu, self.outlier_promote_weight):
            return False
        if timestamp - cluster.creation_time < self.outlier_promote_age:
            return False
        return True

    def probe(self, x: np.ndarray, timestamp: int = 0) -> ClusterProbe:

        """Return DenStream density compatibility without updating clusters."""
        x = np.asarray(x, dtype=float)
        if not self.p_microclusters and not self.o_microclusters:
            return ClusterProbe(
                label=0,
                compatible=True,
                score=0.0,
                distance=0.0,
                radius=max(self.epsilon * self.radius_tolerance, 1e-6),
                is_novel=False,
                is_noise=False,
            )

        p_tolerance = max(self.epsilon * self.radius_tolerance, 1e-6)
        o_tolerance = max(self.epsilon * self.outlier_radius_tolerance, 1e-6)

        nearest_p = self._nearest(self.p_microclusters, x)
        if nearest_p is not None:
            p_distance = float(np.linalg.norm(x - nearest_p.center))
            p_radius_after = nearest_p.radius_after_add(x, timestamp, self.lambd)
            p_score = max(p_distance / p_tolerance, p_radius_after / p_tolerance)
            if x.shape[0] >= 11:
                scale_idx = np.array([1, 3, 4, 6, 10], dtype=int)
                p_scale_distance = float(np.linalg.norm(x[scale_idx] - nearest_p.center[scale_idx]))
                p_score = max(p_score, p_scale_distance / max(p_tolerance * 0.65, 1e-6))
                level_idx = np.array([0, 2], dtype=int)
                p_level_distance = float(np.linalg.norm(x[level_idx] - nearest_p.center[level_idx]))
                p_score = max(p_score, p_level_distance / max(p_tolerance * 0.50, 1e-6))
            if p_score <= 1.08:
                return ClusterProbe(
                    label=int(nearest_p.cluster_id),
                    compatible=True,
                    score=float(p_score),
                    distance=p_distance,
                    radius=p_tolerance,
                    is_novel=False,
                    is_noise=False,
                )
        else:
            p_distance = float("inf")
            p_score = float("inf")

        nearest_o = self._nearest(self.o_microclusters, x)
        if nearest_o is not None:
            o_distance = float(np.linalg.norm(x - nearest_o.center))
            o_radius_after = nearest_o.radius_after_add(x, timestamp, self.lambd)
            o_score = max(o_distance / o_tolerance, o_radius_after / o_tolerance)
            if x.shape[0] >= 11:
                scale_idx = np.array([1, 3, 4, 6, 10], dtype=int)
                o_scale_distance = float(np.linalg.norm(x[scale_idx] - nearest_o.center[scale_idx]))
                o_score = max(o_score, o_scale_distance / max(o_tolerance * 0.70, 1e-6))
                level_idx = np.array([0, 2], dtype=int)
                o_level_distance = float(np.linalg.norm(x[level_idx] - nearest_o.center[level_idx]))
                o_score = max(o_score, o_level_distance / max(o_tolerance * 0.55, 1e-6))
            if o_score <= 1.05:
                return ClusterProbe(
                    label=int(nearest_o.cluster_id),
                    compatible=True,
                    score=float(o_score),
                    distance=o_distance,
                    radius=o_tolerance,
                    is_novel=False,
                    is_noise=False,
                )
        else:
            o_distance = float("inf")
            o_score = float("inf")

        if nearest_p is not None and p_distance <= o_distance:
            label = int(nearest_p.cluster_id)
            distance = p_distance
            score = p_score
            radius = p_tolerance
        elif nearest_o is not None:
            label = int(nearest_o.cluster_id)
            distance = o_distance
            score = o_score
            radius = o_tolerance
        else:
            label = -1
            distance = float("inf")
            score = float("inf")
            radius = p_tolerance

        is_noise = (
            self.emit_noise
            and self._seen_points >= self.min_points_before_noise
            and np.isfinite(score)
            and float(score) >= self.noise_score_threshold
        )
        return ClusterProbe(
            label=label if not is_noise else -1,
            compatible=False,
            score=float(score),
            distance=float(distance),
            radius=float(radius),
            is_novel=True,
            is_noise=bool(is_noise),
        )

    def predict_label_without_update(self, x: np.ndarray) -> int:
        return self.predict_visible_label(np.asarray(x, dtype=float), include_outliers=True)

    def commit_from_probe(self, x: np.ndarray, timestamp: int, probe: ClusterProbe) -> int:
        """Commit the density object identified by ``probe``.

        The realtime controller closes a window using DenStream's density probe.
        This method updates that same density object instead of doing a second,
        independent label decision after the window has already been closed.
        """
        x = np.asarray(x, dtype=float)
        self._seen_points += 1
        self._decay_all(timestamp)

        if not self.p_microclusters and not self.o_microclusters:
            created = DensityMicroCluster(
                cluster_id=self._next_id,
                weight=1.0,
                linear_sum=x.copy(),
                squared_sum=x**2,
                creation_time=timestamp,
                last_update=timestamp,
            )
            self._next_id += 1
            # The very first committed window defines the first confirmed density
            # region; treating it as p avoids meaningless initial noise in sparse
            # realtime streams.
            self.p_microclusters.append(created)
            return int(created.cluster_id)

        if probe.compatible and probe.label != -1:
            target = self._cluster_by_id(probe.label)
            if target is not None:
                target_was_outlier = target in self.o_microclusters
                target.add(x, timestamp, self.lambd)
                promoted = False
                if target_was_outlier and self._should_promote_outlier(target, timestamp):
                    self.o_microclusters.remove(target)
                    self.p_microclusters.append(target)
                    promoted = True
                self._periodic_prune(timestamp)
                return int(probe.label)

        nearest_p = self._nearest_mergeable(self.p_microclusters, x, timestamp)
        if nearest_p is not None:
            nearest_p.add(x, timestamp, self.lambd)
            self._periodic_prune(timestamp)
            return int(nearest_p.cluster_id)

        nearest_o = self._nearest_mergeable(
            self.o_microclusters,
            x,
            timestamp,
            radius_tolerance=self.outlier_radius_tolerance,
        )
        if nearest_o is not None:
            nearest_o.add(x, timestamp, self.lambd)
            promoted = False
            if self._should_promote_outlier(nearest_o, timestamp):
                self.o_microclusters.remove(nearest_o)
                self.p_microclusters.append(nearest_o)
                promoted = True
            self._periodic_prune(timestamp)
            return int(nearest_o.cluster_id)

        created = DensityMicroCluster(
            cluster_id=self._next_id,
            weight=1.0,
            linear_sum=x.copy(),
            squared_sum=x**2,
            creation_time=timestamp,
            last_update=timestamp,
        )
        self.o_microclusters.append(created)
        self._next_id += 1
        self._periodic_prune(timestamp)
        if probe.is_noise:
            return -1
        return int(created.cluster_id)

    def fit_predict_one(self, x: np.ndarray, timestamp: int) -> int:
        x = np.asarray(x, dtype=float)
        self._seen_points += 1
        self._decay_all(timestamp)

        nearest_p = self._nearest_mergeable(self.p_microclusters, x, timestamp)
        if nearest_p is not None:
            nearest_p.add(x, timestamp, self.lambd)
            self._periodic_prune(timestamp)
            return int(nearest_p.cluster_id)

        nearest_o = self._nearest_mergeable(
            self.o_microclusters,
            x,
            timestamp,
            radius_tolerance=self.outlier_radius_tolerance,
        )
        if nearest_o is not None:
            nearest_o.add(x, timestamp, self.lambd)
            promoted = False
            if self._should_promote_outlier(nearest_o, timestamp):
                self.o_microclusters.remove(nearest_o)
                self.p_microclusters.append(nearest_o)
                promoted = True
            self._periodic_prune(timestamp)
            if self._seen_points <= self.grace_period:
                return self._bootstrap_label(x)
            if promoted or self._seen_points <= self.min_points_before_noise:
                return int(nearest_o.cluster_id)
            if self.emit_noise:
                return -1
            return int(nearest_o.cluster_id)

        created = DensityMicroCluster(
            cluster_id=self._next_id,
            weight=1.0,
            linear_sum=x.copy(),
            squared_sum=x**2,
            creation_time=timestamp,
            last_update=timestamp,
        )
        self.o_microclusters.append(created)
        self._next_id += 1
        self._periodic_prune(timestamp)
        if self._seen_points <= self.grace_period:
            return self._bootstrap_label(x)
        if self._seen_points <= self.min_points_before_noise:
            return int(created.cluster_id)
        if self.emit_noise:
            return -1
        return int(created.cluster_id)

    def predict_visible_label(self, x: np.ndarray, include_outliers: bool = False) -> int:
        clusters = list(self.p_microclusters)
        if include_outliers:
            clusters.extend(self.o_microclusters)
        if not clusters:
            return -1
        nearest = min(
            clusters,
            key=lambda cluster: float(np.linalg.norm(x - cluster.center)),
        )
        distance = float(np.linalg.norm(x - nearest.center))
        if self.emit_noise and distance > self.epsilon * self.radius_tolerance:
            return -1
        return int(nearest.cluster_id)

    def _cluster_by_id(self, cluster_id: int) -> DensityMicroCluster | None:
        for cluster in self.p_microclusters + self.o_microclusters:
            if int(cluster.cluster_id) == int(cluster_id):
                return cluster
        return None

    def _nearest(
        self, clusters: list[DensityMicroCluster], x: np.ndarray
    ) -> DensityMicroCluster | None:
        if not clusters:
            return None
        return min(clusters, key=lambda mc: float(np.linalg.norm(x - mc.center)))

    def _nearest_mergeable(
        self,
        clusters: list[DensityMicroCluster],
        x: np.ndarray,
        timestamp: int,
        radius_tolerance: float | None = None,
    ) -> DensityMicroCluster | None:
        ordered = sorted(clusters, key=lambda mc: float(np.linalg.norm(x - mc.center)))
        tolerance = self.epsilon * (self.radius_tolerance if radius_tolerance is None else radius_tolerance)
        for cluster in ordered:
            center_distance = float(np.linalg.norm(x - cluster.center))
            # In sparse expanding-window streams, the classic radius-after-add test can
            # merge two distant singleton windows because the new two-point radius is
            # only half their center distance. The additional center-distance gate keeps
            # DenStream density-based while preventing regime shifts from being swallowed
            # by the first cluster.
            if center_distance > tolerance:
                continue
            if cluster.radius_after_add(x, timestamp, self.lambd) <= tolerance:
                return cluster
        return None

    def _decay_all(self, timestamp: int) -> None:
        for cluster in self.p_microclusters + self.o_microclusters:
            cluster.decay_to(timestamp, self.lambd)

    def _periodic_prune(self, timestamp: int) -> None:
        if self.prune_interval <= 0 or self._seen_points % self.prune_interval != 0:
            return
        self.o_microclusters = [
            cluster
            for cluster in self.o_microclusters
            if cluster.weight >= self._outlier_weight_threshold(timestamp, cluster.creation_time)
        ]
        self.p_microclusters = [
            cluster for cluster in self.p_microclusters if cluster.weight >= self.beta * self.mu
        ]

    def _outlier_weight_threshold(self, timestamp: int, creation_time: int) -> float:
        if self.lambd <= 0:
            return self.beta * self.mu
        tp = max(1, self.prune_interval)
        denominator = 2.0 ** (-self.lambd * tp) - 1.0
        if abs(denominator) < 1e-12:
            return self.beta * self.mu
        age = max(0, timestamp - creation_time + tp)
        numerator = 2.0 ** (-self.lambd * age) - 1.0
        return float(min(self.beta * self.mu, numerator / denominator))

    def _bootstrap_label(self, x: np.ndarray) -> int:
        if self.p_microclusters:
            return self.predict_visible_label(x, include_outliers=False)
        if self.o_microclusters:
            nearest = min(
                self.o_microclusters,
                key=lambda cluster: float(np.linalg.norm(x - cluster.center)),
            )
            return int(nearest.cluster_id)
        return 0

    def finalize(self) -> None:
        """Keep DenStream online semantics at the end of the stream.

        Outlier clusters are no longer promoted only because the stream ended; promotion
        must happen during online processing after enough supporting windows arrive.
        """
        return

    def _should_promote_outlier(self, cluster: DensityMicroCluster, timestamp: int) -> bool:
        if cluster.weight < max(self.beta * self.mu, self.outlier_promote_weight):
            return False
        if timestamp - cluster.creation_time < self.outlier_promote_age:
            return False
        return True
```

## src/stream_ts_clustering/data_loader.py

```python

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


@dataclass(frozen=True)
class TimeSeriesDataset:
    labels: np.ndarray
    series: np.ndarray


@dataclass(frozen=True)
class StreamSignal:
    signal: np.ndarray
    source_labels: np.ndarray
    series_ranges: list[tuple[int, int]]
    reference_signal: np.ndarray | None = None


@dataclass(frozen=True)
class SyntheticDatasetSpec:
    key: str
    name: str


@dataclass(frozen=True)
class UciStreamSpec:
    key: str
    name: str
    url: str


def load_ucr_tsv(path: str | Path) -> TimeSeriesDataset:
    """Р вЂ”Р В°Р С–РЎР‚РЎС“Р В·Р С‘РЎвЂљРЎРЉ UCR-style TSV/TXT, Р С–Р Т‘Р Вµ РЎРѓРЎвЂљР С•Р В»Р В±Р ВµРЎвЂ  0 РІР‚вЂќ Р С”Р В»Р В°РЎРѓРЎРѓ, Р В° Р Т‘Р В°Р В»РЎРЉРЎв‚¬Р Вµ Р С‘Р Т‘РЎвЂРЎвЂљ РЎР‚РЎРЏР Т‘."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    delimiter = "\t" if path.suffix.lower() == ".tsv" else None
    data = np.loadtxt(path, delimiter=delimiter)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected UCR TSV with at least 2 columns: {path}")

    return TimeSeriesDataset(labels=data[:, 0].astype(int), series=data[:, 1:].astype(float))


def load_univariate_csv_stream(
    path: str | Path,
    value_column: str = "value",
    max_points: int | None = None,
) -> StreamSignal:
    """Р вЂ”Р В°Р С–РЎР‚РЎС“Р В·Р С‘РЎвЂљРЎРЉ Р Р…Р ВµР С—РЎР‚Р ВµРЎР‚РЎвЂ№Р Р†Р Р…РЎвЂ№Р в„– Р С•Р Т‘Р Р…Р С•Р СР ВµРЎР‚Р Р…РЎвЂ№Р в„– CSV-Р С—Р С•РЎвЂљР С•Р С” РЎРѓ Р В·Р В°Р С–Р С•Р В»Р С•Р Р†Р С”Р С•Р С Р С‘ Р С•Р Т‘Р Р…Р С‘Р С РЎРѓРЎвЂљР С•Р В»Р В±РЎвЂ Р С•Р С."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    values: np.ndarray | None = None
    try:
        data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if getattr(data, "dtype", None) is not None and data.dtype.names and value_column in data.dtype.names:
            values = np.asarray(data[value_column], dtype=float)
    except Exception:
        values = None

    if values is None:
        raw = np.genfromtxt(path, delimiter=",", dtype=str, encoding="utf-8")
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.shape[1] < 2:
            raise ValueError(f"CSV stream must contain at least two columns: {path}")
        try:
            values = np.asarray(raw[:, 1], dtype=float)
        except ValueError:
            if len(raw) <= 1:
                raise ValueError(f"CSV stream is too short: {path}")
            values = np.asarray(raw[1:, 1], dtype=float)

    finite_mask = np.isfinite(values)
    if not np.all(finite_mask):
        values = values[finite_mask]
    if len(values) < 2:
        raise ValueError(f"CSV stream is too short: {path}")

    if max_points is not None and max_points > 0 and len(values) > max_points:
        values = values[:max_points]

    return StreamSignal(
        signal=values,
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


SYNTHETIC_DATASETS = [
    # Р вЂР В°Р В·Р С•Р Р†РЎвЂ№Р Вµ РЎРѓРЎвЂ Р ВµР Р…Р В°РЎР‚Р С‘Р С‘ РЎРѓР С• РЎРѓР СР ВµР Р…Р С•Р в„– Р С•Р Т‘Р Р…Р С•Р С–Р С• РЎР‚Р ВµР В¶Р С‘Р СР В°.
    SyntheticDatasetSpec("mean_shift", "Synthetic Mean Shift"),
    SyntheticDatasetSpec("variance_shift", "Synthetic Variance Shift"),
    SyntheticDatasetSpec("amplitude_shift", "Synthetic Amplitude Shift"),
    SyntheticDatasetSpec("graph_1", "Synthetic Graph 1"),
    SyntheticDatasetSpec("graph_2", "Synthetic Graph 2"),
    SyntheticDatasetSpec("graph_3", "Synthetic Graph 3"),
    # Р РЋР В»Р С•Р В¶Р Р…РЎвЂ№Р Вµ РЎРѓРЎвЂ Р ВµР Р…Р В°РЎР‚Р С‘Р С‘ РЎРѓ Р Р…Р ВµРЎРѓР С”Р С•Р В»РЎРЉР С”Р С‘Р СР С‘ Р С—Р ВµРЎР‚Р ВµРЎвЂ¦Р С•Р Т‘Р В°Р СР С‘.
    SyntheticDatasetSpec("mixed_regime", "Synthetic Mixed Regime"),
    SyntheticDatasetSpec("parametric_regime", "Synthetic Parametric Regime"),
]


def list_synthetic_dataset_specs() -> list[SyntheticDatasetSpec]:
    return list(SYNTHETIC_DATASETS)


def list_synthetic_validation_dataset_specs() -> list[SyntheticDatasetSpec]:
    return [
        spec
        for spec in SYNTHETIC_DATASETS
        if spec.key not in {
            "graph_1",
            "amplitude_shift",
            "mixed_regime",
            "parametric_regime",
        }
    ]


def make_synthetic_segmentation_stream(
    dataset_key: str,
    segment_length: int = 100,
    noise_seed: int | None = None,
) -> StreamSignal:
    """Р СџР С•РЎРѓРЎвЂљРЎР‚Р С•Р С‘РЎвЂљРЎРЉ Р С•Р Т‘Р С‘Р Р… synthetic-РЎРѓР С‘Р С–Р Р…Р В°Р В» Р С—Р С•Р Т‘ Р Р†РЎвЂ№Р В±РЎР‚Р В°Р Р…Р Р…РЎвЂ№Р в„– РЎРѓРЎвЂ Р ВµР Р…Р В°РЎР‚Р С‘Р в„– РЎРѓР СР ВµР Р…РЎвЂ№ РЎР‚Р ВµР В¶Р С‘Р СР В°."""
    if segment_length < 100:
        raise ValueError("segment_length must be at least 100")

    rng = np.random.default_rng(noise_seed)
    t = np.arange(segment_length, dtype=float)
    split_a = segment_length // 2
    split_b = segment_length // 3
    split_c = 2 * segment_length // 3
    base_period = max(12.0, segment_length / 8.0)

    def sine(period: float, amplitude: float = 1.0, offset: float = 0.0) -> np.ndarray:
        return offset + amplitude * np.sin(2.0 * np.pi * t / period)

    if dataset_key == "mean_shift":
        # Р СљР ВµР Р…РЎРЏР ВµРЎвЂљРЎРѓРЎРЏ РЎвЂљР С•Р В»РЎРЉР С”Р С• РЎРѓРЎР‚Р ВµР Т‘Р Р…Р С‘Р в„– РЎС“РЎР‚Р С•Р Р†Р ВµР Р…РЎРЉ, РЎвЂћР С•РЎР‚Р СР В° РЎРѓР С‘Р Р…РЎС“РЎРѓР В° РЎРѓР С•РЎвЂ¦РЎР‚Р В°Р Р…РЎРЏР ВµРЎвЂљРЎРѓРЎРЏ.
        signal = sine(base_period, amplitude=2.5)
        signal[:split_a] += rng.normal(0.0, 0.06, size=split_a)
        signal[split_a:] += 3.1 + rng.normal(0.0, 0.04, size=segment_length - split_a)
        source_labels = np.concatenate(
            [
                np.zeros(split_a, dtype=int),
                np.ones(segment_length - split_a, dtype=int),
            ]
        )
    elif dataset_key == "variance_shift":
        # Р СљР ВµР Р…РЎРЏР ВµРЎвЂљРЎРѓРЎРЏ Р Т‘Р С‘РЎРѓР С—Р ВµРЎР‚РЎРѓР С‘РЎРЏ: Р С—Р С•РЎРѓР В»Р Вµ Р С–РЎР‚Р В°Р Р…Р С‘РЎвЂ РЎвЂ№ РЎв‚¬РЎС“Р С РЎРѓРЎвЂљР В°Р Р…Р С•Р Р†Р С‘РЎвЂљРЎРѓРЎРЏ Р В·Р В°Р СР ВµРЎвЂљР Р…Р С• РЎРѓР С‘Р В»РЎРЉР Р…Р ВµР Вµ.
        signal = sine(max(12.0, segment_length / 10.0), amplitude=1.4)
        signal[:split_a] += rng.normal(0.0, 0.04, size=split_a)
        signal[split_a:] += rng.normal(0.0, 0.9, size=segment_length - split_a)
        source_labels = np.concatenate(
            [
                np.zeros(split_a, dtype=int),
                np.ones(segment_length - split_a, dtype=int),
            ]
        )
    elif dataset_key == "amplitude_shift":
        # Р В§Р В°РЎРѓРЎвЂљР С•РЎвЂљР В° Р Р…Р Вµ Р СР ВµР Р…РЎРЏР ВµРЎвЂљРЎРѓРЎРЏ, Р Р…Р С• Р В°Р СР С—Р В»Р С‘РЎвЂљРЎС“Р Т‘Р В° РЎРѓРЎвЂљР В°Р Р…Р С•Р Р†Р С‘РЎвЂљРЎРѓРЎРЏ Р Р†РЎвЂ№РЎв‚¬Р Вµ.
        signal = np.empty(segment_length, dtype=float)
        signal[:split_a] = 1.0 * np.sin(2.0 * np.pi * t[:split_a] / base_period) + rng.normal(
            0.0,
            0.10,
            size=split_a,
        )
        signal[split_a:] = 5.5 * np.sin(2.0 * np.pi * t[split_a:] / base_period) + rng.normal(
            0.0,
            0.06,
            size=segment_length - split_a,
        )
        source_labels = np.concatenate(
            [
                np.zeros(split_a, dtype=int),
                np.ones(segment_length - split_a, dtype=int),
            ]
        )
    elif dataset_key == "graph_1":
        mean_shift = np.where(t >= 50.0, 18.0, 0.0)
        reference_signal = (
            0.12 * t
            + 5.0 * np.sin(2.0 * np.pi * t / 35.0)
            + 2.5 * np.sin(2.0 * np.pi * t / 2.0)
            + mean_shift
        )
        signal = reference_signal + rng.normal(0.0, 2.0, size=segment_length)
        source_labels = np.zeros(segment_length, dtype=int)
        source_labels[t >= 50.0] = 1
    elif dataset_key == "graph_2":
        # Three regimes: near-flat baseline, a clearly visible middle burst,
        # then a separate upward-trending regime. The burst is limited to
        # samples 40..60 so it is a regime, not a tail leaking into regime 3.
        middle_mask = (t >= 40.0) & (t < 70.0)
        spike_up = np.where(middle_mask, 5.2 * np.exp(-(t - 40.0) / 6.0), 0.0)
        spike_down = np.where(middle_mask & (t >= 49.0), -3.5 * np.exp(-(t - 49.0) / 6.5), 0.0)
        middle_oscillation = np.where(
            middle_mask,
            0.90 * np.sin(2.0 * np.pi * (t - 40.0) / 6.0),
            0.0,
        )
        trend = np.where(t >= 70.0, 3.2 + 0.300 * (t - 70.0), 0.0)
        signal = 21.0 + spike_up + spike_down + middle_oscillation + trend + rng.normal(0.0, 0.08, size=segment_length)
        source_labels = np.zeros(segment_length, dtype=int)
        source_labels[t >= 40.0] = 1
        source_labels[t >= 70.0] = 2
    elif dataset_key == "graph_3":
        signal = np.empty(segment_length, dtype=float)
        first_regime = t < 20.0
        signal[first_regime] = 25.0 - 0.15 * t[first_regime] + rng.normal(0.0, 2.5, size=int(first_regime.sum()))
        signal[~first_regime] = 19.2 + rng.normal(0.0, 0.25, size=int((~first_regime).sum()))
        source_labels = np.zeros(segment_length, dtype=int)
        source_labels[~first_regime] = 1
    elif dataset_key == "mixed_regime":
        # Р вЂ”Р Т‘Р ВµРЎРѓРЎРЉ РЎРѓР С•Р В±РЎР‚Р В°Р Р…РЎвЂ№ РЎРѓРЎР‚Р В°Р В·РЎС“ Р Р…Р ВµРЎРѓР С”Р С•Р В»РЎРЉР С”Р С• РЎвЂљР С‘Р С—Р С•Р Р† Р С‘Р В·Р СР ВµР Р…Р ВµР Р…Р С‘Р в„–, РЎвЂЎРЎвЂљР С•Р В±РЎвЂ№ Р С—РЎР‚Р С•Р Р†Р ВµРЎР‚Р С‘РЎвЂљРЎРЉ
        # РЎС“РЎРѓРЎвЂљР С•Р в„–РЎвЂЎР С‘Р Р†Р С•РЎРѓРЎвЂљРЎРЉ РЎРѓР ВµР С–Р СР ВµР Р…РЎвЂљР В°РЎвЂ Р С‘Р С‘ Р С‘ Р С”Р В»Р В°РЎРѓРЎвЂљР ВµРЎР‚Р С‘Р В·Р В°РЎвЂ Р С‘Р С‘ Р Р…Р В° Р В±Р С•Р В»Р ВµР Вµ РЎРѓР В»Р С•Р В¶Р Р…Р С•Р в„– Р С”Р В°РЎР‚РЎвЂљР С‘Р Р…Р Вµ.
        signal = np.empty(segment_length, dtype=float)
        split_b = segment_length // 3
        split_c = 2 * segment_length // 3
        signal[:split_b] = 0.95 * np.sin(2.0 * np.pi * t[:split_b] / max(7.0, segment_length / 14.0)) + rng.normal(0.0, 0.08, size=split_b)
        signal[split_b:split_c] = 3.5 * np.sin(
            2.0 * np.pi * t[split_b:split_c] / max(5.0, segment_length / 22.0)
        ) + 1.4 + rng.normal(0.0, 0.24, size=split_c - split_b)
        signal[split_c:] = 1.6 * np.sin(2.0 * np.pi * t[split_c:] / max(4.5, segment_length / 24.0)) - 0.9 + rng.normal(0.0, 0.30, size=segment_length - split_c)
        source_labels = np.concatenate(
            [
                np.zeros(split_b, dtype=int),
                np.ones(split_c - split_b, dtype=int),
                np.full(segment_length - split_c, 2, dtype=int),
            ]
        )
    elif dataset_key == "parametric_regime":
        # Р СћРЎР‚Р С‘ РЎС“РЎвЂЎР В°РЎРѓРЎвЂљР С”Р В° РЎРѓ РЎР‚Р В°Р В·Р Р…РЎвЂ№Р СР С‘ Р С—Р В°РЎР‚Р В°Р СР ВµРЎвЂљРЎР‚Р В°Р СР С‘ A(t), mu(t), T(t) Р С‘ sigma(t).
        mu = np.concatenate(
            [
                np.zeros(split_b, dtype=float),
                np.full(split_c - split_b, 8.0, dtype=float),
                np.full(segment_length - split_c, -4.0, dtype=float),
            ]
        )
        amplitude = np.concatenate(
            [
                np.full(split_b, 0.9, dtype=float),
                np.full(split_c - split_b, 0.5, dtype=float),
                np.full(segment_length - split_c, 1.4, dtype=float),
            ]
        )
        period = np.concatenate(
            [
                np.full(split_b, max(5.0, segment_length / 22.0), dtype=float),
                np.full(split_c - split_b, max(4.0, segment_length / 28.0), dtype=float),
                np.full(segment_length - split_c, max(7.0, segment_length / 16.0), dtype=float),
            ]
        )
        sigma = np.concatenate(
            [
                np.full(split_b, 0.18, dtype=float),
                np.full(split_c - split_b, 0.38, dtype=float),
                np.full(segment_length - split_c, 0.30, dtype=float),
            ]
        )
        signal = amplitude * np.sin(2.0 * np.pi * t / period) + mu + rng.normal(0.0, sigma)
        source_labels = np.concatenate(
            [
                np.zeros(split_b, dtype=int),
                np.ones(split_c - split_b, dtype=int),
                np.full(segment_length - split_c, 2, dtype=int),
            ]
        )
    else:
        raise ValueError(f"Unsupported synthetic dataset: {dataset_key}")

    return StreamSignal(
        signal=np.asarray(signal, dtype=float),
        source_labels=source_labels,
        series_ranges=[(0, segment_length)],
        reference_signal=np.asarray(reference_signal, dtype=float) if dataset_key == "graph_1" else None,
    )


UCI_STREAMS = {
    "gas_drift": UciStreamSpec(
        key="gas_drift",
        name="Gas Sensor Array Drift at Different Concentrations",
        url="https://archive.ics.uci.edu/static/public/270/gas%2Bsensor%2Barray%2Bdrift%2Bdataset%2Bat%2Bdifferent%2Bconcentrations.zip",
    ),
    "air_quality": UciStreamSpec(
        key="air_quality",
        name="Air Quality",
        url="https://archive.ics.uci.edu/static/public/387/air%2Bquality.zip",
    ),
    "electricity_load": UciStreamSpec(
        key="electricity_load",
        name="ElectricityLoadDiagrams20112014",
        url="https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
    ),
}


def load_uci_stream(dataset_source: str | Path, max_points: int | None = None) -> StreamSignal:
    path = Path(dataset_source)
    if path.exists():
        return _load_local_uci_stream(path, max_points=max_points)
    if str(dataset_source) == "har":
        return _load_har_stream(max_points=max_points)
    if str(dataset_source) == "mex":
        return _load_mex_stream(max_points=max_points)
    if str(dataset_source) == "gas_drift":
        return _load_gas_drift_stream(max_points=max_points)
    if str(dataset_source) == "air_quality":
        return _load_air_quality_stream(max_points=max_points)
    if str(dataset_source) == "electricity_load":
        return _load_electricity_load_stream(max_points=max_points)
    raise ValueError(f"Unsupported UCI dataset: {dataset_source}")


def _load_local_uci_stream(path: Path, max_points: int | None = None) -> StreamSignal:
    parts = {part.lower() for part in path.parts}
    normalized = path.as_posix().lower()
    if "uci har dataset" in parts:
        return _load_har_stream_from_directory(path, max_points=max_points)
    if "mex" in parts:
        return _load_mex_stream_from_directory(path, max_points=max_points)
    if path.is_dir() or "gas_drift" in normalized or path.suffix.lower() == ".dat":
        return _load_gas_drift_from_directory(path, max_points=max_points)
    if "airquality" in normalized or path.suffix.lower() == ".csv":
        return _load_air_quality_from_csv(path, max_points=max_points)
    if "ld2011_2014" in normalized or path.suffix.lower() == ".txt":
        return _load_electricity_load_from_txt(path, max_points=max_points)
    raise ValueError(f"Unsupported local UCI dataset path: {path}")


def _load_gas_drift_from_directory(directory: Path, max_points: int | None = None) -> StreamSignal:
    if directory.is_file():
        batch_paths = [directory]
    else:
        batch_paths = sorted(directory.glob("batch*.dat"), key=_batch_sort_key)
        if not batch_paths:
            batch_paths = sorted(directory.glob("*.dat"), key=_batch_sort_key)
    values: list[float] = []
    for batch_path in batch_paths:
        with batch_path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parsed = _parse_numeric_tokens(line)
                if len(parsed) < 2:
                    continue
                values.append(float(np.mean(parsed[1:])))
                if max_points is not None and max_points > 0 and len(values) >= max_points:
                    return StreamSignal(
                        signal=np.asarray(values, dtype=float),
                        source_labels=np.zeros(len(values), dtype=int),
                        series_ranges=[(0, len(values))],
                    )
    if len(values) < 2:
        raise ValueError("Gas drift stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _load_air_quality_from_csv(path: Path, max_points: int | None = None) -> StreamSignal:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    values: list[float] = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader, None)
        if not header:
            raise ValueError("Air Quality file has no header")
        selected_column = _find_first_column(
            header,
            [
                "PT08.S1(CO)",
                "PT08.S2(NMHC)",
                "PT08.S3(NOx)",
                "PT08.S4(NO2)",
                "PT08.S5(O3)",
            ],
        )
        if selected_column is None:
            selected_column = _first_numeric_column(header)
        for row in reader:
            if selected_column >= len(row):
                continue
            value = _parse_float(row[selected_column])
            if value is None or value == -200:
                continue
            values.append(value)
            if max_points is not None and max_points > 0 and len(values) >= max_points:
                break
    if len(values) < 2:
        raise ValueError("Air Quality stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _load_electricity_load_from_txt(path: Path, max_points: int | None = None) -> StreamSignal:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    values: list[float] = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader, None)
        if not header:
            raise ValueError("Electricity load file has no header")
        for row in reader:
            numeric = [_parse_float(item) for item in row[1:]]
            numeric_values = [value for value in numeric if value is not None]
            if not numeric_values:
                continue
            values.append(float(np.mean(numeric_values)))
            if max_points is not None and max_points > 0 and len(values) >= max_points:
                break
    if len(values) < 2:
        raise ValueError("Electricity load stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _load_har_stream(max_points: int | None = None) -> StreamSignal:
    root = Path("datasets") / "UCI" / "har" / "UCI HAR Dataset"
    return _load_har_stream_from_directory(root, max_points=max_points)


def _load_har_stream_from_directory(path: Path, max_points: int | None = None) -> StreamSignal:
    root = path
    if root.is_file():
        root = root.parent
    if root.name != "UCI HAR Dataset" and (root / "UCI HAR Dataset").exists():
        root = root / "UCI HAR Dataset"
    if not root.exists():
        raise FileNotFoundError(f"Dataset not found: {root}")

    def load_split(split: str) -> tuple[np.ndarray, np.ndarray]:
        label_path = root / split / f"y_{split}.txt"
        axis_paths = [
            root / split / "Inertial Signals" / f"body_acc_{axis}_{split}.txt"
            for axis in ("x", "y", "z")
        ]
        if not label_path.exists() or not all(axis_path.exists() for axis_path in axis_paths):
            raise FileNotFoundError(f"HAR split is incomplete: {split}")

        labels = np.loadtxt(label_path, dtype=int)
        axes = [np.loadtxt(axis_path) for axis_path in axis_paths]
        axes = [axis if axis.ndim == 2 else axis.reshape(1, -1) for axis in axes]
        # Keep more of the three-axis movement energy than a plain mean would.
        # Each row is a 128-sample inertial window, so the scalar stream is the
        # per-window magnitude energy with a small variability term.
        magnitude = np.sqrt(axes[0] ** 2 + axes[1] ** 2 + axes[2] ** 2)
        signal = magnitude.mean(axis=1) + 0.25 * magnitude.std(axis=1)
        return signal.astype(float), labels.astype(int)

    train_signal, train_labels = load_split("train")
    test_signal, test_labels = load_split("test")
    signal = np.concatenate([train_signal, test_signal])
    source_labels = np.concatenate([train_labels, test_labels])

    if max_points is not None and max_points > 0 and len(signal) > max_points:
        signal = signal[:max_points]
        source_labels = source_labels[:max_points]

    return StreamSignal(
        signal=np.asarray(signal, dtype=float),
        source_labels=np.asarray(source_labels, dtype=int),
        series_ranges=[(0, len(signal))],
    )


def _load_mex_stream(max_points: int | None = None) -> StreamSignal:
    root = Path("datasets") / "UCI" / "mex" / "act"
    return _load_mex_stream_from_directory(root, max_points=max_points)


def _load_mex_stream_from_directory(path: Path, max_points: int | None = None) -> StreamSignal:
    root = path
    if root.is_file():
        root = root.parent
    if root.name.lower() != "act" and (root / "act").exists():
        root = root / "act"
    if not root.exists():
        raise FileNotFoundError(f"Dataset not found: {root}")

    files = [p for p in root.rglob("*.csv") if p.is_file()]
    if not files:
        raise ValueError(f"No CSV files found in {root}")

    grouped: dict[int, list[Path]] = {}
    for csv_path in files:
        match = re.match(r"(\d+)_act_", csv_path.name)
        if not match:
            continue
        exercise_label = int(match.group(1))
        grouped.setdefault(exercise_label, []).append(csv_path)

    selected_files: list[tuple[int, Path]] = []
    for exercise_label in sorted(grouped):
        selected_files.append((exercise_label, sorted(grouped[exercise_label], key=lambda p: (p.parent.as_posix(), p.name))[0]))
    if not selected_files:
        raise ValueError(f"No exercise files found in {root}")

    per_file_limit = None
    if max_points is not None and max_points > 0:
        per_file_limit = max(50, max_points // len(selected_files))

    values: list[float] = []
    labels: list[int] = []
    for exercise_label, csv_path in selected_files:
        with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            reader = csv.reader(handle)
            used_from_file = 0
            for row in reader:
                numeric = [_parse_float(item) for item in row[1:]]
                numeric_values = [value for value in numeric if value is not None]
                if not numeric_values:
                    continue
                values.append(float(np.sqrt(np.mean(np.square(numeric_values)))))
                labels.append(exercise_label)
                used_from_file += 1
                if max_points is not None and max_points > 0 and len(values) >= max_points:
                    return StreamSignal(
                        signal=np.asarray(values, dtype=float),
                        source_labels=np.asarray(labels, dtype=int),
                        series_ranges=[(0, len(values))],
                    )
                if per_file_limit is not None and used_from_file >= per_file_limit:
                    break
    if len(values) < 2:
        raise ValueError("MEx stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.asarray(labels, dtype=int),
        series_ranges=[(0, len(values))],
    )


def _download_uci_zip(spec: UciStreamSpec) -> Path:
    cache_dir = Path("datasets") / "downloads"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.key}.zip"
    if not cache_path.exists():
        urlretrieve(spec.url, cache_path)
    return cache_path


def _load_gas_drift_stream(max_points: int | None = None) -> StreamSignal:
    spec = UCI_STREAMS["gas_drift"]
    zip_path = _download_uci_zip(spec)
    values: list[float] = []
    with zipfile.ZipFile(zip_path) as archive:
        batch_names = sorted(
            [name for name in archive.namelist() if name.lower().endswith(".dat")],
            key=_batch_sort_key,
        )
        for batch_name in batch_names:
            with archive.open(batch_name) as handle:
                text = io.TextIOWrapper(handle, encoding="utf-8", errors="ignore")
                for line in text:
                    parsed = _parse_numeric_tokens(line)
                    if len(parsed) < 2:
                        continue
                    values.append(float(np.mean(parsed[1:])))
                    if max_points is not None and max_points > 0 and len(values) >= max_points:
                        return StreamSignal(
                            signal=np.asarray(values, dtype=float),
                            source_labels=np.zeros(len(values), dtype=int),
                            series_ranges=[(0, len(values))],
                        )
    if len(values) < 2:
        raise ValueError("Gas drift stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _load_air_quality_stream(max_points: int | None = None) -> StreamSignal:
    spec = UCI_STREAMS["air_quality"]
    zip_path = _download_uci_zip(spec)
    with zipfile.ZipFile(zip_path) as archive:
        member_name = _first_member_with_suffix(archive, (".csv", ".txt"))
        with archive.open(member_name) as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8", errors="ignore")
            reader = csv.reader(text, delimiter=";")
            header = next(reader, None)
            if not header:
                raise ValueError("Air Quality archive has no header")
            selected_column = _find_first_column(
                header,
                [
                    "PT08.S1(CO)",
                    "PT08.S2(NMHC)",
                    "PT08.S3(NOx)",
                    "PT08.S4(NO2)",
                    "PT08.S5(O3)",
                ],
            )
            if selected_column is None:
                selected_column = _first_numeric_column(header)

            values: list[float] = []
            for row in reader:
                if selected_column >= len(row):
                    continue
                value = _parse_float(row[selected_column])
                if value is None or value == -200:
                    continue
                values.append(value)
                if max_points is not None and max_points > 0 and len(values) >= max_points:
                    break
    if len(values) < 2:
        raise ValueError("Air Quality stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _load_electricity_load_stream(max_points: int | None = None) -> StreamSignal:
    spec = UCI_STREAMS["electricity_load"]
    zip_path = _download_uci_zip(spec)
    with zipfile.ZipFile(zip_path) as archive:
        member_name = _first_member_with_suffix(archive, (".txt", ".csv"))
        with archive.open(member_name) as handle:
            text = io.TextIOWrapper(handle, encoding="utf-8", errors="ignore")
            reader = csv.reader(text, delimiter=";")
            header = next(reader, None)
            if not header:
                raise ValueError("Electricity load archive has no header")
            values: list[float] = []
            for row in reader:
                numeric = [_parse_float(item) for item in row[1:]]
                numeric_values = [value for value in numeric if value is not None]
                if not numeric_values:
                    continue
                values.append(float(np.mean(numeric_values)))
                if max_points is not None and max_points > 0 and len(values) >= max_points:
                    break
    if len(values) < 2:
        raise ValueError("Electricity load stream is too short")
    return StreamSignal(
        signal=np.asarray(values, dtype=float),
        source_labels=np.zeros(len(values), dtype=int),
        series_ranges=[(0, len(values))],
    )


def _first_member_with_suffix(archive: zipfile.ZipFile, suffixes: tuple[str, ...]) -> str:
    members = [name for name in archive.namelist() if name.lower().endswith(suffixes)]
    if not members:
        raise ValueError("Archive does not contain a supported data file")
    return sorted(members)[0]


def _find_first_column(header: list[str], candidates: list[str]) -> int | None:
    normalized = [item.strip() for item in header]
    for candidate in candidates:
        if candidate in normalized:
            return normalized.index(candidate)
    return None


def _first_numeric_column(header: list[str]) -> int:
    for index, value in enumerate(header):
        if value is None:
            continue
        if value.strip().lower() in {"date", "time"}:
            continue
        return index
    return 0


def _parse_numeric_tokens(line: str) -> list[float]:
    tokens = [token for token in re.split(r"[,\s;]+", line.strip()) if token]
    parsed: list[float] = []
    for token in tokens:
        if ":" in token:
            token = token.split(":", 1)[1]
        value = _parse_float(token)
        if value is not None:
            parsed.append(value)
    return parsed


def _parse_float(value: str) -> float | None:
    cleaned = value.strip().replace(",", ".")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _batch_sort_key(name: str) -> tuple[int, str]:
    match = re.search(r"(\d+)", Path(name).stem)
    return (int(match.group(1)) if match else 0, name)


def build_stream_signal(
    dataset: TimeSeriesDataset,
    series_index: int = 0,
    series_count: int = 20,
    balanced: bool = False,
) -> StreamSignal:
    """Р РЋР С”Р В»Р ВµР С‘РЎвЂљРЎРЉ Р Р…Р ВµРЎРѓР С”Р С•Р В»РЎРЉР С”Р С• РЎРѓРЎвЂљРЎР‚Р С•Р С” ECG200 Р Р† Р С•Р Т‘Р С‘Р Р… Р В±Р С•Р В»Р ВµР Вµ Р Т‘Р В»Р С‘Р Р…Р Р…РЎвЂ№Р в„– Р С—Р С•РЎвЂљР С•Р С”.

    Р вЂ™ ECG200 Р С”Р В°Р В¶Р Т‘Р В°РЎРЏ РЎРѓР ВµРЎР‚Р С‘РЎРЏ Р С”Р С•РЎР‚Р С•РЎвЂљР С”Р В°РЎРЏ Р С‘ РЎвЂћР С‘Р С”РЎРѓР С‘РЎР‚Р С•Р Р†Р В°Р Р…Р Р…Р С•Р в„– Р Т‘Р В»Р С‘Р Р…РЎвЂ№. Р РЋР С”Р В»Р ВµР в„–Р С”Р В° Р Т‘Р В°РЎвЂРЎвЂљ Р Т‘Р С•РЎРѓРЎвЂљР В°РЎвЂљР С•РЎвЂЎР Р…Р С•
    Р С•Р С”Р С•Р Р… Р Т‘Р В»РЎРЏ Р Р…Р В°Р С–Р В»РЎРЏР Т‘Р Р…Р С•Р в„– Р Т‘Р ВµР СР С•Р Р…РЎРѓРЎвЂљРЎР‚Р В°РЎвЂ Р С‘Р С‘ Р С—Р С•РЎвЂљР С•Р С”Р С•Р Р†Р С•Р в„– Р С•Р В±РЎР‚Р В°Р В±Р С•РЎвЂљР С”Р С‘, Р С—РЎР‚Р С‘ РЎРЊРЎвЂљР С•Р С Р С—Р С•РЎР‚РЎРЏР Т‘Р С•Р С” РЎРѓРЎРЊР СР С—Р В»Р С•Р Р†
    Р Р†Р Р…РЎС“РЎвЂљРЎР‚Р С‘ Р С”Р В°Р В¶Р Т‘Р С•Р в„– РЎРѓРЎвЂљРЎР‚Р С•Р С”Р С‘ Р Р…Р Вµ Р Р…Р В°РЎР‚РЎС“РЎв‚¬Р В°Р ВµРЎвЂљРЎРѓРЎРЏ.
    """
    if series_index < 0 or series_index >= len(dataset.series):
        raise IndexError(f"series_index={series_index} is outside dataset size {len(dataset.series)}")

    if balanced:
        selected_indices = _balanced_indices(dataset.labels, series_index, max(1, series_count))
    else:
        end = min(series_index + max(1, series_count), len(dataset.series))
        selected_indices = list(range(series_index, end))

    selected_series = dataset.series[selected_indices]
    selected_labels = dataset.labels[selected_indices]

    series_length = dataset.series.shape[1]
    signal = selected_series.reshape(-1)
    source_labels = np.repeat(selected_labels, series_length)
    series_ranges = [
        (offset * series_length, (offset + 1) * series_length)
        for offset in range(len(selected_series))
    ]
    return StreamSignal(signal=signal, source_labels=source_labels, series_ranges=series_ranges)


def _balanced_indices(labels: np.ndarray, start_index: int, count: int) -> list[int]:
    available = np.arange(len(labels))[start_index:]
    buckets = {
        label: list(available[labels[available] == label])
        for label in sorted(np.unique(labels[available]))
    }

    selected: list[int] = []
    while len(selected) < count:
        before_round = len(selected)
        for label in buckets:
            if buckets[label] and len(selected) < count:
                selected.append(buckets[label].pop(0))
        if len(selected) == before_round:
            break
    return selected
```

## src/stream_ts_clustering/evaluation.py

```python

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClusterQuality:
    windows: int
    cluster_count: int
    noise_count: int
    noise_ratio: float
    largest_cluster_ratio: float
    label_switch_ratio: float
    visual_run_count: int
    mean_visual_run_length: float
    short_visual_run_ratio: float
    transitions_per_100_samples: float
    entropy: float
    purity: float
    score: float
    label_distribution: dict[int, int]
    contingency_table: dict[int, dict[int, int]]


def cluster_quality_metrics(
    labels: list[int],
    source_classes: list[int] | None = None,
    sample_labels: np.ndarray | None = None,
) -> ClusterQuality:
    labels_array = np.asarray(labels, dtype=int)
    windows = int(labels_array.size)
    if windows == 0:
        return ClusterQuality(0, 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {})

    counts = Counter(int(label) for label in labels_array)
    cluster_labels = sorted(label for label in counts if label != -1)
    non_noise_count = windows - counts.get(-1, 0)
    largest_cluster = max((counts[label] for label in cluster_labels), default=0)
    label_switches = int(np.sum(labels_array[1:] != labels_array[:-1])) if windows > 1 else 0

    entropy = _normalized_entropy([counts[label] for label in cluster_labels])
    purity = _cluster_purity(labels, source_classes or [])
    noise_ratio = counts.get(-1, 0) / windows
    largest_cluster_ratio = largest_cluster / max(1, non_noise_count)
    label_switch_ratio = label_switches / max(1, windows - 1)
    visual_stats = _visual_run_stats(
        np.asarray(sample_labels, dtype=int) if sample_labels is not None else labels_array
    )
    score = _quality_score(
        cluster_count=len(cluster_labels),
        noise_ratio=noise_ratio,
        largest_cluster_ratio=largest_cluster_ratio,
        label_switch_ratio=label_switch_ratio,
        short_visual_run_ratio=visual_stats[2],
        entropy=entropy,
        purity=purity,
    )

    return ClusterQuality(
        windows=windows,
        cluster_count=len(cluster_labels),
        noise_count=counts.get(-1, 0),
        noise_ratio=noise_ratio,
        largest_cluster_ratio=largest_cluster_ratio,
        label_switch_ratio=label_switch_ratio,
        visual_run_count=visual_stats[0],
        mean_visual_run_length=visual_stats[1],
        short_visual_run_ratio=visual_stats[2],
        transitions_per_100_samples=visual_stats[3],
        entropy=entropy,
        purity=purity,
        score=score,
        label_distribution=dict(sorted(counts.items())),
        contingency_table=_contingency_table(labels, source_classes or []),
    )


def format_metrics_block(metrics: ClusterQuality) -> list[str]:
    return [
        f"  quality score: {metrics.score:.3f}",
        f"  cluster labels: {metrics.cluster_count}",
        f"  noise windows: {metrics.noise_count} ({metrics.noise_ratio:.1%})",
        f"  largest cluster ratio: {metrics.largest_cluster_ratio:.1%}",
        f"  label switch ratio: {metrics.label_switch_ratio:.1%}",
        f"  visual runs: {metrics.visual_run_count}",
        f"  mean visual run length: {metrics.mean_visual_run_length:.1f}",
        f"  short visual run ratio: {metrics.short_visual_run_ratio:.1%}",
        f"  transitions per 100 samples: {metrics.transitions_per_100_samples:.2f}",
        f"  label entropy: {metrics.entropy:.3f}",
        f"  source-class purity: {metrics.purity:.3f}",
        f"  label distribution: {metrics.label_distribution}",
        f"  class x cluster table: {metrics.contingency_table}",
    ]


def _normalized_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    probabilities = np.asarray(counts, dtype=float) / total
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    return entropy / float(np.log(len(counts)))


def _cluster_purity(labels: list[int], source_classes: list[int]) -> float:
    if not source_classes:
        return 0.0

    usable = [
        (label, source_class)
        for label, source_class in zip(labels, source_classes)
        if label != -1
    ]
    if not usable:
        return 0.0

    grouped: dict[int, Counter[int]] = {}
    for label, source_class in usable:
        grouped.setdefault(int(label), Counter())[int(source_class)] += 1
    correct = sum(max(class_counts.values()) for class_counts in grouped.values())
    return correct / len(usable)


def _contingency_table(labels: list[int], source_classes: list[int]) -> dict[int, dict[int, int]]:
    if not source_classes:
        return {}

    table: dict[int, Counter[int]] = {}
    for label, source_class in zip(labels, source_classes):
        table.setdefault(int(source_class), Counter())[int(label)] += 1
    return {
        source_class: dict(sorted(label_counts.items()))
        for source_class, label_counts in sorted(table.items())
    }


def _visual_run_stats(labels: np.ndarray) -> tuple[int, float, float, float]:
    if len(labels) == 0:
        return 0, 0.0, 0.0, 0.0

    run_lengths: list[int] = []
    start = 0
    for index in range(1, len(labels)):
        if labels[index] != labels[index - 1]:
            run_lengths.append(index - start)
            start = index
    run_lengths.append(len(labels) - start)

    run_count = len(run_lengths)
    mean_run_length = float(np.mean(run_lengths))
    short_threshold = max(3, len(labels) // 120)
    short_ratio = float(sum(length < short_threshold for length in run_lengths) / run_count)
    transitions_per_100 = (run_count - 1) / max(1, len(labels)) * 100.0
    return run_count, mean_run_length, short_ratio, transitions_per_100


def _quality_score(
    cluster_count: int,
    noise_ratio: float,
    largest_cluster_ratio: float,
    label_switch_ratio: float,
    short_visual_run_ratio: float,
    entropy: float,
    purity: float,
) -> float:
    # Compact diagnostic score. It no longer assumes that five clusters or a
    # 30% label-switch rate are desirable for every stream. Stable regimes with
    # low noise, low dominance and few short visual runs receive higher scores.
    if cluster_count <= 0:
        cluster_fit = 0.0
    elif cluster_count <= 8:
        cluster_fit = 1.0
    else:
        cluster_fit = max(0.0, 1.0 - (cluster_count - 8) / 8)

    noise_fit = max(0.0, 1.0 - noise_ratio / 0.30)
    dominance_fit = max(0.0, 1.0 - max(0.0, largest_cluster_ratio - 0.70) / 0.30)
    switch_fit = max(0.0, 1.0 - label_switch_ratio / 0.50)

    score = (
        0.18 * cluster_fit
        + 0.24 * noise_fit
        + 0.18 * dominance_fit
        + 0.18 * switch_fit
        - 0.10 * short_visual_run_ratio
        + 0.07 * entropy
        + 0.15 * purity
    )
    return float(np.clip(score, 0.0, 1.0))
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
from .algorithms.clustream import CluStream
from .algorithms.denstream import DenStream
from .data_loader import (
    StreamSignal,
    build_stream_signal,
    load_ucr_tsv,
    load_uci_stream,
    load_univariate_csv_stream,
    list_synthetic_dataset_specs,
    list_synthetic_validation_dataset_specs,
    make_synthetic_segmentation_stream,
)
from .evaluation import cluster_quality_metrics
from .postprocessing import window_labels_to_sample_labels
from .preprocessing import (
    FeatureScaler,
    OnlineExpandingSegmenter,
    WindowSegment,
    extract_features_with_profile,
    make_expanding_windows_from_ranges,
    scale_segments,
)
from .visualization import (
    RealtimeDashboardPlotter,
    RealtimeFrameState,
    RealtimePlotter,
    RealtimeScenarioState,
    plot_clustered_signal_comparison,
    plot_clustered_signal,
)


@dataclass(frozen=True)
class SyntheticValidationSummary:
    dataset: str
    method: str
    segment_count: int
    true_boundary_count: int
    boundary_mae: float
    boundary_max_error: float
    segment_purity: float
    cluster_count: int
    noise_ratio: float
    largest_cluster_ratio: float
    score: float
    passed: bool


@dataclass(frozen=True)
class BoundaryMetrics:
    method: str
    tolerance: int
    true_boundary_count: int
    predicted_boundary_count: int
    boundary_mae: float | None
    boundary_median_error: float | None
    boundary_max_error: float | None
    tp: int | None
    fp: int | None
    fn: int | None
    tn: int | None
    far: float | None
    frr: float | None
    accuracy: float | None
    recall: float | None
    precision: float | None


@dataclass(frozen=True)
class SyntheticFullMetricsSummary:
    dataset: str
    standardized: bool
    use_rss: bool
    use_cusum: bool
    method: str
    runs: int
    boundary_metrics: BoundaryMetrics | None
    cluster_metrics: dict[str, float | int]


@dataclass(frozen=True)
class SyntheticRealtimeJob:
    name: str
    dataset_path: str
    series_index: int
    series_count: int
    window_size: int
    step: int
    balanced: bool
    window_mode: str
    feature_profile: str


@dataclass(frozen=True)
class SyntheticRealtimeScenario:
    name: str
    stream: StreamSignal
    segments: list[WindowSegment]
    labels_by_method: dict[str, list[int]]
    evaluation_labels_by_method: dict[str, list[int]]
    frame_states: list[RealtimeFrameState]


TIME_SERIES_REALTIME_SPECS: list[tuple[str, str]] = []

TIME_SERIES_REALTIME_SPECS_FIXED: list[tuple[str, str]] = [
    ("ИПЦ Томской области", "datasets/Time_series/ИПЦ Томской области.csv"),
    ("Мегафон", "datasets/Time_series/Мегафон.csv"),
    ("COVID-19 в России", "datasets/Time_series/Новые случаи заражения COVID-19 в России.csv"),
    ("Сбербанк", "datasets/Time_series/Сбербанк.csv"),
]


def _configure_console() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def create_default_clusterers(
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardized_features: bool = False,
    real_stream_profile: bool = False,
) -> list[StreamClusterer]:
    adaptive_mode = window_mode == "expanding"
    if standardized_features:
        clustream = CluStream(
            max_micro_clusters=36 if adaptive_mode else 44,
            radius_factor=1.24 if adaptive_mode else 1.35,
            min_radius=0.82 if adaptive_mode else 1.20,
            tentative_distance=0.0 if adaptive_mode else 2.50,
            stale_after=90 if adaptive_mode else 140,
            macro_rebuild_interval=2,
            emit_micro_labels=False,
        )
        denstream = DenStream(
            epsilon=(0.82 if real_stream_profile else (0.72 if adaptive_mode else 2.25)),
            beta=0.35 if adaptive_mode else 0.40,
            mu=1.8 if adaptive_mode else 2.5,
            lambd=0.0015 if adaptive_mode else 0.002,
            prune_interval=8 if adaptive_mode else 15,
            radius_tolerance=(1.22 if real_stream_profile else (1.16 if adaptive_mode else 1.18)),
            emit_noise=True,
            grace_period=2 if adaptive_mode else 3,
            outlier_radius_tolerance=(1.35 if real_stream_profile else (1.16 if adaptive_mode else 1.22)),
            outlier_promote_weight=1.10 if adaptive_mode else 2.5,
            outlier_promote_age=1 if adaptive_mode else 2,
            min_points_before_noise=3 if adaptive_mode else 6,
            noise_score_threshold=(4.40 if real_stream_profile else (3.40 if adaptive_mode else 3.20)),
        )
    else:
        clustream = CluStream(
            max_micro_clusters=32 if adaptive_mode else 44,
            radius_factor=1.45 if adaptive_mode else 1.45,
            min_radius=1.25 if adaptive_mode else 1.45,
            stale_after=120 if adaptive_mode else 150,
            macro_rebuild_interval=2,
        )
        denstream = DenStream(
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
    return [clustream, denstream]



def _create_realtime_segmenter(
    signal_length: int,
    effective_window_size: int,
    feature_profile: str,
    use_rss: bool,
    use_cusum: bool,
) -> OnlineExpandingSegmenter:
    short_series = signal_length <= 240
    return OnlineExpandingSegmenter(
        min_window_size=effective_window_size,
        feature_profile=feature_profile,
        max_window_size=_adaptive_max_window_size(signal_length, effective_window_size),
        distance_threshold=1.05 if short_series else 2.35,
        std_ratio_threshold=1.55 if short_series else 1.35,
        diff_std_ratio_threshold=1.85 if short_series else 1.60,
        use_rss=use_rss,
        rss_threshold=8.5 if short_series else 14.0,
        use_cusum=use_cusum,
        cusum_threshold=5.5 if short_series else 9.5,
        cusum_drift=0.16 if short_series else 0.28,
        change_patience=3 if short_series else 5,
    )



class ModelDrivenExpandingWindow:
    """Algorithm-owned expanding-window controller with fused assignment/commit.

    The previous implementation used ``probe()`` to decide when a candidate
    window should close and then called ``fit_predict_one()`` to classify that
    closed segment. This class removes that conceptual split. The candidate
    feature that receives a probe label is the same feature that is committed,
    and the concrete algorithm updates the cluster selected by that probe via
    ``commit_from_probe()``. Thus the model decision that closes the window is
    also the cluster assignment of the closed window.
    """

    def __init__(
        self,
        clusterer: StreamClusterer,
        min_window_size: int,
        feature_profile: str,
        standardize: bool,
        max_window_size: int | None,
        patience: int = 2,
        label_patience: int = 1,
        episode_reuse_distance: float = 1.75,
    ) -> None:
        del label_patience
        self.clusterer = clusterer
        self.min_window_size = int(min_window_size)
        self.feature_profile = feature_profile
        # A hard max-window cutoff would be an external segmenter. In the
        # algorithm-owned realtime path it is kept only for very long real-world
        # streams; for 100-point synthetic tests it is None.
        self.max_window_size = max_window_size
        self.patience = max(1, int(patience))
        feature_count = len(extract_features_with_profile(np.zeros(self.min_window_size), profile=feature_profile))
        self.scaler = FeatureScaler(n_features=feature_count) if standardize else None
        self.buffer: list[float] = []
        self.start = 0
        self.bad_count = 0
        self.active_label: int | None = None
        self.last_stable_len: int | None = None
        self.last_stable_raw_feature: np.ndarray | None = None
        self.last_stable_probe = None
        self.segments: list[WindowSegment] = []
        self.labels: list[int] = []
        # Internal owner labels come from CluStream/DenStream. Visible labels are
        # temporal regime episodes: if the model returns to an old internal owner
        # after another owner, this is treated as a new regime episode online, not
        # remapped after the fact. This prevents old labels from reappearing on
        # visually different later parts of a stream.
        self._owner_to_current_episode: dict[int, int] = {}
        self._owner_last_feature: dict[int, np.ndarray] = {}
        self._episode_reuse_distance = float(episode_reuse_distance)
        self._last_internal_owner: int | None = None
        self._last_visible_episode: int | None = None
        self._next_visible_episode = 0

    @property
    def open_start(self) -> int | None:
        return self.start if self.buffer else None

    @property
    def open_size(self) -> int:
        return len(self.buffer)

    def _ownership_raw_feature(self, values: np.ndarray) -> np.ndarray:
        """Feature used both for algorithm probe and commit.

        It is still a feature of the current window, but it is deliberately
        recency-aware: long expanding windows are represented by a blend of the
        whole-window regime summary and the recent tail. This gives the
        algorithms enough information to own boundaries without a separate
        feature-distance segmenter. The same vector is committed, so there is no
        second classification step after closing.
        """
        full = extract_features_with_profile(values, profile=self.feature_profile)
        if len(values) < 2 * self.min_window_size:
            return full
        tail_values = values[-self.min_window_size :]
        tail = extract_features_with_profile(tail_values, profile=self.feature_profile)
        blended = 0.55 * full + 0.45 * tail
        # Level and scale dimensions should react fast enough to regime changes.
        # Shape dimensions remain mostly whole-window to avoid graph_1 overcuts.
        fast_indices = [0, 1, 2, 3, 4, 6, 10]
        for index in fast_indices:
            if index < len(blended):
                blended[index] = 0.35 * full[index] + 0.65 * tail[index]
        return blended

    def update(self, value: float, sample_index: int) -> None:
        if not self.buffer:
            self.start = int(sample_index)
        self.buffer.append(float(value))

        if len(self.buffer) < self.min_window_size:
            return

        raw_feature = self._ownership_raw_feature(np.asarray(self.buffer, dtype=float))
        feature = self.scaler.transform(raw_feature) if self.scaler is not None else raw_feature
        probe = self.clusterer.probe(feature, timestamp=len(self.segments))

        # The first complete candidate initializes the algorithm immediately.
        if not self.segments and not self.labels:
            self._commit_prefix(
                self.min_window_size,
                self.start + self.min_window_size,
                raw_feature=raw_feature,
                probe=probe,
            )
            return

        # Close only on a model-owned regime transition, not merely because the
        # candidate window has a high distance score. A bad score with the same
        # owner means "the current window is becoming heterogeneous"; it is not
        # enough evidence that a new cluster has started. This avoids cuts like
        # Cluster 0 | Cluster 0.
        candidate_label = int(probe.label) if probe.label != -1 else -1
        confirmed_owner = probe.compatible and not probe.is_noise and candidate_label != -1

        if confirmed_owner and (self.active_label is None or candidate_label == int(self.active_label)):
            self.active_label = candidate_label
            self.last_stable_len = len(self.buffer)
            self.last_stable_raw_feature = raw_feature.copy()
            self.last_stable_probe = probe
            self.bad_count = 0
            return

        if self.active_label is None and not probe.is_noise and not probe.is_novel:
            # No confirmed owner yet and no confirmed novelty either: keep collecting.
            return

        owner_changed = False
        if probe.is_noise:
            owner_changed = True
        elif probe.is_novel:
            owner_changed = True
        elif confirmed_owner and self.active_label is not None and candidate_label != int(self.active_label):
            owner_changed = True

        if not owner_changed:
            # Same owner but temporarily poor compatibility: keep expanding instead
            # of creating a boundary that would later receive the same label.
            return

        self.bad_count += 1

        should_close = self.bad_count >= self.patience
        if self.max_window_size is not None and len(self.buffer) >= self.max_window_size:
            should_close = True

        if not should_close:
            return

        if self.last_stable_len is not None and self.last_stable_len >= self.min_window_size:
            close_len = self.last_stable_len
            close_raw_feature = self.last_stable_raw_feature
            close_probe = self.last_stable_probe
        else:
            close_len = len(self.buffer)
            close_raw_feature = raw_feature
            close_probe = probe
        self._commit_prefix(
            close_len,
            self.start + close_len,
            raw_feature=close_raw_feature,
            probe=close_probe,
        )

    def finish(self, final_index: int) -> None:
        if len(self.buffer) < self.min_window_size:
            self.buffer = []
            self._reset_open_state()
            return

        raw_feature = self._ownership_raw_feature(np.asarray(self.buffer, dtype=float))
        feature = self.scaler.transform(raw_feature) if self.scaler is not None else raw_feature
        probe = self.clusterer.probe(feature, timestamp=len(self.segments))

        # The end of stream is committed only if it is a real candidate window.
        # A tiny unsupported tail is not promoted into a cluster just because the
        # data ended.
        if probe.compatible or len(self.buffer) >= 2 * self.min_window_size or not self.segments:
            self._commit_prefix(len(self.buffer), final_index, raw_feature=raw_feature, probe=probe)
        else:
            self.buffer = []
            self._reset_open_state()

    def _commit_prefix(
        self,
        length: int,
        end: int,
        raw_feature: np.ndarray | None = None,
        probe = None,
    ) -> None:
        length = max(0, min(int(length), len(self.buffer)))
        if length <= 0:
            return
        values = np.asarray(self.buffer[:length], dtype=float)
        if raw_feature is None:
            raw_feature = extract_features_with_profile(values, profile=self.feature_profile)
        feature = self.scaler.transform_update(raw_feature) if self.scaler is not None else raw_feature
        if probe is None:
            probe = self.clusterer.probe(feature, timestamp=len(self.segments))
        segment = WindowSegment(
            index=len(self.segments),
            start=self.start,
            end=int(end),
            center=self.start + max(0, int(end) - self.start) // 2,
            values=values,
            feature=feature,
        )
        internal_label = self.clusterer.commit_from_probe(feature, segment.index, probe)
        label = self._visible_episode_label(int(internal_label), feature)
        self.segments.append(segment)
        self.labels.append(int(label))

        remainder = self.buffer[length:]
        self.start = int(end)
        self.buffer = list(remainder)
        self._reset_open_state()

    def _visible_episode_label(self, internal_label: int, feature: np.ndarray) -> int:
        if internal_label == -1:
            # Noise is uncertainty, not a temporal regime owner. It should not
            # become sticky and should not reserve a future episode id.
            self._last_internal_owner = None
            self._last_visible_episode = None
            return -1
        if self._last_internal_owner is None:
            episode = self._owner_to_current_episode.get(int(internal_label))
            if episode is None:
                episode = self._next_visible_episode
                self._next_visible_episode += 1
        elif int(internal_label) == int(self._last_internal_owner):
            episode = int(self._last_visible_episode)
        else:
            previous_feature = self._owner_last_feature.get(int(internal_label))
            if previous_feature is not None:
                distance = float(np.linalg.norm(np.asarray(feature, dtype=float) - previous_feature))
            else:
                distance = float("inf")
            if previous_feature is not None and distance <= self._episode_reuse_distance:
                # Genuine class return: the internal owner is old and the new
                # feature is still close enough to the last episode of that owner.
                episode = self._owner_to_current_episode.get(int(internal_label))
                if episode is None:
                    episode = self._next_visible_episode
                    self._next_visible_episode += 1
            else:
                # Same internal centroid/density id, but temporally and geometrically
                # far enough to be a new regime episode. This is online, not a
                # post-hoc relabeling pass.
                episode = self._next_visible_episode
                self._next_visible_episode += 1
        self._last_internal_owner = int(internal_label)
        self._last_visible_episode = int(episode)
        self._owner_to_current_episode[int(internal_label)] = int(episode)
        self._owner_last_feature[int(internal_label)] = np.asarray(feature, dtype=float).copy()
        return int(episode)

    def _reset_open_state(self) -> None:
        self.bad_count = 0
        self.active_label = None
        self.last_stable_len = None
        self.last_stable_raw_feature = None
        self.last_stable_probe = None



def _realtime_controller_patience(method_name: str, signal_length: int, real_unlabeled_stream: bool) -> int:
    if real_unlabeled_stream:
        # Algorithm-specific temporal policy: DenStream should require longer
        # density persistence than CluStream before closing a smooth real-world
        # financial/telecom regime. This also prevents both methods from being
        # forced into identical cuts by the shared controller shell.
        return 10 if method_name == "DenStream" else 8
    return 4 if signal_length <= 240 else 5

def _run_true_realtime_algorithm(
    stream: StreamSignal,
    window_size: int,
    window_mode: str,
    feature_profile: str,
    standardize: bool,
    use_rss: bool,
    use_cusum: bool,
) -> tuple[dict[str, list[WindowSegment]], dict[str, list[int]], dict[str, list[int]], list[StreamClusterer]]:
    del use_rss, use_cusum
    if window_mode != "expanding":
        raise ValueError(f"Unsupported window mode: {window_mode}")

    signal_length = len(stream.signal)
    effective_window_size = _effective_expanding_window_size(signal_length, window_size)
    real_unlabeled_stream = _is_unlabeled_real_stream(stream)
    if real_unlabeled_stream and signal_length > 120:
        # Real financial/telecom series are much smoother than 100-point synthetic
        # regime tests. A 10-12 point minimum window overreacts to local wiggles and
        # produces many small regime episodes, so use a length-aware lower bound.
        effective_window_size = max(effective_window_size, min(36, max(18, int(round(np.sqrt(signal_length) * 2.0)))))
    max_window_size = _adaptive_max_window_size(signal_length, effective_window_size)
    clusterers = create_default_clusterers(
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardized_features=standardize,
        real_stream_profile=real_unlabeled_stream,
    )
    controllers = {
        clusterer.name: ModelDrivenExpandingWindow(
            clusterer=clusterer,
            min_window_size=effective_window_size,
            feature_profile=feature_profile,
            standardize=standardize,
            max_window_size=max_window_size,
            patience=_realtime_controller_patience(clusterer.name, signal_length, real_unlabeled_stream),
            label_patience=1,
            episode_reuse_distance=(0.20 if real_unlabeled_stream else 3.50),
        )
        for clusterer in clusterers
    }

    for sample_index, value in enumerate(stream.signal):
        for controller in controllers.values():
            controller.update(float(value), sample_index)
    for controller in controllers.values():
        controller.finish(len(stream.signal))

    segments_by_method = {name: controller.segments for name, controller in controllers.items()}
    online_labels_by_method = {name: controller.labels for name, controller in controllers.items()}
    evaluation_labels_by_method = {name: remap_labels(labels) for name, labels in online_labels_by_method.items()}
    return segments_by_method, online_labels_by_method, evaluation_labels_by_method, clusterers

def run_batch(
    dataset_path: str | Path,
    output_dir: str | Path,
    series_index: int,
    series_count: int,
    window_size: int,
    step: int,
    balanced: bool = False,
    show: bool = True,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = False,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
    max_points: int | None = None,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stream = _load_stream(
        dataset_path,
        series_index,
        series_count,
        balanced,
        max_points=max_points,
    )
    segments = _make_segments(
        stream,
        window_size,
        step,
        window_mode,
        feature_profile,
        standardize=standardize,
        use_rss=use_rss,
        use_cusum=use_cusum,
    )

    clusterers = create_default_clusterers(
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardized_features=standardize,
    )
    online_labels_by_method = _process_segments(clusterers, segments)
    evaluation_labels_by_method = _labels_for_evaluation(
        clusterers,
        segments,
        online_labels_by_method,
        window_mode=window_mode,
    )
    labels_by_method = _labels_for_output(
        clusterers,
        segments,
        online_labels_by_method,
        window_mode=window_mode,
    )
    boundary_metrics_by_method = _compute_boundary_metrics_by_method(
        stream.source_labels,
        segments,
        evaluation_labels_by_method,
        boundary_tolerance=_default_boundary_tolerance_from_segments(segments),
    )

    for method_name, labels in labels_by_method.items():
        safe_name = method_name.lower()
        write_segments_csv(
            output_dir / f"{safe_name}_segments.csv",
            segments,
            labels,
            stream.source_labels,
        )
    annotations_by_method = _format_boundary_annotations(boundary_metrics_by_method)
    plot_labels_by_method = labels_by_method
    plot_clustered_signal_comparison(
        stream.signal,
        segments,
        plot_labels_by_method,
        title="Window clustering of time-series stream",
        output_path=output_dir / "comparison.png",
        show=show,
        stability=1,
        smooth_labels=False,
        annotations_by_method=annotations_by_method,
        reference_signal=stream.reference_signal,
    )

    write_comparison(
        output_dir / "comparison.txt",
        stream.source_labels,
        segments,
        evaluation_labels_by_method,
        clusterers,
        boundary_metrics_by_method=boundary_metrics_by_method,
    )
    print(
        _format_run_report(
            evaluation_labels_by_method,
            clusterers,
            boundary_metrics_by_method,
            stream.source_labels,
            segments,
        )
    )


def run_realtime(
    dataset_path: str | Path,
    series_index: int,
    series_count: int,
    window_size: int,
    step: int,
    delay: float,
    balanced: bool = False,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = False,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
    debug_frames_dir: str | Path | None = None,
    title_prefix: str | None = None,
    max_points: int | None = None,
) -> None:
    stream = _load_stream(
        dataset_path,
        series_index,
        series_count,
        balanced,
        max_points=max_points,
    )
    segments = _make_segments(
        stream,
        window_size,
        step,
        window_mode,
        feature_profile,
        standardize=standardize,
        use_rss=use_rss,
        use_cusum=use_cusum,
    )
    clusterers = create_default_clusterers(
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardized_features=standardize,
    )

    method_names = [clusterer.name for clusterer in clusterers]
    online_labels_by_method = {name: [] for name in method_names}
    plotter = RealtimePlotter(
        stream.signal,
        method_names,
        view_width=len(stream.signal),
        stability=1,
        title_prefix=title_prefix,
    )

    frame_states: list[RealtimeFrameState] = []
    warmup_count = _initial_realtime_warmup_count(
        segments,
        window_size,
        include_first_window=include_first_window,
    )
    for segment in segments[:warmup_count]:
        for clusterer in clusterers:
            label = clusterer.fit_predict_one(segment.feature, segment.index)
            online_labels_by_method[clusterer.name].append(label)

    if warmup_count > 0:
        frame_states.append(
            RealtimeFrameState(
                visible_end=segments[warmup_count - 1].end,
                processed_segments=warmup_count,
            )
        )

    processed_until = segments[warmup_count - 1].end if warmup_count > 0 else 0
    processed_segments = warmup_count
    for segment in segments[warmup_count:]:
        frame_states.extend(
            _build_realtime_progress_frames(
                processed_until,
                segment.end,
                processed_segments,
                max(1, step * 4),
            )
        )
        for clusterer in clusterers:
            label = clusterer.fit_predict_one(segment.feature, segment.index)
            online_labels_by_method[clusterer.name].append(label)
        processed_segments += 1
        frame_states.append(
            RealtimeFrameState(
                visible_end=segment.end,
                processed_segments=processed_segments,
            )
        )
        processed_until = segment.end

    evaluation_labels_by_method = _labels_for_evaluation(
        clusterers,
        segments,
        online_labels_by_method,
        window_mode=window_mode,
    )
    boundary_metrics_by_method = _compute_boundary_metrics_by_method(
        stream.source_labels,
        segments,
        evaluation_labels_by_method,
        boundary_tolerance=_default_boundary_tolerance(window_size),
    )

    if debug_frames_dir is not None:
        plotter.save_frames(frame_states, segments, online_labels_by_method, debug_frames_dir)
    else:
        plotter.play(frame_states, segments, online_labels_by_method, delay)
    plotter.finish()
    print(
        _format_run_report(
            evaluation_labels_by_method,
            clusterers,
            boundary_metrics_by_method,
            stream.source_labels,
            segments,
        )
    )

def run_realtime_true(
    dataset_path: str | Path,
    series_index: int,
    series_count: int,
    window_size: int,
    step: int,
    delay: float,
    balanced: bool = False,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = True,
    include_first_window: bool = True,
    use_rss: bool = False,
    use_cusum: bool = False,
    debug_frames_dir: str | Path | None = None,
    title_prefix: str | None = None,
    max_points: int | None = None,
) -> None:
    del step, include_first_window, use_rss, use_cusum
    if window_mode != "expanding":
        raise ValueError(f"Unsupported window mode: {window_mode}")

    stream = _load_stream(
        dataset_path,
        series_index,
        series_count,
        balanced,
        max_points=max_points,
    )
    signal_length = len(stream.signal)
    effective_window_size = _effective_expanding_window_size(signal_length, window_size)
    real_unlabeled_stream = _is_unlabeled_real_stream(stream)
    if real_unlabeled_stream and signal_length > 120:
        effective_window_size = max(effective_window_size, min(36, max(18, int(round(np.sqrt(signal_length) * 2.0)))))
    clusterers = create_default_clusterers(
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardized_features=standardize,
        real_stream_profile=real_unlabeled_stream,
    )
    controllers = {
        clusterer.name: ModelDrivenExpandingWindow(
            clusterer=clusterer,
            min_window_size=effective_window_size,
            feature_profile=feature_profile,
            standardize=standardize,
            max_window_size=_adaptive_max_window_size(signal_length, effective_window_size),
            patience=_realtime_controller_patience(clusterer.name, signal_length, real_unlabeled_stream),
            label_patience=1,
            episode_reuse_distance=(0.20 if real_unlabeled_stream else 3.50),
        )
        for clusterer in clusterers
    }
    method_names = list(controllers)
    frame_states: list[RealtimeFrameState] = []

    plotter = RealtimePlotter(
        stream.signal,
        method_names,
        view_width=len(stream.signal),
        stability=1,
        title_prefix=title_prefix or "Model-driven realtime",
        show_future_signal=False,
    )

    for sample_index, value in enumerate(stream.signal):
        for controller in controllers.values():
            controller.update(float(value), sample_index)
        if sample_index + 1 < effective_window_size:
            continue
        frame_states.append(
            RealtimeFrameState(
                visible_end=sample_index + 1,
                processed_segments=0,
                processed_segments_by_method={name: len(controller.segments) for name, controller in controllers.items()},
                open_start_by_method={name: controller.open_start for name, controller in controllers.items()},
                open_size_by_method={name: controller.open_size for name, controller in controllers.items()},
                min_window_size=effective_window_size,
            )
        )

    for controller in controllers.values():
        controller.finish(len(stream.signal))
    frame_states.append(
        RealtimeFrameState(
            visible_end=len(stream.signal),
            processed_segments=0,
            processed_segments_by_method={name: len(controller.segments) for name, controller in controllers.items()},
            open_start_by_method={name: None for name in controllers},
            open_size_by_method={name: 0 for name in controllers},
            min_window_size=effective_window_size,
        )
    )

    segments_by_method = {name: controller.segments for name, controller in controllers.items()}
    online_labels_by_method = {name: controller.labels for name, controller in controllers.items()}
    evaluation_labels_by_method = {name: remap_labels(labels) for name, labels in online_labels_by_method.items()}
    boundary_metrics_by_method = {
        name: _compute_boundary_metrics_by_method(
            stream.source_labels,
            segments_by_method[name],
            {name: evaluation_labels_by_method[name]},
            boundary_tolerance=_default_boundary_tolerance_from_segments(segments_by_method[name]),
        ).get(name)
        for name in method_names
    }

    if debug_frames_dir is not None:
        plotter.save_frames(frame_states, segments_by_method, online_labels_by_method, debug_frames_dir)
    else:
        plotter.play(frame_states, segments_by_method, online_labels_by_method, delay)
    plotter.finish()

    for method_name in method_names:
        print(
            _format_run_report(
                {method_name: evaluation_labels_by_method[method_name]},
                [clusterer for clusterer in clusterers if clusterer.name == method_name],
                {method_name: boundary_metrics_by_method[method_name]},
                stream.source_labels,
                segments_by_method[method_name],
            )
        )

def run_all_synthetic_realtime(
    delay: float = 0.08,
    window_size: int = 10,
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = False,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
) -> None:
    scenarios = build_synthetic_realtime_scenarios(
        window_size=window_size,
        step=step,
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardize=standardize,
        include_first_window=include_first_window,
        use_rss=use_rss,
        use_cusum=use_cusum,
    )
    method_names = [
        clusterer.name
        for clusterer in create_default_clusterers(
            window_mode,
            feature_profile,
            standardized_features=standardize,
        )
    ]
    dashboard = RealtimeDashboardPlotter(
        [
            RealtimeScenarioState(
                name=scenario.name,
                signal=scenario.stream.signal,
                segments=scenario.segments,
                labels_by_method=scenario.labels_by_method,
                frame_states=scenario.frame_states,
            )
            for scenario in scenarios
        ],
        method_names,
        stability=1,
    )
    frame_count = max((len(scenario.frame_states) for scenario in scenarios), default=0)
    dashboard.play(frame_count, delay)
    dashboard.finish()
    for scenario in scenarios:
        boundary_metrics_by_method = _compute_boundary_metrics_by_method(
            scenario.stream.source_labels,
            scenario.segments,
            scenario.evaluation_labels_by_method,
            boundary_tolerance=_default_boundary_tolerance_from_segments(scenario.segments),
        )
        print(
            _format_run_report(
                scenario.evaluation_labels_by_method,
                [],
                boundary_metrics_by_method,
                scenario.stream.source_labels,
                scenario.segments,
            )
        )


def run_all_time_series_realtime(
    project_root: str | Path,
    delay: float = 0.08,
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = True,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
    window_profile: str = "classic",
) -> None:
    _configure_console()
    project_root = Path(project_root)
    scenarios = build_time_series_realtime_scenarios(
        project_root=project_root,
        step=step,
        window_mode=window_mode,
        feature_profile=feature_profile,
        standardize=standardize,
        include_first_window=include_first_window,
        use_rss=use_rss,
        use_cusum=use_cusum,
        window_profile=window_profile,
    )
    method_names = [
        clusterer.name
        for clusterer in create_default_clusterers(
            window_mode,
            feature_profile,
            standardized_features=standardize,
        )
    ]
    dashboard = RealtimeDashboardPlotter(
        [
            RealtimeScenarioState(
                name=scenario.name,
                signal=scenario.stream.signal,
                segments=scenario.segments,
                labels_by_method=scenario.labels_by_method,
                frame_states=scenario.frame_states,
            )
            for scenario in scenarios
        ],
        method_names,
        stability=1,
    )
    frame_count = max((len(scenario.frame_states) for scenario in scenarios), default=0)
    dashboard.play(frame_count, delay)
    dashboard.finish()
    for scenario in scenarios:
        boundary_metrics_by_method = _compute_boundary_metrics_by_method(
            scenario.stream.source_labels,
            scenario.segments,
            scenario.evaluation_labels_by_method,
            boundary_tolerance=_default_boundary_tolerance_from_segments(scenario.segments),
        )
        print(
            _format_run_report(
                scenario.evaluation_labels_by_method,
                [],
                boundary_metrics_by_method,
                scenario.stream.source_labels,
                scenario.segments,
            )
        )


def _make_segments(
    stream: StreamSignal,
    window_size: int,
    step: int,
    window_mode: str,
    feature_profile: str,
    standardize: bool = False,
    use_rss: bool = True,
    use_cusum: bool = True,
) -> list[WindowSegment]:
    if window_mode != "expanding":
        raise ValueError(f"Unsupported window mode: {window_mode}")

    signal_length = len(stream.signal)
    effective_window_size = _effective_expanding_window_size(signal_length, window_size)
    short_series = signal_length <= 240
    distance_threshold = 1.05 if short_series else 2.35
    rss_threshold = 8.5 if short_series else 14.0
    cusum_threshold = 5.5 if short_series else 9.5
    cusum_drift = 0.16 if short_series else 0.28
    change_patience = 3 if short_series else 5

    raw_segments = make_expanding_windows_from_ranges(
        stream.signal,
        stream.series_ranges,
        min_window_size=effective_window_size,
        feature_profile=feature_profile,
        standardize=False,
        max_window_size=_adaptive_max_window_size(signal_length, effective_window_size),
        distance_threshold=distance_threshold,
        std_ratio_threshold=1.55 if short_series else 1.35,
        diff_std_ratio_threshold=1.85 if short_series else 1.60,
        use_rss=use_rss,
        rss_threshold=rss_threshold,
        use_cusum=use_cusum,
        cusum_threshold=cusum_threshold,
        cusum_drift=cusum_drift,
        change_patience=change_patience,
    )
    merged_segments = _merge_trailing_expanding_segment(
        raw_segments,
        feature_profile=feature_profile,
        min_window_size=effective_window_size,
    )
    return scale_segments(merged_segments) if standardize else merged_segments



def _is_unlabeled_real_stream(stream: StreamSignal) -> bool:
    labels = np.asarray(stream.source_labels, dtype=int)
    if labels.size == 0:
        return True
    return bool(np.unique(labels).size <= 1 and stream.reference_signal is None)


def _effective_expanding_window_size(signal_length: int, configured_window_size: int) -> int:
    if signal_length <= 0:
        return max(2, configured_window_size)
    if signal_length <= 240:
        if configured_window_size > 0:
            return max(8, min(configured_window_size, max(10, signal_length // 8)))
        return max(8, min(12, signal_length // 8))

    # For long real streams, a 10-point minimum window is too noisy. If a small
    # default value is passed, switch to a length-aware minimum. sqrt(n) gives
    # about 32 for 1000 samples and about 70 for 5000 samples.
    auto_size = int(round(np.sqrt(signal_length)))
    auto_size = max(16, min(120, auto_size))
    if configured_window_size <= 0 or configured_window_size <= 12:
        return auto_size
    return max(12, min(configured_window_size, max(12, signal_length // 4)))


def _adaptive_max_window_size(signal_length: int, min_window_size: int) -> int | None:
    if signal_length <= 240:
        return None
    return min(signal_length, max(min_window_size * 4, min(min_window_size * 8, signal_length // 3)))


def _build_realtime_progress_frames(
    processed_until: int,
    target_end: int,
    processed_segments: int,
    progress_step: int,
) -> list[RealtimeFrameState]:
    if target_end <= processed_until:
        return []

    frames: list[RealtimeFrameState] = []
    for visible_end in range(processed_until + progress_step, target_end, progress_step):
        frames.append(
            RealtimeFrameState(
                visible_end=visible_end,
                processed_segments=processed_segments,
            )
        )
    return frames


def _merge_trailing_expanding_segment(
    segments: list[WindowSegment],
    feature_profile: str,
    min_window_size: int,
) -> list[WindowSegment]:
    if len(segments) < 2:
        return segments
    if segments[-1].end - segments[-1].start >= max(3, min_window_size // 2):
        return segments

    merged_start = segments[-2].start
    merged_end = segments[-1].end
    merged_values = np.concatenate([segments[-2].values, segments[-1].values])
    merged_feature = extract_features_with_profile(merged_values, profile=feature_profile)
    merged_segment = WindowSegment(
        index=segments[-2].index,
        start=merged_start,
        end=merged_end,
        center=merged_start + (merged_end - merged_start) // 2,
        values=merged_values,
        feature=merged_feature,
    )
    return segments[:-2] + [merged_segment]


def build_synthetic_realtime_jobs(
    window_size: int = 10,
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    ) -> list[SyntheticRealtimeJob]:
    return [
        SyntheticRealtimeJob(
            name=spec.name,
            dataset_path=f"synthetic:{spec.key}",
            series_index=0,
            series_count=1,
            window_size=window_size,
            step=step,
            balanced=False,
            window_mode=window_mode,
            feature_profile=feature_profile,
        )
        for spec in list_synthetic_dataset_specs()
    ]


def build_time_series_realtime_jobs(
    project_root: str | Path,
    window_profile: str = "classic",
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
) -> list[SyntheticRealtimeJob]:
    project_root = Path(project_root)
    jobs: list[SyntheticRealtimeJob] = []
    for name, relative_path in TIME_SERIES_REALTIME_SPECS_FIXED:
        dataset_path = project_root / relative_path
        jobs.append(
            SyntheticRealtimeJob(
                name=name,
                dataset_path=str(dataset_path),
                series_index=0,
                series_count=1,
                window_size=_time_series_job_window_size(window_profile),
                step=step,
                balanced=False,
                window_mode=window_mode,
                feature_profile=feature_profile,
            )
        )
    return jobs


def _time_series_job_window_size(window_profile: str) -> int:
    profile = window_profile.lower().strip()
    if profile in {"auto", "adaptive", "expanding-auto"}:
        return 0
    return 54


def build_synthetic_realtime_scenarios(
    window_size: int = 10,
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = False,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
) -> list[SyntheticRealtimeScenario]:
    scenarios: list[SyntheticRealtimeScenario] = []
    for job in build_synthetic_realtime_jobs(
        window_size=window_size,
        step=step,
        window_mode=window_mode,
        feature_profile=feature_profile,
    ):
        print(f"Preparing realtime synthetic scenario: {job.name}")
        scenarios.append(
            _build_synthetic_realtime_scenario(
                job,
                standardize=standardize,
                include_first_window=include_first_window,
                use_rss=use_rss,
                use_cusum=use_cusum,
            )
        )
    return scenarios


def build_time_series_realtime_scenarios(
    project_root: str | Path,
    step: int = 1,
    window_mode: str = "expanding",
    feature_profile: str = "basic",
    standardize: bool = True,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
    window_profile: str = "classic",
) -> list[SyntheticRealtimeScenario]:
    _configure_console()
    scenarios: list[SyntheticRealtimeScenario] = []
    for job in build_time_series_realtime_jobs(
        project_root=project_root,
        window_profile=window_profile,
        step=step,
        window_mode=window_mode,
        feature_profile=feature_profile,
    ):
        print(f"Preparing realtime time-series scenario: {job.name}")
        scenarios.append(
            _build_realtime_scenario(
                job,
                standardize=standardize,
                include_first_window=include_first_window,
                use_rss=use_rss,
                use_cusum=use_cusum,
            )
        )
    return scenarios


def _build_synthetic_realtime_scenario(
    job: SyntheticRealtimeJob,
    standardize: bool,
    include_first_window: bool,
    use_rss: bool,
    use_cusum: bool,
    ) -> SyntheticRealtimeScenario:
    return _build_realtime_scenario(
        job,
        standardize=standardize,
        include_first_window=include_first_window,
        use_rss=use_rss,
        use_cusum=use_cusum,
    )


def _build_realtime_scenario(
    job: SyntheticRealtimeJob,
    standardize: bool,
    include_first_window: bool,
    use_rss: bool,
    use_cusum: bool,
) -> SyntheticRealtimeScenario:
    stream = _load_stream(job.dataset_path, job.series_index, job.series_count, job.balanced)
    segments = _make_segments(
        stream,
        job.window_size,
        job.step,
        job.window_mode,
        job.feature_profile,
        standardize=standardize,
        use_rss=use_rss,
        use_cusum=use_cusum,
    )
    clusterers = create_default_clusterers(
        window_mode=job.window_mode,
        feature_profile=job.feature_profile,
        standardized_features=standardize,
    )
    method_names = [clusterer.name for clusterer in clusterers]
    online_labels_by_method = {name: [] for name in method_names}

    warmup_count = _initial_realtime_warmup_count(
        segments,
        job.window_size,
        include_first_window=include_first_window,
    )
    for segment in segments[:warmup_count]:
        for clusterer in clusterers:
            label = clusterer.fit_predict_one(segment.feature, segment.index)
            online_labels_by_method[clusterer.name].append(label)

    frame_states: list[RealtimeFrameState] = []
    if warmup_count > 0:
        frame_states.append(
            RealtimeFrameState(
                visible_end=segments[warmup_count - 1].end,
                processed_segments=warmup_count,
            )
        )

    processed_until = segments[warmup_count - 1].end if warmup_count > 0 else 0
    processed_segments = warmup_count
    for segment in segments[warmup_count:]:
        frame_states.extend(
            _build_realtime_progress_frames(
                processed_until,
                segment.end,
                processed_segments,
                max(1, job.step * 4),
            )
        )
        for clusterer in clusterers:
            label = clusterer.fit_predict_one(segment.feature, segment.index)
            online_labels_by_method[clusterer.name].append(label)
        processed_segments += 1
        frame_states.append(
            RealtimeFrameState(
                visible_end=segment.end,
                processed_segments=processed_segments,
            )
        )
        processed_until = segment.end

    evaluation_labels_by_method = _labels_for_evaluation(
        clusterers,
        segments,
        online_labels_by_method,
        window_mode=job.window_mode,
    )

    return SyntheticRealtimeScenario(
        name=job.name,
        stream=stream,
        segments=segments,
        labels_by_method=online_labels_by_method,
        evaluation_labels_by_method=evaluation_labels_by_method,
        frame_states=frame_states,
    )


def _load_stream(
    dataset_path: str | Path,
    series_index: int,
    series_count: int,
    balanced: bool,
    max_points: int | None = None,
) -> StreamSignal:
    dataset_key = str(dataset_path).lower()
    synthetic_prefix = "synthetic:"
    uci_prefix = "uci:"
    if dataset_key.startswith(synthetic_prefix):
        return make_synthetic_segmentation_stream(dataset_key[len(synthetic_prefix) :])
    if dataset_key.startswith(uci_prefix):
        return load_uci_stream(dataset_key[len(uci_prefix) :], max_points=max_points)

    dataset_path = Path(dataset_path)
    if any(part.lower() == "uci" for part in dataset_path.parts):
        return load_uci_stream(dataset_path, max_points=max_points)
    if dataset_path.suffix.lower() == ".csv":
        return load_univariate_csv_stream(dataset_path, max_points=max_points)

    dataset = load_ucr_tsv(dataset_path)
    return build_stream_signal(dataset, series_index, series_count, balanced=balanced)


def run_synthetic_validation(
    output_dir: str | Path,
    window_size: int = 10,
    step: int = 1,
    standardize: bool = False,
    include_first_window: bool = True,
    use_rss: bool = True,
    use_cusum: bool = True,
) -> list[SyntheticValidationSummary]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[SyntheticValidationSummary] = []
    lines: list[str] = ["Synthetic validation report", ""]
    for spec in list_synthetic_validation_dataset_specs():
        stream = make_synthetic_segmentation_stream(spec.key, segment_length=100)
        segments = _make_segments(
            stream,
            window_size,
            step,
            "expanding",
            "basic",
            standardize=standardize,
            use_rss=use_rss,
            use_cusum=use_cusum,
        )
        clusterers = create_default_clusterers(
            window_mode="expanding",
            feature_profile="basic",
            standardized_features=standardize,
        )
        online_labels_by_method = _process_segments(clusterers, segments)
        evaluation_labels_by_method = _labels_for_evaluation(
            clusterers,
            segments,
            online_labels_by_method,
            window_mode="expanding",
        )
        true_boundaries = _true_boundaries(stream.source_labels)
        lines.append(f"[{spec.name}]")
        for method_name, labels in evaluation_labels_by_method.items():
            metrics = _synthetic_validation_metrics(stream, segments, labels, true_boundaries)
            summary = SyntheticValidationSummary(
                dataset=spec.name,
                method=method_name,
                segment_count=len(segments),
                true_boundary_count=len(true_boundaries),
                boundary_mae=metrics["boundary_mae"],
                boundary_max_error=metrics["boundary_max_error"],
                segment_purity=metrics["segment_purity"],
                cluster_count=int(metrics["cluster_count"]),
                noise_ratio=metrics["noise_ratio"],
                largest_cluster_ratio=metrics["largest_cluster_ratio"],
                score=metrics["score"],
                passed=metrics["passed"],
            )
            summaries.append(summary)
            lines.append(
                "  "
                f"{method_name}: pass={summary.passed}, "
                f"segments={summary.segment_count}, "
                f"boundaries={summary.true_boundary_count}, "
                f"boundary_mae={summary.boundary_mae:.1f}, "
                f"boundary_max={summary.boundary_max_error:.1f}, "
                f"purity={summary.segment_purity:.3f}, "
                f"clusters={summary.cluster_count}, "
                f"noise={summary.noise_ratio:.1%}, "
                f"largest={summary.largest_cluster_ratio:.1%}, "
                f"score={summary.score:.3f}"
            )
        lines.append("")

    report_path = output_dir / "synthetic_validation_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return summaries


def run_synthetic_boundary_metrics_benchmark(
    output_dir: str | Path,
    runs_per_dataset: int = 10,
    window_size: int = 10,
    step: int = 1,
    standardize: bool = True,
    include_first_window: bool = True,
    use_rss: bool = False,
    use_cusum: bool = False,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if runs_per_dataset <= 0:
        raise ValueError("runs_per_dataset must be greater than 0")

    specs = list_synthetic_dataset_specs()
    lines: list[str] = [
        "Synthetic boundary-metrics benchmark",
        f"Runs per dataset: {runs_per_dataset}",
        f"Window size: {window_size}",
        f"Detectors: {'RSS/CUSUM' if use_rss or use_cusum else 'feature distance only'}",
        "",
    ]

    for spec in specs:
        per_method: dict[str, list[BoundaryMetrics]] = {}
        for _ in range(runs_per_dataset):
            stream = make_synthetic_segmentation_stream(spec.key, segment_length=100)
            segments = _make_segments(
                stream,
                window_size,
                step,
                "expanding",
                "basic",
                standardize=standardize,
                use_rss=use_rss,
                use_cusum=use_cusum,
            )
            clusterers = create_default_clusterers(
                window_mode="expanding",
                feature_profile="basic",
                standardized_features=standardize,
            )
            online_labels_by_method = _process_segments(clusterers, segments)
            evaluation_labels_by_method = _labels_for_evaluation(
                clusterers,
                segments,
                online_labels_by_method,
                window_mode="expanding",
            )
            boundary_metrics_by_method = _compute_boundary_metrics_by_method(
                stream.source_labels,
                segments,
                evaluation_labels_by_method,
                boundary_tolerance=_default_boundary_tolerance_from_segments(segments),
            )
            for method_name, metrics in boundary_metrics_by_method.items():
                if metrics is None:
                    continue
                per_method.setdefault(method_name, []).append(metrics)

        lines.append(f"[{spec.name}]")
        for method_name in sorted(per_method):
            aggregated = _aggregate_boundary_metrics(per_method[method_name], method_name)
            lines.extend(_format_boundary_metrics_block(method_name, aggregated))
        lines.append("")

    report_path = output_dir / "synthetic_boundary_metrics_benchmark.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def run_synthetic_full_metrics_benchmark(
    output_dir: str | Path,
    runs_per_dataset: int = 20,
    window_size: int = 10,
    step: int = 1,
    include_first_window: bool = True,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if runs_per_dataset <= 0:
        raise ValueError("runs_per_dataset must be greater than 0")

    specs = list_synthetic_dataset_specs()
    settings_grid = [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
    ]
    lines: list[str] = [
        "Synthetic full-metrics benchmark",
        f"Runs per dataset: {runs_per_dataset}",
        f"Window size: {window_size}",
        f"Step: {step}",
        "Metric sets: boundary metrics + cluster quality metrics",
        "",
    ]

    for spec in specs:
        lines.append(f"[{spec.name}]")
        for standardize, use_detectors in settings_grid:
            setting_title = (
                f"standardized={'yes' if standardize else 'no'}, "
                f"detectors={'RSS/CUSUM' if use_detectors else 'feature distance only'}"
            )
            lines.append(f"  Settings: {setting_title}")

            per_method_boundary: dict[str, list[BoundaryMetrics]] = {}
            per_method_quality: dict[str, list[dict[str, float | int]]] = {}

            for run_index in range(runs_per_dataset):
                stream = make_synthetic_segmentation_stream(
                    spec.key,
                    segment_length=100,
                    noise_seed=10_000 * specs.index(spec) + run_index,
                )
                segments = _make_segments(
                    stream,
                    window_size,
                    step,
                    "expanding",
                    "basic",
                    standardize=standardize,
                    use_rss=use_detectors,
                    use_cusum=use_detectors,
                )
                clusterers = create_default_clusterers(
                    window_mode="expanding",
                    feature_profile="basic",
                    standardized_features=standardize,
                )
                online_labels_by_method = _process_segments(clusterers, segments)
                evaluation_labels_by_method = _labels_for_evaluation(
                    clusterers,
                    segments,
                    online_labels_by_method,
                    window_mode="expanding",
                )
                boundary_metrics_by_method = _compute_boundary_metrics_by_method(
                    stream.source_labels,
                    segments,
                    evaluation_labels_by_method,
                    boundary_tolerance=_default_boundary_tolerance_from_segments(segments),
                )
                for method_name, metrics in boundary_metrics_by_method.items():
                    if metrics is not None:
                        per_method_boundary.setdefault(method_name, []).append(metrics)

                for method_name, labels in evaluation_labels_by_method.items():
                    quality_metrics = _synthetic_cluster_quality_metrics(stream, segments, labels)
                    per_method_quality.setdefault(method_name, []).append(quality_metrics)

            for method_name in sorted(per_method_quality):
                boundary_summary = _aggregate_boundary_metrics(
                    per_method_boundary.get(method_name, []),
                    method_name,
                ) if per_method_boundary.get(method_name) else None
                quality_summary = _aggregate_cluster_quality_metrics(
                    per_method_quality[method_name],
                    method_name,
                )
                lines.extend(_format_full_metrics_block(
                    method_name,
                    boundary_summary,
                    quality_summary,
                ))
            lines.append("")

    report_path = output_dir / "synthetic_full_metrics_benchmark.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))



def run_synthetic_recommended_metrics_benchmark(
    output_dir: str | Path,
    runs_per_dataset: int = 30,
    window_size: int = 10,
    step: int = 1,
    include_first_window: bool = True,
) -> None:
    """Benchmark only the recommended configuration: normalized features, no RSS/CUSUM."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if runs_per_dataset <= 0:
        raise ValueError("runs_per_dataset must be greater than 0")

    specs = list_synthetic_dataset_specs()
    lines: list[str] = [
        "Synthetic recommended full-metrics benchmark",
        f"Runs per dataset: {runs_per_dataset}",
        f"Window size: {window_size}",
        f"Step: {step}",
        "Settings: standardized=yes, detectors=feature distance only",
        "Metric sets: boundary metrics + cluster quality metrics",
        "",
    ]

    for spec in specs:
        lines.append(f"[{spec.name}]")
        per_method_boundary: dict[str, list[BoundaryMetrics]] = {}
        per_method_quality: dict[str, list[dict[str, float | int]]] = {}

        for run_index in range(runs_per_dataset):
            stream = make_synthetic_segmentation_stream(
                spec.key,
                segment_length=100,
                noise_seed=10_000 * specs.index(spec) + run_index,
            )
            segments = _make_segments(
                stream,
                window_size,
                step,
                "expanding",
                "basic",
                standardize=True,
                use_rss=False,
                use_cusum=False,
            )
            clusterers = create_default_clusterers(
                window_mode="expanding",
                feature_profile="basic",
                standardized_features=True,
            )
            online_labels_by_method = _process_segments(clusterers, segments)
            evaluation_labels_by_method = _labels_for_evaluation(
                clusterers,
                segments,
                online_labels_by_method,
                window_mode="expanding",
            )
            boundary_metrics_by_method = _compute_boundary_metrics_by_method(
                stream.source_labels,
                segments,
                evaluation_labels_by_method,
                boundary_tolerance=_default_boundary_tolerance_from_segments(segments),
            )
            for method_name, metrics in boundary_metrics_by_method.items():
                if metrics is not None:
                    per_method_boundary.setdefault(method_name, []).append(metrics)

            for method_name, labels in evaluation_labels_by_method.items():
                quality_metrics = _synthetic_cluster_quality_metrics(stream, segments, labels)
                per_method_quality.setdefault(method_name, []).append(quality_metrics)

        for method_name in sorted(per_method_quality):
            boundary_summary = (
                _aggregate_boundary_metrics(per_method_boundary.get(method_name, []), method_name)
                if per_method_boundary.get(method_name)
                else None
            )
            quality_summary = _aggregate_cluster_quality_metrics(
                per_method_quality[method_name],
                method_name,
            )
            lines.extend(_format_full_metrics_block(
                method_name,
                boundary_summary,
                quality_summary,
            ))
        lines.append("")

    report_path = output_dir / "synthetic_recommended_full_metrics_30runs.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))



def run_synthetic_realtime_metrics_benchmark(
    output_dir: str | Path,
    runs_per_dataset: int = 30,
    window_size: int = 10,
    step: int = 1,
    include_first_window: bool = True,
) -> None:
    """Benchmark the true realtime path: causal segmenter + online scaler + online clusterers."""
    del step, include_first_window
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if runs_per_dataset <= 0:
        raise ValueError("runs_per_dataset must be greater than 0")

    specs = list_synthetic_dataset_specs()
    lines: list[str] = [
        "Synthetic FUSED algorithm-owned realtime full-metrics benchmark",
        f"Runs per dataset: {runs_per_dataset}",
        f"Window size: {window_size}",
        "Settings: standardized=yes, RSS/CUSUM=off, fused probe+commit algorithm-owned windows",
        "Metric sets: boundary metrics + cluster quality metrics",
        "Labels: raw online algorithm output from commit_from_probe(), dense-id remap only; no label merge/split postprocessing",
        "",
    ]

    for spec in specs:
        lines.append(f"[{spec.name}]")
        per_method_boundary: dict[str, list[BoundaryMetrics]] = {}
        per_method_quality: dict[str, list[dict[str, float | int]]] = {}

        for run_index in range(runs_per_dataset):
            stream = make_synthetic_segmentation_stream(
                spec.key,
                segment_length=100,
                noise_seed=10_000 * specs.index(spec) + run_index,
            )
            segments_by_method, _online_labels_by_method, evaluation_labels_by_method, _clusterers = _run_true_realtime_algorithm(
                stream=stream,
                window_size=window_size,
                window_mode="expanding",
                feature_profile="basic",
                standardize=True,
                use_rss=False,
                use_cusum=False,
            )
            for method_name, labels in evaluation_labels_by_method.items():
                method_segments = segments_by_method[method_name]
                boundary_metrics_by_method = _compute_boundary_metrics_by_method(
                    stream.source_labels,
                    method_segments,
                    {method_name: labels},
                    boundary_tolerance=_default_boundary_tolerance_from_segments(method_segments),
                )
                metrics = boundary_metrics_by_method.get(method_name)
                if metrics is not None:
                    per_method_boundary.setdefault(method_name, []).append(metrics)
                quality_metrics = _synthetic_cluster_quality_metrics(stream, method_segments, labels)
                per_method_quality.setdefault(method_name, []).append(quality_metrics)

        for method_name in sorted(per_method_quality):
            boundary_summary = (
                _aggregate_boundary_metrics(per_method_boundary.get(method_name, []), method_name)
                if per_method_boundary.get(method_name)
                else None
            )
            quality_summary = _aggregate_cluster_quality_metrics(
                per_method_quality[method_name],
                method_name,
            )
            lines.extend(_format_full_metrics_block(
                method_name,
                boundary_summary,
                quality_summary,
            ))
        lines.append("")

    report_path = output_dir / "synthetic_true_realtime_metrics_30runs.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

def _aggregate_boundary_metrics(metrics_list: list[BoundaryMetrics], method_name: str) -> BoundaryMetrics:
    if not metrics_list:
        raise ValueError("metrics_list must not be empty")

    def avg(values: list[float | None]) -> float | None:
        finite = [float(value) for value in values if value is not None and np.isfinite(value)]
        return float(np.mean(finite)) if finite else None

    tp = int(sum(metric.tp or 0 for metric in metrics_list))
    fp = int(sum(metric.fp or 0 for metric in metrics_list))
    fn = int(sum(metric.fn or 0 for metric in metrics_list))
    tn = int(sum(metric.tn or 0 for metric in metrics_list))
    far = fp / max(1, fp + tn)
    frr = fn / max(1, fn + tp)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)

    return BoundaryMetrics(
        method=method_name,
        tolerance=int(round(float(np.mean([metric.tolerance for metric in metrics_list])))),
        true_boundary_count=int(round(float(np.mean([metric.true_boundary_count for metric in metrics_list])))),
        predicted_boundary_count=int(round(float(np.mean([metric.predicted_boundary_count for metric in metrics_list])))),
        boundary_mae=avg([metric.boundary_mae for metric in metrics_list]),
        boundary_median_error=avg([metric.boundary_median_error for metric in metrics_list]),
        boundary_max_error=avg([metric.boundary_max_error for metric in metrics_list]),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        far=far,
        frr=frr,
        accuracy=accuracy,
        recall=recall,
        precision=precision,
    )


def _aggregate_cluster_quality_metrics(
    metrics_list: list[dict[str, float | int]],
    method_name: str,
) -> dict[str, float | int]:
    if not metrics_list:
        raise ValueError("metrics_list must not be empty")

    def avg(key: str) -> float:
        values = [float(metric[key]) for metric in metrics_list if key in metric and np.isfinite(float(metric[key]))]
        return float(np.mean(values)) if values else 0.0

    return {
        "method": method_name,
        "windows": avg("windows"),
        "cluster_count": avg("cluster_count"),
        "noise_count": avg("noise_count"),
        "noise_ratio": avg("noise_ratio"),
        "largest_cluster_ratio": avg("largest_cluster_ratio"),
        "label_switch_ratio": avg("label_switch_ratio"),
        "visual_run_count": avg("visual_run_count"),
        "mean_visual_run_length": avg("mean_visual_run_length"),
        "short_visual_run_ratio": avg("short_visual_run_ratio"),
        "transitions_per_100_samples": avg("transitions_per_100_samples"),
        "entropy": avg("entropy"),
        "purity": avg("purity"),
        "score": avg("score"),
    }


def _synthetic_cluster_quality_metrics(
    stream: StreamSignal,
    segments: list[WindowSegment],
    labels: list[int],
) -> dict[str, float | int]:
    sample_labels = window_labels_to_sample_labels(
        len(stream.signal),
        segments,
        labels,
        min_run_length=1,
        stability=1,
        smooth=False,
    )
    source_classes = [
        int(stream.source_labels[min(segment.center, len(stream.source_labels) - 1)])
        for segment in segments
    ]
    cluster_metrics = cluster_quality_metrics(labels, source_classes, sample_labels=sample_labels)
    return {
        "windows": float(cluster_metrics.windows),
        "cluster_count": float(cluster_metrics.cluster_count),
        "noise_count": float(cluster_metrics.noise_count),
        "noise_ratio": float(cluster_metrics.noise_ratio),
        "largest_cluster_ratio": float(cluster_metrics.largest_cluster_ratio),
        "label_switch_ratio": float(cluster_metrics.label_switch_ratio),
        "visual_run_count": float(cluster_metrics.visual_run_count),
        "mean_visual_run_length": float(cluster_metrics.mean_visual_run_length),
        "short_visual_run_ratio": float(cluster_metrics.short_visual_run_ratio),
        "transitions_per_100_samples": float(cluster_metrics.transitions_per_100_samples),
        "entropy": float(cluster_metrics.entropy),
        "purity": float(cluster_metrics.purity),
        "score": float(cluster_metrics.score),
    }


def _format_full_metrics_block(
    method_name: str,
    boundary_metrics: BoundaryMetrics | None,
    cluster_metrics: dict[str, float | int],
) -> list[str]:
    lines = [f"  Method: {method_name}"]
    lines.extend(
        [
            f"    Settings summary:",
            f"      windows average: {_format_float_or_na(cluster_metrics.get('windows', None))}",
            f"      cluster count average: {_format_float_or_na(cluster_metrics.get('cluster_count', None))}",
            f"      noise windows average: {_format_float_or_na(cluster_metrics.get('noise_count', None))}",
            f"      noise ratio average: {_format_float_or_na(cluster_metrics.get('noise_ratio', None))}",
            f"      largest cluster ratio average: {_format_float_or_na(cluster_metrics.get('largest_cluster_ratio', None))}",
            f"      label switch ratio average: {_format_float_or_na(cluster_metrics.get('label_switch_ratio', None))}",
            f"      visual run count average: {_format_float_or_na(cluster_metrics.get('visual_run_count', None))}",
            f"      mean visual run length average: {_format_float_or_na(cluster_metrics.get('mean_visual_run_length', None))}",
            f"      short visual run ratio average: {_format_float_or_na(cluster_metrics.get('short_visual_run_ratio', None))}",
            f"      transitions per 100 samples average: {_format_float_or_na(cluster_metrics.get('transitions_per_100_samples', None))}",
            f"      entropy average: {_format_float_or_na(cluster_metrics.get('entropy', None))}",
            f"      purity average: {_format_float_or_na(cluster_metrics.get('purity', None))}",
            f"      score average: {_format_float_or_na(cluster_metrics.get('score', None))}",
        ]
    )
    lines.extend(
        [
            f"    Boundary metrics:",
        ]
    )
    lines.extend([f"      {line.strip()}" for line in _format_boundary_metrics_block(method_name, boundary_metrics)[1:]])
    return lines


def _process_segments(
    clusterers: list[StreamClusterer],
    segments: list[WindowSegment],
) -> dict[str, list[int]]:
    labels_by_method: dict[str, list[int]] = {clusterer.name: [] for clusterer in clusterers}
    for segment in segments:
        for clusterer in clusterers:
            label = clusterer.fit_predict_one(segment.feature, segment.index)
            labels_by_method[clusterer.name].append(label)
    return labels_by_method


def _synthetic_validation_metrics(
    stream: StreamSignal,
    segments: list[WindowSegment],
    labels: list[int],
    true_boundaries: list[int],
) -> dict[str, float | bool]:
    sample_labels = window_labels_to_sample_labels(
        len(stream.signal),
        segments,
        labels,
        min_run_length=1,
        stability=1,
        smooth=False,
    )
    source_classes = [
        int(stream.source_labels[min(segment.center, len(stream.source_labels) - 1)])
        for segment in segments
    ]
    cluster_metrics = cluster_quality_metrics(labels, source_classes, sample_labels=sample_labels)
    predicted_boundaries = [segment.end for segment in segments[:-1]]
    boundary_errors = [
        min((abs(boundary - predicted) for predicted in predicted_boundaries), default=len(stream.signal))
        for boundary in true_boundaries
    ]
    boundary_mae = float(np.mean(boundary_errors)) if boundary_errors else 0.0
    boundary_max_error = float(np.max(boundary_errors)) if boundary_errors else 0.0
    segment_purity = _segment_purity(stream.source_labels, segments)
    passed = (
        boundary_mae <= max(10.0, len(stream.signal) * 0.02)
        and boundary_max_error <= max(20.0, len(stream.signal) * 0.04)
        and segment_purity >= 0.8
        and cluster_metrics.noise_ratio <= 0.4
    )
    return {
        "boundary_mae": boundary_mae,
        "boundary_max_error": boundary_max_error,
        "segment_purity": segment_purity,
        "cluster_count": float(cluster_metrics.cluster_count),
        "noise_ratio": float(cluster_metrics.noise_ratio),
        "largest_cluster_ratio": float(cluster_metrics.largest_cluster_ratio),
        "score": float(cluster_metrics.score),
        "passed": passed,
    }


def _labels_for_evaluation(
    clusterers: list[StreamClusterer],
    segments: list[WindowSegment],
    online_labels_by_method: dict[str, list[int]],
    window_mode: str,
) -> dict[str, list[int]]:
    """Return raw online algorithm labels, only remapped to dense ids.

    This function intentionally does not merge, split, smooth, or otherwise repair
    labels after clustering. Remapping preserves equality relationships and only
    makes labels easier to read in reports and plots.
    """
    del clusterers, segments, window_mode
    return {method_name: remap_labels(list(labels)) for method_name, labels in online_labels_by_method.items()}


def _labels_for_output(
    clusterers: list[StreamClusterer],
    segments: list[WindowSegment],
    online_labels_by_method: dict[str, list[int]],
    window_mode: str,
) -> dict[str, list[int]]:
    """Return raw online algorithm labels for CSV/plots.

    No final reassignment from model state is used here: saved outputs are the same
    label stream that the algorithm emitted online, with dense-id remapping only.
    """
    del clusterers, segments, window_mode
    return {method_name: remap_labels(list(labels)) for method_name, labels in online_labels_by_method.items()}


def _initial_realtime_warmup_count(
    segments: list[WindowSegment],
    window_size: int,
    include_first_window: bool = True,
) -> int:
    if not segments:
        return 0
    if not include_first_window:
        return 0

    warmup_count = 0
    warmup_limit = max(window_size, segments[0].end)
    for segment in segments:
        if warmup_count == 0 or segment.end <= warmup_limit:
            warmup_count += 1
            continue
        break
    return warmup_count


def _true_boundaries(source_labels: np.ndarray) -> list[int]:
    boundaries: list[int] = []
    for index in range(1, len(source_labels)):
        if source_labels[index] != source_labels[index - 1]:
            boundaries.append(index)
    return boundaries


def _segment_purity(source_labels: np.ndarray, segments: list[WindowSegment]) -> float:
    if not segments:
        return 0.0

    scores: list[float] = []
    for segment in segments:
        segment_labels = source_labels[segment.start : segment.end]
        if len(segment_labels) == 0:
            continue
        _, counts = np.unique(segment_labels, return_counts=True)
        scores.append(float(np.max(counts) / len(segment_labels)))
    return float(np.mean(scores)) if scores else 0.0



def remap_labels(labels: list[int]) -> list[int]:
    """Make cluster labels dense and stable for readable CSV files and plots."""
    mapping: dict[int, int] = {}
    next_label = 0
    remapped: list[int] = []
    for label in labels:
        if label == -1:
            remapped.append(-1)
            continue
        if label not in mapping:
            mapping[label] = next_label
            next_label += 1
        remapped.append(mapping[label])
    return remapped


def write_segments_csv(
    output_path: str | Path,
    segments: list[WindowSegment],
    labels: list[int],
    source_labels: np.ndarray,
) -> None:
    with Path(output_path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "window_index",
                "start",
                "end",
                "center",
                "cluster_label",
                "source_class_at_center",
            ]
        )
        for segment, label in zip(segments, labels):
            writer.writerow(
                [
                    segment.index,
                    segment.start,
                    segment.end,
                    segment.center,
                    label,
                    int(source_labels[min(segment.center, len(source_labels) - 1)]),
                ]
            )


def write_comparison(
    output_path: str | Path,
    source_labels: np.ndarray,
    segments: list[WindowSegment],
    labels_by_method: dict[str, list[int]],
    clusterers: list[StreamClusterer],
    boundary_metrics_by_method: dict[str, BoundaryMetrics | None] | None = None,
) -> None:
    lines = [
        "Streaming time-series clustering comparison",
        f"Windows processed: {len(segments)}",
        "",
    ]
    for method_name, labels in labels_by_method.items():
        metrics = (boundary_metrics_by_method or {}).get(method_name)
        lines.extend(_format_boundary_metrics_block(method_name, metrics))
        lines.append("")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def _format_run_report(
    labels_by_method: dict[str, list[int]],
    clusterers: list[StreamClusterer],
    boundary_metrics_by_method: dict[str, BoundaryMetrics | None] | None,
    source_labels: np.ndarray,
    segments: list[WindowSegment],
) -> str:
    lines = [
        "Streaming time-series clustering comparison",
        f"Windows processed: {len(segments)}",
        "",
    ]
    for method_name, labels in labels_by_method.items():
        metrics = (boundary_metrics_by_method or {}).get(method_name)
        lines.extend(_format_boundary_metrics_block(method_name, metrics))
        lines.append("")
    return "\n".join(lines).rstrip()


def _default_boundary_tolerance(window_size: int) -> int:
    return max(5, min(15, window_size // 6))


def _default_boundary_tolerance_from_segments(segments: list[WindowSegment]) -> int:
    if not segments:
        return 5
    median_length = int(np.median([segment.end - segment.start for segment in segments]))
    return max(5, min(15, max(1, median_length // 6)))


def _format_boundary_metrics_block(method_name: str, metrics: BoundaryMetrics | None) -> list[str]:
    if metrics is None:
        return [
            f"{method_name}:",
            "  boundary MAE: n/a",
            "  boundary max error: n/a",
            "  FAR: n/a",
            "  FRR: n/a",
            "  Accuracy: n/a",
            "  Recall: n/a",
            "  Precision: n/a",
        ]

    return [
        f"{method_name}:",
        f"  boundary MAE: {_format_float_or_na(metrics.boundary_mae)}",
        f"  boundary max error: {_format_float_or_na(metrics.boundary_max_error)}",
        f"  FAR: {_format_float_or_na(metrics.far)}",
        f"  FRR: {_format_float_or_na(metrics.frr)}",
        f"  Accuracy: {_format_float_or_na(metrics.accuracy)}",
        f"  Recall: {_format_float_or_na(metrics.recall)}",
        f"  Precision: {_format_float_or_na(metrics.precision)}",
    ]


def _format_boundary_annotations(
    boundary_metrics_by_method: dict[str, BoundaryMetrics | None] | None,
) -> dict[str, list[str]]:
    annotations: dict[str, list[str]] = {}
    if not boundary_metrics_by_method:
        return annotations

    for method_name, metrics in boundary_metrics_by_method.items():
        if metrics is None:
            annotations[method_name] = ["Boundary metrics", "n/a"]
            continue
        annotations[method_name] = [
            "Boundary metrics",
            f"MAE: {_format_float_or_na(metrics.boundary_mae)}",
            f"Max: {_format_float_or_na(metrics.boundary_max_error)}",
            f"FAR: {_format_float_or_na(metrics.far)}",
            f"FRR: {_format_float_or_na(metrics.frr)}",
            f"Acc: {_format_float_or_na(metrics.accuracy)}",
            f"Rec: {_format_float_or_na(metrics.recall)}",
            f"Prec: {_format_float_or_na(metrics.precision)}",
        ]
    return annotations


def _format_float_or_na(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _compute_boundary_metrics_by_method(
    source_labels: np.ndarray,
    segments: list[WindowSegment],
    labels_by_method: dict[str, list[int]],
    boundary_tolerance: int,
) -> dict[str, BoundaryMetrics | None]:
    return {
        method_name: _compute_boundary_metrics(
            source_labels,
            segments,
            labels,
            boundary_tolerance=boundary_tolerance,
            method_name=method_name,
        )
        for method_name, labels in labels_by_method.items()
    }


def _compute_boundary_metrics(
    source_labels: np.ndarray,
    segments: list[WindowSegment],
    labels: list[int],
    boundary_tolerance: int,
    method_name: str,
) -> BoundaryMetrics | None:
    if len(source_labels) == 0:
        return None

    true_boundaries = _true_boundaries(source_labels)
    if not true_boundaries:
        return None

    sample_labels = window_labels_to_sample_labels(
        len(source_labels),
        segments,
        labels,
        min_run_length=1,
        stability=1,
        smooth=False,
    )
    predicted_boundaries = _sample_label_boundaries(sample_labels)

    boundary_errors = [
        min((abs(true_boundary - predicted) for predicted in predicted_boundaries), default=float("inf"))
        for true_boundary in true_boundaries
    ]
    finite_errors = [float(error) for error in boundary_errors if np.isfinite(error)]
    boundary_mae = float(np.mean(finite_errors)) if finite_errors else None
    boundary_max_error = float(np.max(finite_errors)) if finite_errors else None

    true_mask = _boundary_mask(len(source_labels), true_boundaries, boundary_tolerance)
    predicted_mask = _boundary_mask(len(source_labels), predicted_boundaries, boundary_tolerance)

    tp = int(np.sum(true_mask & predicted_mask))
    fp = int(np.sum(~true_mask & predicted_mask))
    fn = int(np.sum(true_mask & ~predicted_mask))
    tn = int(np.sum(~true_mask & ~predicted_mask))

    far = fp / max(1, fp + tn)
    frr = fn / max(1, fn + tp)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)

    return BoundaryMetrics(
        method=method_name,
        tolerance=boundary_tolerance,
        true_boundary_count=len(true_boundaries),
        predicted_boundary_count=len(predicted_boundaries),
        boundary_mae=boundary_mae,
        boundary_median_error=None,
        boundary_max_error=boundary_max_error,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        far=far,
        frr=frr,
        accuracy=accuracy,
        recall=recall,
        precision=precision,
    )


def _sample_label_boundaries(labels: np.ndarray) -> list[int]:
    boundaries: list[int] = []
    for index in range(1, len(labels)):
        if labels[index] != labels[index - 1]:
            boundaries.append(index)
    return boundaries


def _boundary_mask(length: int, boundaries: list[int], tolerance: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    if length <= 0:
        return mask

    radius = max(0, tolerance)
    for boundary in boundaries:
        start = max(0, boundary - radius)
        end = min(length, boundary + radius + 1)
        mask[start:end] = True
    return mask


def _model_state_text(clusterer: StreamClusterer | None) -> str:
    if clusterer is None:
        return "no data"
    if hasattr(clusterer, "microclusters"):
        return f"active microclusters: {len(clusterer.microclusters)}"
    if hasattr(clusterer, "p_microclusters") and hasattr(clusterer, "o_microclusters"):
        return (
            f"potential microclusters: {len(clusterer.p_microclusters)}, "
            f"outlier microclusters: {len(clusterer.o_microclusters)}"
        )
    return "no extra data"
```

## src/stream_ts_clustering/postprocessing.py

```python

from __future__ import annotations

from collections import Counter

import numpy as np

from .preprocessing import WindowSegment


def window_labels_to_sample_labels(
    signal_length: int,
    segments: list[WindowSegment],
    labels: list[int],
    min_run_length: int = 24,
    stability: int = 3,
    smooth: bool = False,
) -> np.ndarray:
    """Convert window labels to per-sample labels without changing label identity.

    The extra arguments are kept for API compatibility, but no label smoothing,
    short-run merging, or temporal repair is applied. A sample receives the label
    of the segment covering it; uncovered tail samples inherit only the last known
    label so the full signal can be drawn.
    """
    del min_run_length, stability, smooth

    votes: list[Counter[int]] = [Counter() for _ in range(signal_length)]
    for segment, label in zip(segments, labels):
        start = max(0, segment.start)
        end = min(signal_length, segment.end)
        for index in range(start, end):
            votes[index][int(label)] += 1

    sample_labels = np.full(signal_length, -1, dtype=int)
    previous_label = -1
    for index, counter in enumerate(votes):
        if not counter:
            sample_labels[index] = previous_label
            continue
        non_noise = {label: count for label, count in counter.items() if label != -1}
        selected_counter = non_noise or dict(counter)
        sample_labels[index] = max(
            selected_counter,
            key=lambda label: (selected_counter[label], label == previous_label),
        )
        previous_label = int(sample_labels[index])

    return sample_labels


def sample_label_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    return _runs(labels)


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    if len(labels) == 0:
        return []

    runs: list[tuple[int, int, int]] = []
    start = 0
    current = int(labels[0])
    for index in range(1, len(labels)):
        label = int(labels[index])
        if label != current:
            runs.append((start, index, current))
            start = index
            current = label
    runs.append((start, len(labels), current))
    return runs
```

## src/stream_ts_clustering/preprocessing.py

```python

from __future__ import annotations

from dataclasses import dataclass
from collections import deque

import numpy as np


@dataclass(frozen=True)
class WindowSegment:
    index: int
    start: int
    end: int
    center: int
    values: np.ndarray
    feature: np.ndarray


class FeatureScaler:
    """Causal feature scaler for expanding-window clustering.

    The scaler is deliberately not a label postprocessor: it only maps raw segment
    features into a distance space. It supports two use cases:

    * batch ``fit_transform`` for offline metrics;
    * causal ``transform_update`` for true realtime, where only past segments are
      available.

    To avoid unstable z-scores from the first 1-3 realtime segments, every feature is
    first passed through a fixed, interpretable transform. Online z-normalization is
    blended in only after several segments have been observed.
    """

    def __init__(
        self,
        n_features: int,
        clip_value: float = 5.0,
        min_scale: float = 0.25,
        warmup_count: int = 5,
    ) -> None:
        self.n_features = n_features
        self.clip_value = float(clip_value)
        self.min_scale = float(min_scale)
        self.warmup_count = max(2, int(warmup_count))
        self.count = 0
        self.mean = np.zeros(n_features, dtype=float)
        self.m2 = np.zeros(n_features, dtype=float)
        self.feature_weights = self._default_feature_weights(n_features)
        self.prior_scale = self._default_prior_scale(n_features)

    def fit_transform(self, features: list[np.ndarray]) -> list[np.ndarray]:
        if not features:
            return []
        matrix = np.vstack([self._pretransform(np.asarray(feature, dtype=float)) for feature in features])
        if matrix.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {matrix.shape[1]}")

        fixed_scaled = self._fixed_scale_matrix(matrix)
        if len(matrix) < self.warmup_count + 2:
            return [row.astype(float, copy=True) for row in fixed_scaled]

        median = np.median(matrix, axis=0)
        q25 = np.percentile(matrix, 25.0, axis=0)
        q75 = np.percentile(matrix, 75.0, axis=0)
        robust_scale = (q75 - q25) / 1.349
        std_scale = matrix.std(axis=0)
        scale = np.maximum(robust_scale, std_scale * 0.55)
        scale = np.maximum(scale, self.min_scale)
        z_scaled = np.clip((matrix - median) / scale, -self.clip_value, self.clip_value)
        z_scaled *= self.feature_weights

        # Sparse synthetic streams often contain only 3-6 expanding segments. A full
        # robust z-score on so few points can turn one transition segment into a fake
        # cluster, so batch mode uses the same mild fixed transform there.
        alpha = min(0.70, max(0.0, (len(matrix) - (self.warmup_count + 2)) / 14.0))
        scaled = (1.0 - alpha) * fixed_scaled + alpha * z_scaled
        return [row.astype(float, copy=True) for row in scaled]

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform a feature vector without updating online statistics."""
        x = np.asarray(x, dtype=float)
        if len(x) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(x)}")

        shaped = self._pretransform(x)
        fixed_scaled = self._fixed_scale_vector(shaped)
        if self.count < self.warmup_count:
            scaled = fixed_scaled
        else:
            variance = self.m2 / max(1, self.count - 1)
            scale = np.maximum(np.sqrt(np.maximum(variance, 0.0)), self.min_scale)
            z_scaled = np.clip((shaped - self.mean) / scale, -self.clip_value, self.clip_value)
            z_scaled *= self.feature_weights
            alpha = min(0.65, (self.count - self.warmup_count + 1) / 12.0)
            scaled = (1.0 - alpha) * fixed_scaled + alpha * z_scaled
        return scaled.astype(float, copy=True)

    def transform_update(self, x: np.ndarray) -> np.ndarray:
        """Transform a committed segment feature and then update statistics."""
        x = np.asarray(x, dtype=float)
        if len(x) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(x)}")
        scaled = self.transform(x)
        self._update(self._pretransform(x))
        return scaled

    def _fixed_scale_matrix(self, matrix: np.ndarray) -> np.ndarray:
        scaled = matrix / self.prior_scale
        scaled = np.clip(scaled, -self.clip_value, self.clip_value)
        return scaled * self.feature_weights

    def _fixed_scale_vector(self, x: np.ndarray) -> np.ndarray:
        scaled = x / self.prior_scale
        scaled = np.clip(scaled, -self.clip_value, self.clip_value)
        return scaled * self.feature_weights

    def _pretransform(self, x: np.ndarray) -> np.ndarray:
        transformed = x.astype(float, copy=True)

        # Basic/regime profile layout: 0..6 are level, robust-scale, trend, and
        # volatility features. Signed log compression keeps large real-world levels
        # from dominating while preserving mean shifts.
        for index in range(min(self.n_features, 7)):
            transformed[index] = np.sign(transformed[index]) * np.log1p(abs(transformed[index]))

        # Bounded 0..1 features are mapped to a symmetric range. Autocorrelation at
        # index 8 is already in [-1, 1] and is intentionally left unchanged.
        for index in (7, 9, 10):
            if index < self.n_features:
                transformed[index] = 2.0 * np.clip(transformed[index], 0.0, 1.0) - 1.0

        return np.nan_to_num(transformed, nan=0.0, posinf=self.clip_value, neginf=-self.clip_value)

    def _update(self, x: np.ndarray) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    @staticmethod
    def _default_feature_weights(n_features: int) -> np.ndarray:
        if n_features == 11:
            return np.array(
                [
                    0.82,  # mean
                    1.85,  # std
                    0.46,  # median
                    1.80,  # IQR
                    1.35,  # robust range
                    0.36,  # slope
                    1.85,  # diff std
                    0.34,  # zero crossings
                    0.42,  # autocorr
                    0.22,  # high frequency ratio
                    1.25,  # roughness / volatility ratio
                ],
                dtype=float,
            )
        return np.ones(n_features, dtype=float)

    @staticmethod
    def _default_prior_scale(n_features: int) -> np.ndarray:
        if n_features == 11:
            return np.array(
                [
                    1.40,
                    1.10,
                    1.40,
                    0.95,
                    1.20,
                    0.75,
                    1.05,
                    1.00,
                    1.00,
                    1.00,
                    1.00,
                ],
                dtype=float,
            )
        return np.ones(n_features, dtype=float)

def scale_segments(segments: list[WindowSegment], scaler: FeatureScaler | None = None) -> list[WindowSegment]:
    if not segments:
        return []
    normalizer = scaler or FeatureScaler(n_features=len(segments[0].feature))
    scaled_features = normalizer.fit_transform([segment.feature for segment in segments])
    return [
        WindowSegment(
            index=segment.index,
            start=segment.start,
            end=segment.end,
            center=segment.center,
            values=segment.values,
            feature=feature,
        )
        for segment, feature in zip(segments, scaled_features)
    ]


def extract_features(window: np.ndarray) -> np.ndarray:
    return extract_features_with_profile(window, profile="basic")


def extract_features_with_profile(window: np.ndarray, profile: str = "basic") -> np.ndarray:
    """Extract compact features from a univariate time-series window.

    The default ``basic`` profile keeps the old 11-dimensional layout for compatibility.
    ``shape`` and ``hybrid`` are real alternatives now, instead of aliases.
    """
    if profile not in {"basic", "shape", "hybrid"}:
        raise ValueError(f"Unsupported feature profile: {profile}")

    values = np.asarray(window, dtype=float)
    if len(values) == 0:
        raise ValueError("window must contain at least one value")

    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    diffs = np.diff(values)
    x_axis = np.arange(len(values), dtype=float)
    mean = float(values.mean())
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25.0, 75.0])
    iqr = float(q75 - q25)
    std = float(values.std())
    minimum = float(values.min())
    maximum = float(values.max())
    value_range = maximum - minimum
    q10, q90 = np.percentile(values, [10.0, 90.0])
    robust_range = float(q90 - q10)
    mad = float(np.median(np.abs(values - median)))
    centered = values - mean
    safe_std = std if std > 1e-8 else 1.0

    slope = 0.0
    if len(values) > 1:
        centered_x = x_axis - x_axis.mean()
        denom = float(np.dot(centered_x, centered_x))
        if denom > 0:
            slope = float(np.dot(centered_x, centered) / denom)

    diff_mean = float(diffs.mean()) if len(diffs) else 0.0
    diff_std = float(diffs.std()) if len(diffs) else 0.0
    zero_crossings = 0.0
    if len(centered) > 1:
        zero_crossings = float(np.sum(np.diff(np.signbit(centered)) != 0)) / max(1, len(centered) - 1)
    autocorr_lag_1 = _autocorrelation(centered / safe_std, lag=1)
    dominant_frequency, high_frequency_ratio, spectral_entropy = _spectral_features(centered / safe_std)
    roughness_ratio = float(np.tanh(diff_std / max(std, 1e-6))) if len(diffs) else 0.0

    if profile == "basic":
        # Robust regime-oriented layout. The old min/max entries are replaced by
        # median/IQR/robust range to reduce over-fragmentation from noisy extremes.
        return np.array(
            [
                mean,
                std,
                median,
                max(iqr, mad * 1.4826),
                robust_range,
                slope,
                diff_std,
                zero_crossings,
                autocorr_lag_1,
                high_frequency_ratio,
                roughness_ratio,
            ],
            dtype=float,
        )

    if profile == "shape":
        return np.array(
            [
                std,
                value_range,
                slope,
                diff_mean,
                diff_std,
                zero_crossings,
                autocorr_lag_1,
                dominant_frequency,
                high_frequency_ratio,
                spectral_entropy,
            ],
            dtype=float,
        )

    return np.array(
        [
            mean,
            std,
            median,
            iqr,
            minimum,
            maximum,
            value_range,
            slope,
            diff_mean,
            diff_std,
            zero_crossings,
            autocorr_lag_1,
            dominant_frequency,
            high_frequency_ratio,
            spectral_entropy,
        ],
        dtype=float,
    )


def _autocorrelation(values: np.ndarray, lag: int) -> float:
    if len(values) <= lag:
        return 0.0
    left = values[:-lag]
    right = values[lag:]
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(left, right) / denom)


def _spectral_features(values: np.ndarray) -> tuple[float, float, float]:
    if len(values) < 4:
        return 0.0, 0.0, 0.0

    spectrum = np.abs(np.fft.rfft(values)) ** 2
    if len(spectrum) <= 1:
        return 0.0, 0.0, 0.0
    spectrum = spectrum[1:]
    total_energy = float(spectrum.sum())
    if total_energy <= 1e-12:
        return 0.0, 0.0, 0.0

    dominant_index = int(np.argmax(spectrum)) + 1
    dominant_frequency = dominant_index / max(1, len(values))
    split = max(1, int(np.ceil(len(spectrum) * 2.0 / 3.0)))
    high_frequency_ratio = float(spectrum[split:].sum() / total_energy) if split < len(spectrum) else 0.0
    probabilities = spectrum / total_energy
    entropy = -float(np.sum(probabilities * np.log(probabilities + 1e-12)))
    spectral_entropy = entropy / max(np.log(len(probabilities) + 1e-12), 1e-12)
    return dominant_frequency, high_frequency_ratio, spectral_entropy


def make_expanding_windows_from_ranges(
    signal: np.ndarray,
    ranges: list[tuple[int, int]],
    min_window_size: int,
    feature_profile: str = "basic",
    standardize: bool = True,
    max_window_size: int | None = None,
    distance_threshold: float = 2.5,
    std_ratio_threshold: float = 1.25,
    diff_std_ratio_threshold: float = 1.45,
    use_rss: bool = False,
    rss_threshold: float = 12.0,
    use_cusum: bool = False,
    cusum_threshold: float = 8.0,
    cusum_drift: float = 0.25,
    change_patience: int = 5,
) -> list[WindowSegment]:
    """Build expanding windows and close them when a local regime change is detected."""
    if min_window_size <= 1:
        raise ValueError("min_window_size must be greater than 1")
    if max_window_size is not None and max_window_size < min_window_size:
        raise ValueError("max_window_size must be greater than or equal to min_window_size")

    values = np.asarray(signal, dtype=float)
    segments: list[WindowSegment] = []

    for range_start, range_end in ranges:
        if range_end <= range_start:
            continue
        series_length = range_end - range_start
        short_series = series_length <= 240
        start = range_start

        while start + min_window_size <= range_end:
            initial_end = start + min_window_size
            reference_values = np.asarray(values[start:initial_end], dtype=float)
            reference_feature = extract_features_with_profile(reference_values, profile=feature_profile)
            # For the robust basic feature layout we do not infer period from the
            # feature vector: short FFT estimates are too unstable for 100-sample
            # synthetic streams. Use the minimum expanding window as the reference
            # tail length and let feature/variance evidence close the segment.
            estimated_period = min_window_size

            ready_gap = max(4, min_window_size // 2)
            patience = change_patience
            local_distance_threshold = distance_threshold
            local_rss_threshold = rss_threshold
            local_cusum_threshold = cusum_threshold
            local_cusum_drift = cusum_drift
            if short_series:
                ready_gap = max(4, min_window_size // 2)
                patience = max(2, change_patience - 1)

            feature_close_ready = min(
                start + max(min_window_size + ready_gap, estimated_period),
                range_end,
            )
            tail_length = max(min_window_size, min(estimated_period, min_window_size * 2))
            reference_tail_values = np.asarray(values[start : min(start + tail_length, range_end)], dtype=float)
            reference_tail_feature = extract_features_with_profile(reference_tail_values, profile=feature_profile)

            detector = _WindowChangeDetector(
                reference_values,
                use_rss=use_rss,
                rss_threshold=local_rss_threshold,
                use_cusum=use_cusum,
                cusum_threshold=local_cusum_threshold,
                cusum_drift=local_cusum_drift,
                change_patience=patience,
            )

            end = initial_end
            while end < range_end:
                candidate_end = end + 1
                if max_window_size is not None and candidate_end - start > max_window_size:
                    break

                candidate_values = np.asarray(values[start:candidate_end], dtype=float)
                candidate_feature = extract_features_with_profile(candidate_values, profile=feature_profile)
                feature_distance = _relative_feature_distance(reference_feature, candidate_feature)

                feature_distance_trigger = (
                    candidate_end >= feature_close_ready
                    and feature_distance > local_distance_threshold
                )

                candidate_std = float(np.std(candidate_values))
                reference_std = max(float(np.std(reference_values)), 1e-6)
                candidate_diff_std = float(np.std(np.diff(candidate_values))) if len(candidate_values) > 1 else 0.0
                reference_diff_std = max(float(np.std(np.diff(reference_values))), 1e-6)
                mean_delta = abs(float(np.mean(candidate_values)) - float(np.mean(reference_values)))

                tail_ready = candidate_end >= feature_close_ready and candidate_end - start >= min_window_size + tail_length
                if tail_ready:
                    tail_values = np.asarray(values[candidate_end - tail_length : candidate_end], dtype=float)
                    tail_mean_delta = abs(float(np.mean(tail_values)) - float(np.mean(reference_values)))
                    tail_std = float(np.std(tail_values))
                    tail_diff_std = float(np.std(np.diff(tail_values))) if len(tail_values) > 1 else 0.0
                    tail_feature = extract_features_with_profile(tail_values, profile=feature_profile)
                    tail_feature_distance = _relative_feature_distance(reference_tail_feature, tail_feature)
                else:
                    tail_mean_delta = 0.0
                    tail_std = 0.0
                    tail_diff_std = 0.0
                    tail_feature_distance = 0.0

                level_threshold = max(reference_std * 1.75, 0.65)
                level_shift_evidence = (
                    tail_ready
                    and tail_mean_delta > level_threshold
                )
                strong_level_evidence = (
                    level_shift_evidence
                    and tail_mean_delta > max(reference_std * 2.80, level_threshold + 0.75)
                )
                scale_shift_evidence = (
                    tail_ready
                    and (
                        (
                            candidate_diff_std > max(reference_diff_std * max(1.25, diff_std_ratio_threshold * 0.88), 0.25)
                            and tail_diff_std > max(reference_diff_std * max(1.38, diff_std_ratio_threshold * 0.95), 0.25)
                        )
                        or (
                            candidate_std > max(reference_std * max(1.45, std_ratio_threshold * 1.05), 0.25)
                            and tail_std > max(reference_std * max(1.55, std_ratio_threshold * 1.12), 0.25)
                            and tail_diff_std > max(reference_diff_std * 1.25, 0.25)
                        )
                        or (
                            ((candidate_end - start) >= 3 * min_window_size or level_shift_evidence)
                            and tail_std < reference_std / max(1.45, std_ratio_threshold * 1.05)
                            and tail_diff_std < reference_diff_std / 1.35
                            and tail_feature_distance > local_distance_threshold * 0.70
                        )
                        or (
                            tail_diff_std > max(reference_diff_std * max(1.90, diff_std_ratio_threshold * 1.03), 0.30)
                            or tail_std > max(reference_std * max(1.75, std_ratio_threshold * 1.13), 0.25)
                        )
                        or (
                            ((candidate_end - start) >= 3 * min_window_size or level_shift_evidence)
                            and tail_std < reference_std / 1.75
                            and tail_diff_std < reference_diff_std / 1.65
                        )
                    )
                )
                enough_scale_context = (candidate_end - start) >= (2 * min_window_size)
                feature_distance_trigger = feature_distance_trigger and (
                    strong_level_evidence or (scale_shift_evidence and enough_scale_context)
                )
                tail_evidence_trigger = tail_ready and enough_scale_context and (
                    strong_level_evidence or scale_shift_evidence
                )
                variance_shift_trigger = (
                    tail_ready
                    and candidate_end >= feature_close_ready
                    and mean_delta <= reference_std * 0.95
                    and (
                        (
                            candidate_diff_std > max(reference_diff_std * max(1.25, diff_std_ratio_threshold * 0.88), 0.25)
                            and tail_diff_std > max(reference_diff_std * max(1.40, diff_std_ratio_threshold * 0.95), 0.25)
                        )
                        or (
                            candidate_std > max(reference_std * max(1.55, std_ratio_threshold * 1.10), 0.25)
                            and tail_std > max(reference_std * max(1.65, std_ratio_threshold * 1.18), 0.25)
                            and tail_diff_std > max(reference_diff_std * 1.25, 0.25)
                        )
                    )
                )

                tail_distance_trigger = tail_ready and tail_feature_distance > local_distance_threshold * 1.35

                detector_trigger = detector.changed(float(values[end]))
                detector_confirmed = (
                    detector_trigger
                    and candidate_end >= feature_close_ready
                    and (
                        variance_shift_trigger
                        or (
                            mean_delta <= reference_std * 1.10
                            and feature_distance > local_distance_threshold * 0.25
                        )
                    )
                )

                if feature_distance_trigger or variance_shift_trigger or tail_evidence_trigger or detector_confirmed:
                    end = candidate_end
                    break

                end = candidate_end

            segments.append(_make_segment(values, start, end, len(segments), feature_profile))
            start = end

        if start < range_end:
            tail_end = range_end
            if segments and segments[-1].end == start:
                previous = segments.pop()
                segments.append(_make_segment(values, previous.start, tail_end, previous.index, feature_profile))
            else:
                segments.append(_make_segment(values, start, tail_end, len(segments), feature_profile))

    if not segments:
        raise ValueError("no expanding windows can be created for the provided ranges")

    segments = _reindex_segments(segments)
    return scale_segments(segments) if standardize else segments


def _make_segment(
    signal: np.ndarray,
    start: int,
    end: int,
    index: int,
    feature_profile: str,
) -> WindowSegment:
    values = np.asarray(signal[start:end], dtype=float)
    if len(values) == 0:
        raise ValueError("segment must contain at least one value")
    feature = extract_features_with_profile(values, profile=feature_profile)
    return WindowSegment(
        index=index,
        start=start,
        end=end,
        center=start + max(0, end - start) // 2,
        values=values,
        feature=feature,
    )


def _reindex_segments(segments: list[WindowSegment]) -> list[WindowSegment]:
    return [
        WindowSegment(
            index=index,
            start=segment.start,
            end=segment.end,
            center=segment.center,
            values=segment.values,
            feature=segment.feature,
        )
        for index, segment in enumerate(segments)
    ]


def _relative_feature_distance(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) != len(right):
        raise ValueError("feature vectors must have the same length")
    scale = np.maximum(np.abs(left), 1.0)
    normalized = (right - left) / scale
    weights = np.array(
        [
            1.45,  # mean
            2.30,  # std
            0.70,  # median
            2.05,  # IQR / MAD scale
            1.35,  # robust range
            0.55,  # slope
            2.00,  # diff std
            0.40,  # zero crossings
            0.55,  # autocorr
            0.30,  # high-frequency ratio
            0.70,  # roughness ratio
        ],
        dtype=float,
    )
    if len(normalized) != len(weights):
        weights = np.ones_like(normalized)
    return float(np.linalg.norm(normalized * weights))


class _WindowChangeDetector:
    def __init__(
        self,
        reference_values: np.ndarray,
        use_rss: bool,
        rss_threshold: float,
        use_cusum: bool,
        cusum_threshold: float,
        cusum_drift: float,
        change_patience: int,
    ) -> None:
        self.use_rss = use_rss
        self.rss_threshold = rss_threshold
        self.use_cusum = use_cusum
        self.cusum_threshold = cusum_threshold
        self.cusum_drift = cusum_drift
        self.change_patience = max(1, change_patience)
        self.mean = float(np.mean(reference_values))
        reference_std = float(np.std(reference_values))
        diff_std = float(np.std(np.diff(reference_values))) if len(reference_values) > 1 else 0.0
        robust_floor = max(diff_std * 0.75, float(np.ptp(reference_values)) * 0.05, 1e-3)
        self.std = max(reference_std, robust_floor)
        self.positive_sum = 0.0
        self.negative_sum = 0.0
        self.change_streak = 0
        self.recent_values = deque(maxlen=max(3, change_patience))

    def changed(self, value: float) -> bool:
        self.recent_values.append(float(value))
        smoothed_value = float(np.mean(self.recent_values))
        z = (smoothed_value - self.mean) / self.std
        triggered = False
        if self.use_rss and z * z > self.rss_threshold:
            triggered = True
        if self.use_cusum:
            self.positive_sum = max(0.0, self.positive_sum + z - self.cusum_drift)
            self.negative_sum = min(0.0, self.negative_sum + z + self.cusum_drift)
            triggered = triggered or (
                self.positive_sum > self.cusum_threshold
                or abs(self.negative_sum) > self.cusum_threshold
            )
        if not triggered:
            self.change_streak = 0
            return False
        self.change_streak += 1
        return self.change_streak >= self.change_patience


class OnlineExpandingSegmenter:
    """Stateful expanding-window segmenter for real-time processing.

    Samples are consumed one by one. A segment is emitted only when the current
    expanding window has enough evidence of a regime change or when ``finish``
    is called. Unlike the batch helper, this class never needs future samples to
    decide whether the current sample closes a window.
    """

    def __init__(
        self,
        min_window_size: int,
        feature_profile: str = "basic",
        max_window_size: int | None = None,
        distance_threshold: float = 2.5,
        std_ratio_threshold: float = 1.25,
        diff_std_ratio_threshold: float = 1.45,
        use_rss: bool = False,
        rss_threshold: float = 12.0,
        use_cusum: bool = False,
        cusum_threshold: float = 8.0,
        cusum_drift: float = 0.25,
        change_patience: int = 5,
    ) -> None:
        if min_window_size <= 1:
            raise ValueError("min_window_size must be greater than 1")
        self.min_window_size = int(min_window_size)
        self.feature_profile = feature_profile
        self.max_window_size = max_window_size
        self.distance_threshold = float(distance_threshold)
        self.std_ratio_threshold = float(std_ratio_threshold)
        self.diff_std_ratio_threshold = float(diff_std_ratio_threshold)
        self.use_rss = use_rss
        self.rss_threshold = float(rss_threshold)
        self.use_cusum = use_cusum
        self.cusum_threshold = float(cusum_threshold)
        self.cusum_drift = float(cusum_drift)
        self.change_patience = int(change_patience)
        self.start = 0
        self.buffer: list[float] = []
        self.segment_index = 0
        self.reference_values: np.ndarray | None = None
        self.reference_feature: np.ndarray | None = None
        self.reference_tail_feature: np.ndarray | None = None
        self.feature_close_ready = 0
        self.tail_length = self.min_window_size
        self.detector: _WindowChangeDetector | None = None

    def update(self, value: float, sample_index: int) -> list[WindowSegment]:
        if not self.buffer:
            self.start = int(sample_index)
        self.buffer.append(float(value))
        if len(self.buffer) < self.min_window_size:
            return []
        if len(self.buffer) == self.min_window_size and self.reference_values is None:
            self._initialize_reference()
            return []

        candidate_end = int(sample_index) + 1
        candidate_values = np.asarray(self.buffer, dtype=float)
        assert self.reference_values is not None
        assert self.reference_feature is not None
        candidate_feature = extract_features_with_profile(candidate_values, profile=self.feature_profile)
        feature_distance = _relative_feature_distance(self.reference_feature, candidate_feature)
        feature_distance_trigger = (
            candidate_end >= self.feature_close_ready
            and feature_distance > self.distance_threshold
        )

        candidate_std = float(np.std(candidate_values))
        reference_std = max(float(np.std(self.reference_values)), 1e-6)
        candidate_diff_std = float(np.std(np.diff(candidate_values))) if len(candidate_values) > 1 else 0.0
        reference_diff_std = max(float(np.std(np.diff(self.reference_values))), 1e-6)
        mean_delta = abs(float(np.mean(candidate_values)) - float(np.mean(self.reference_values)))

        tail_ready = (
            self.reference_tail_feature is not None
            and candidate_end >= self.feature_close_ready
            and len(candidate_values) >= self.min_window_size + self.tail_length
        )
        if tail_ready:
            tail_values = candidate_values[-self.tail_length :]
            tail_mean_delta = abs(float(np.mean(tail_values)) - float(np.mean(self.reference_values)))
            tail_std = float(np.std(tail_values))
            tail_diff_std = float(np.std(np.diff(tail_values))) if len(tail_values) > 1 else 0.0
            tail_feature = extract_features_with_profile(tail_values, profile=self.feature_profile)
            tail_distance = _relative_feature_distance(self.reference_tail_feature, tail_feature)
        else:
            tail_mean_delta = 0.0
            tail_std = 0.0
            tail_diff_std = 0.0
            tail_distance = 0.0

        level_threshold = max(reference_std * 1.75, 0.65)
        level_shift_evidence = (
            tail_ready
            and tail_mean_delta > level_threshold
        )
        strong_level_evidence = (
            level_shift_evidence
            and tail_mean_delta > max(reference_std * 2.80, level_threshold + 0.75)
        )
        scale_shift_evidence = (
            tail_ready
            and (
                (
                    candidate_diff_std > max(reference_diff_std * max(1.25, self.diff_std_ratio_threshold * 0.88), 0.25)
                    and tail_diff_std > max(reference_diff_std * max(1.38, self.diff_std_ratio_threshold * 0.95), 0.25)
                )
                or (
                    candidate_std > max(reference_std * max(1.45, self.std_ratio_threshold * 1.05), 0.25)
                    and tail_std > max(reference_std * max(1.55, self.std_ratio_threshold * 1.12), 0.25)
                    and tail_diff_std > max(reference_diff_std * 1.25, 0.25)
                )
                or (
                    (len(candidate_values) >= 3 * self.min_window_size or level_shift_evidence)
                    and tail_std < reference_std / max(1.45, self.std_ratio_threshold * 1.05)
                    and tail_diff_std < reference_diff_std / 1.35
                    and tail_distance > self.distance_threshold * 0.70
                )
                or (
                    tail_diff_std > max(reference_diff_std * max(1.90, self.diff_std_ratio_threshold * 1.03), 0.30)
                    or tail_std > max(reference_std * max(1.75, self.std_ratio_threshold * 1.13), 0.25)
                )
                or (
                    (len(candidate_values) >= 3 * self.min_window_size or level_shift_evidence)
                    and tail_std < reference_std / 1.75
                    and tail_diff_std < reference_diff_std / 1.65
                )
            )
        )
        enough_scale_context = len(candidate_values) >= (2 * self.min_window_size)
        feature_distance_trigger = feature_distance_trigger and (
            strong_level_evidence or (scale_shift_evidence and enough_scale_context)
        )
        tail_evidence_trigger = tail_ready and enough_scale_context and (
            strong_level_evidence or scale_shift_evidence
        )
        variance_shift_trigger = (
            tail_ready
            and candidate_end >= self.feature_close_ready
            and mean_delta <= reference_std * 0.95
            and (
                (
                    candidate_diff_std > max(reference_diff_std * max(1.25, self.diff_std_ratio_threshold * 0.88), 0.25)
                    and tail_diff_std > max(reference_diff_std * max(1.40, self.diff_std_ratio_threshold * 0.95), 0.25)
                )
                or (
                    candidate_std > max(reference_std * max(1.55, self.std_ratio_threshold * 1.10), 0.25)
                    and tail_std > max(reference_std * max(1.65, self.std_ratio_threshold * 1.18), 0.25)
                    and tail_diff_std > max(reference_diff_std * 1.25, 0.25)
                )
            )
        )

        tail_distance_trigger = tail_ready and tail_distance > self.distance_threshold * 1.35

        detector_trigger = self.detector.changed(float(value)) if self.detector is not None else False
        detector_confirmed = (
            detector_trigger
            and candidate_end >= self.feature_close_ready
            and (
                variance_shift_trigger
                or (
                    mean_delta <= reference_std * 1.10
                    and feature_distance > self.distance_threshold * 0.25
                )
            )
        )

        max_size_trigger = (
            self.max_window_size is not None
            and len(candidate_values) >= self.max_window_size
        )
        if feature_distance_trigger or variance_shift_trigger or tail_evidence_trigger or detector_confirmed or max_size_trigger:
            return [self._close_segment(candidate_end)]
        return []

    def finish(self, final_index: int) -> list[WindowSegment]:
        if not self.buffer:
            return []
        # The final open window has not been followed by enough future samples to
        # confirm it as a stable regime. In realtime mode we therefore require a
        # stronger minimum support for an end-of-stream segment than for a normal
        # change-triggered closure. This prevents incomplete tails from becoming
        # fake final clusters while keeping long final regimes visible.
        if self.segment_index > 0 and len(self.buffer) < 2 * self.min_window_size:
            self.buffer = []
            self.reference_values = None
            self.reference_feature = None
            self.reference_tail_feature = None
            self.detector = None
            return []
        return [self._close_segment(int(final_index))]

    def _initialize_reference(self) -> None:
        self.reference_values = np.asarray(self.buffer, dtype=float)
        self.reference_feature = extract_features_with_profile(self.reference_values, profile=self.feature_profile)
        # Short-window spectral period estimates are unstable in realtime, especially
        # during warm-up. Use the configured minimum window as a causal reference.
        estimated_period = self.min_window_size
        ready_gap = max(4, self.min_window_size // 2)
        self.feature_close_ready = self.start + max(self.min_window_size + ready_gap, estimated_period)
        self.tail_length = max(self.min_window_size, min(estimated_period, self.min_window_size * 2))
        reference_tail_values = self.reference_values[: min(len(self.reference_values), self.tail_length)]
        self.reference_tail_feature = extract_features_with_profile(reference_tail_values, profile=self.feature_profile)
        self.detector = _WindowChangeDetector(
            self.reference_values,
            use_rss=self.use_rss,
            rss_threshold=self.rss_threshold,
            use_cusum=self.use_cusum,
            cusum_threshold=self.cusum_threshold,
            cusum_drift=self.cusum_drift,
            change_patience=self.change_patience,
        )

    def _close_segment(self, end: int) -> WindowSegment:
        values = np.asarray(self.buffer, dtype=float)
        segment = WindowSegment(
            index=self.segment_index,
            start=self.start,
            end=int(end),
            center=self.start + max(0, int(end) - self.start) // 2,
            values=values,
            feature=extract_features_with_profile(values, profile=self.feature_profile),
        )
        self.segment_index += 1
        self.start = int(end)
        self.buffer = []
        self.reference_values = None
        self.reference_feature = None
        self.reference_tail_feature = None
        self.detector = None
        return segment


def make_windows_from_starts(
    signal: np.ndarray,
    starts: list[int],
    window_size: int,
    feature_profile: str = "hybrid",
    standardize: bool = True,
) -> list[WindowSegment]:
    segments: list[WindowSegment] = []
    for index, start in enumerate(starts):
        end = start + window_size
        segments.append(_make_segment(np.asarray(signal, dtype=float), start, end, index, feature_profile))
    return scale_segments(segments) if standardize else segments
```

## src/stream_ts_clustering/visualization.py

```python

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.axes import Axes

from .postprocessing import sample_label_runs, window_labels_to_sample_labels
from .preprocessing import WindowSegment


@dataclass(frozen=True)
class RealtimeFrameState:
    visible_end: int
    processed_segments: int
    open_start: int | None = None
    open_size: int = 0
    min_window_size: int = 0
    processed_segments_by_method: dict[str, int] | None = None
    open_start_by_method: dict[str, int | None] | None = None
    open_size_by_method: dict[str, int] | None = None


@dataclass(frozen=True)
class RealtimeScenarioState:
    name: str
    signal: np.ndarray
    segments: list[WindowSegment]
    labels_by_method: dict[str, list[int]]
    frame_states: list[RealtimeFrameState]


def _label_color(label: int) -> str:
    if label == -1:
        return "#222222"
    palette = plt.get_cmap("tab20")
    return palette(label % 20)


def plot_clustered_signal(
    signal: np.ndarray,
    segments: list[WindowSegment],
    labels: list[int],
    title: str,
    output_path: str | Path | None = None,
    show: bool = True,
    stability: int = 3,
    smooth_labels: bool = False,
    reference_signal: np.ndarray | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 5), dpi=140)
    _draw_clustered_signal(
        ax,
        signal,
        segments,
        labels,
        title,
        stability=stability,
        smooth_labels=smooth_labels,
        reference_signal=reference_signal,
    )
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    if show and _can_show_figures():
        plt.show()
    plt.close(fig)


def plot_clustered_signal_comparison(
    signal: np.ndarray,
    segments: list[WindowSegment],
    labels_by_method: dict[str, list[int]],
    title: str,
    output_path: str | Path | None = None,
    show: bool = True,
    stability: int = 3,
    smooth_labels: bool = False,
    annotations_by_method: dict[str, list[str]] | None = None,
    reference_signal: np.ndarray | None = None,
) -> None:
    method_names = list(labels_by_method)
    fig, axes = plt.subplots(
        max(1, len(method_names)),
        1,
        figsize=(16, max(5.2, 4.4 * max(1, len(method_names)))),
        dpi=140,
        sharex=True,
    )
    if len(method_names) == 1:
        axes = [axes]
    else:
        axes = list(axes)

    for ax, method_name in zip(axes, method_names):
        _draw_clustered_signal(
            ax,
            signal,
            segments,
            labels_by_method[method_name],
            f"{title} - {method_name}",
            stability=stability,
            smooth_labels=smooth_labels,
            reference_signal=reference_signal,
        )
        if annotations_by_method and method_name in annotations_by_method:
            _annotate_box(ax, annotations_by_method[method_name])

    fig.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path)
    if show and _can_show_figures():
        plt.show()
    plt.close(fig)


def _draw_clustered_signal(
    ax: Axes,
    signal: np.ndarray,
    segments: list[WindowSegment],
    labels: list[int],
    title: str,
    view_start: int = 0,
    view_end: int | None = None,
    stability: int = 3,
    smooth_labels: bool = False,
    reference_signal: np.ndarray | None = None,
    show_points: bool | None = None,
) -> None:
    if view_end is None:
        view_end = len(signal)
    view_start = max(0, min(view_start, len(signal)))
    view_end = max(view_start, min(view_end, len(signal)))

    display_labels = _remap_labels_for_display(labels)
    view_signal = signal[view_start:view_end]
    x_axis = np.arange(view_start, view_end)
    if show_points is None:
        show_points = len(signal) <= 500

    if not segments or not display_labels:
        if reference_signal is not None:
            reference_view = np.asarray(reference_signal, dtype=float)[view_start:view_end]
            ax.plot(
                x_axis,
                reference_view,
                color="#2563eb",
                linewidth=1.35,
                alpha=0.8,
                label="Reference signal",
                zorder=1.5,
            )
        ax.plot(x_axis, view_signal, color="#6b7280", linewidth=1.4, alpha=0.90, label="Unclustered / warm-up", zorder=2)
        if show_points and len(x_axis):
            ax.scatter(
                x_axis,
                view_signal,
                s=12,
                facecolors="white",
                edgecolors="#374151",
                linewidths=0.45,
                alpha=0.90,
                zorder=3,
            )
        _set_view_limits(ax, view_signal, view_start, view_end)
        ax.set_title(title)
        ax.set_xlabel("Sample")
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", ncols=2, fontsize=8)
        return

    sample_labels = window_labels_to_sample_labels(
        len(signal),
        segments,
        display_labels,
        min_run_length=max(8, len(signal) // 180),
        stability=stability,
        smooth=smooth_labels,
    )
    view_labels = sample_labels[view_start:view_end]

    if reference_signal is not None:
        reference_view = np.asarray(reference_signal, dtype=float)[view_start:view_end]
        ax.plot(
            x_axis,
            reference_view,
            color="#2563eb",
            linewidth=1.35,
            alpha=0.8,
            label="Reference signal",
            zorder=1.5,
        )

    seen_labels: set[int] = set()
    for start, end, label in sample_label_runs(view_labels):
        absolute_start = view_start + start
        absolute_end = view_start + end
        color = _label_color(label)
        label_text = "Noise" if label == -1 else f"Cluster {label}"
        legend_label = label_text if label not in seen_labels else None
        seen_labels.add(label)
        ax.plot(
            x_axis[start:end],
            view_signal[start:end],
            color=color,
            linewidth=2.0,
            alpha=0.95,
            label=legend_label,
            zorder=3,
        )
        ax.axvspan(absolute_start, absolute_end, color=color, alpha=0.055, linewidth=0, zorder=1)

    ax.plot(x_axis, view_signal, color="#111827", linewidth=0.65, alpha=0.45, zorder=2)
    if show_points and len(x_axis):
        ax.scatter(
            x_axis,
            view_signal,
            s=11,
            facecolors="white",
            edgecolors="#111827",
            linewidths=0.45,
            alpha=0.88,
            zorder=4,
        )
    _set_view_limits(ax, view_signal, view_start, view_end)

    ax.set_title(title)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", ncols=2, fontsize=8)


def _remap_labels_for_display(labels: list[int]) -> list[int]:
    mapping: dict[int, int] = {}
    next_label = 0
    remapped: list[int] = []
    for label in labels:
        label = int(label)
        if label == -1:
            remapped.append(-1)
            continue
        if label not in mapping:
            mapping[label] = next_label
            next_label += 1
        remapped.append(mapping[label])
    return remapped


def _set_view_limits(ax: Axes, signal: np.ndarray, view_start: int, view_end: int) -> None:
    ax.set_xlim(view_start, max(view_start + 1, view_end - 1))
    if len(signal) == 0:
        return
    y_min = float(np.min(signal))
    y_max = float(np.max(signal))
    if abs(y_max - y_min) < 1e-9:
        margin = 1.0
    else:
        margin = (y_max - y_min) * 0.12
    ax.set_ylim(y_min - margin, y_max + margin)


def _annotate_box(ax: Axes, lines: list[str]) -> None:
    if not lines:
        return
    ax.text(
        0.02,
        0.98,
        "\n".join(lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.82, edgecolor="#cbd5e1"),
    )


def _draw_open_window(ax: Axes, frame_state: RealtimeFrameState) -> None:
    if frame_state.open_start is None or frame_state.open_size <= 0:
        return
    open_end = frame_state.visible_end
    ax.axvspan(
        frame_state.open_start,
        max(frame_state.open_start + 1, open_end),
        color="#f59e0b",
        alpha=0.08,
        linewidth=0,
        zorder=0.8,
    )
    if (
        frame_state.open_start == 0
        and frame_state.min_window_size > 0
        and frame_state.open_size < frame_state.min_window_size
    ):
        ax.text(
            0.02,
            0.06,
            f"collecting initial window: {frame_state.open_size}/{frame_state.min_window_size}",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.78, edgecolor="#f59e0b"),
        )


class RealtimePlotter:
    def __init__(
        self,
        signal: np.ndarray,
        method_names: list[str],
        view_width: int | None = None,
        stability: int = 3,
        title_prefix: str | None = None,
        show_future_signal: bool = True,
    ) -> None:
        self.can_show = _can_show_figures()
        self.signal = signal
        self.fig, axes = plt.subplots(len(method_names), 1, figsize=(14, 7), dpi=120, sharex=True)
        if len(method_names) == 1:
            axes = [axes]
        self.axes: list[Axes] = list(axes)
        self.method_names = method_names
        self.view_width = view_width or min(len(signal), 1200)
        self.stability = stability
        self.title_prefix = title_prefix.strip() if title_prefix else ""
        self.show_future_signal = show_future_signal
        self._animation: FuncAnimation | None = None

    def render_frame(
        self,
        frame_state: RealtimeFrameState,
        segments: list[WindowSegment] | dict[str, list[WindowSegment]],
        labels_by_method: dict[str, list[int]],
    ) -> None:
        processed_until = frame_state.visible_end
        for ax, method_name in zip(self.axes, self.method_names):
            ax.clear()
            visible_signal = self.signal[:processed_until]
            if self.show_future_signal:
                full_x_axis = np.arange(len(self.signal))
                ax.plot(
                    full_x_axis,
                    self.signal,
                    color="#9ca3af",
                    linewidth=0.7,
                    alpha=0.35,
                    zorder=0,
                )
            method_segments = segments[method_name] if isinstance(segments, dict) else segments
            processed_segments = (
                frame_state.processed_segments_by_method.get(method_name, frame_state.processed_segments)
                if frame_state.processed_segments_by_method is not None
                else frame_state.processed_segments
            )
            visible_segments = method_segments[:processed_segments]
            labels = labels_by_method[method_name][:processed_segments]
            view_end = min(processed_until, len(self.signal))
            view_start = 0
            _draw_clustered_signal(
                ax,
                visible_signal,
                visible_segments,
                labels,
                self._format_title(method_name),
                view_start=view_start,
                view_end=view_end,
                stability=self.stability,
                smooth_labels=False,
                show_points=len(self.signal) <= 500,
            )
            method_frame_state = frame_state
            if frame_state.open_start_by_method is not None or frame_state.open_size_by_method is not None:
                method_frame_state = RealtimeFrameState(
                    visible_end=frame_state.visible_end,
                    processed_segments=processed_segments,
                    open_start=(frame_state.open_start_by_method or {}).get(method_name),
                    open_size=(frame_state.open_size_by_method or {}).get(method_name, 0),
                    min_window_size=frame_state.min_window_size,
                )
            _draw_open_window(ax, method_frame_state)
            _set_view_limits(ax, self.signal, 0, len(self.signal))

        self.fig.tight_layout()

    def play(
        self,
        frame_states: list[RealtimeFrameState],
        segments: list[WindowSegment] | dict[str, list[WindowSegment]],
        labels_by_method: dict[str, list[int]],
        delay: float,
    ) -> None:
        if not frame_states:
            return
        if not self.can_show:
            self.render_frame(frame_states[-1], segments, labels_by_method)
            return

        interval_ms = max(1, int(delay * 1000))

        def _update(frame_state: RealtimeFrameState) -> None:
            self.render_frame(frame_state, segments, labels_by_method)

        self._animation = FuncAnimation(
            self.fig,
            _update,
            frames=frame_states,
            interval=interval_ms,
            repeat=False,
            blit=False,
            cache_frame_data=False,
        )
        plt.show(block=True)

    def save_frames(
        self,
        frame_states: list[RealtimeFrameState],
        segments: list[WindowSegment] | dict[str, list[WindowSegment]],
        labels_by_method: dict[str, list[int]],
        output_dir: str | Path,
    ) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, frame_state in enumerate(frame_states):
            self.render_frame(frame_state, segments, labels_by_method)
            self.fig.savefig(output_dir / f"frame_{index:04d}.png")

    def finish(self) -> None:
        plt.close(self.fig)

    def _format_title(self, method_name: str) -> str:
        if self.title_prefix:
            return f"{self.title_prefix} - {method_name}: realtime window clustering"
        return f"{method_name}: realtime window clustering"


class RealtimeDashboardPlotter:
    def __init__(
        self,
        scenarios: list[RealtimeScenarioState],
        method_names: list[str],
        stability: int = 3,
    ) -> None:
        self.can_show = _can_show_figures()
        self.scenarios = scenarios
        self.method_names = method_names
        self.stability = stability
        rows = max(1, len(scenarios))
        cols = max(1, len(method_names))
        self.fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(16, max(6.0, 2.8 * rows)),
            dpi=120,
            sharex=False,
        )
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = np.array([axes])
        elif cols == 1:
            axes = np.array([[ax] for ax in axes])
        self.axes = np.asarray(axes, dtype=object)
        self._animation: FuncAnimation | None = None

    def render_frame(self, frame_index: int) -> None:
        for row_index, scenario in enumerate(self.scenarios):
            if not scenario.frame_states:
                continue
            frame_state = scenario.frame_states[min(frame_index, len(scenario.frame_states) - 1)]
            for col_index, method_name in enumerate(self.method_names):
                ax = self.axes[row_index, col_index]
                ax.clear()
                ax.plot(
                    np.arange(len(scenario.signal)),
                    scenario.signal,
                    color="#9ca3af",
                    linewidth=0.7,
                    alpha=0.35,
                    zorder=0,
                )
                visible_signal = scenario.signal[: frame_state.visible_end]
                visible_segments = scenario.segments[: frame_state.processed_segments]
                labels = scenario.labels_by_method[method_name][: frame_state.processed_segments]
                _draw_clustered_signal(
                    ax,
                    visible_signal,
                    visible_segments,
                    labels,
                    f"{scenario.name} - {method_name}",
                    view_start=0,
                    view_end=min(frame_state.visible_end, len(scenario.signal)),
                    stability=self.stability,
                    smooth_labels=False,
                    show_points=len(scenario.signal) <= 500,
                )
                _draw_open_window(ax, frame_state)
                _set_view_limits(ax, scenario.signal, 0, len(scenario.signal))
                ax.tick_params(labelsize=8)

        self.fig.tight_layout()

    def play(self, frame_count: int, delay: float) -> None:
        if frame_count <= 0:
            return
        if not self.can_show:
            self.render_frame(frame_count - 1)
            return

        interval_ms = max(1, int(delay * 1000))

        def _update(frame_index: int) -> None:
            self.render_frame(frame_index)

        self._animation = FuncAnimation(
            self.fig,
            _update,
            frames=range(frame_count),
            interval=interval_ms,
            repeat=False,
            blit=False,
            cache_frame_data=False,
        )
        plt.show(block=True)

    def finish(self) -> None:
        plt.close(self.fig)


def _can_show_figures() -> bool:
    return plt.get_backend().lower() != "agg"
```


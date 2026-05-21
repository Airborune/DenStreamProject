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
        print(
            f"{index} - {preset.name} ({exists}, classic={preset.classic_window_size}, "
            f"adaptive={adaptive_text}, mode={preset.window_mode}, features={preset.feature_profile})"
        )

    selected = safe_input(f"Dataset [1-{len(PYCHARM_PRESETS)}, Enter=1]: ").strip()
    try:
        preset_index = int(selected) - 1 if selected else 0
    except ValueError:
        preset_index = 0
    if preset_index < 0 or preset_index >= len(PYCHARM_PRESETS):
        preset_index = 0
    return PYCHARM_PRESETS[preset_index]


def select_mode() -> str:
    print("Select run mode:")
    print("1 - Batch recommended: normalized features, expanding windows")
    print("2 - True realtime: algorithm-owned expanding windows")
    print("3 - Synthetic validation: quick strict checks")
    print("4 - Batch synthetic metrics: 30 runs, normalized")
    print("5 - Algorithm-owned realtime synthetic metrics: 30 runs, normalized")
    print("6 - Full synthetic metrics grid: normalized")
    print("7 - Show all synthetic realtime scenarios on one screen")
    selected = safe_input("Mode [1/2/3/4/5/6/7, Enter=1]: ").strip()
    if selected == "2":
        return "realtime"
    if selected == "3":
        return "synthetic-validation"
    if selected == "4":
        return "synthetic-recommended-metrics"
    if selected == "5":
        return "synthetic-realtime-metrics"
    if selected == "6":
        return "synthetic-full-metrics"
    if selected == "7":
        return "synthetic-realtime-all"
    return "batch"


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

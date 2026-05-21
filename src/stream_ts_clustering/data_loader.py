from __future__ import annotations

from dataclasses import dataclass

import numpy as np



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


SYNTHETIC_DATASETS = [
                                                            
    SyntheticDatasetSpec("mean_shift", "Synthetic Mean Shift"),
    SyntheticDatasetSpec("variance_shift", "Synthetic Variance Shift"),
    SyntheticDatasetSpec("amplitude_shift", "Synthetic Amplitude Shift"),
    SyntheticDatasetSpec("graph_1", "Synthetic Graph 1"),
    SyntheticDatasetSpec("graph_2", "Synthetic Graph 2"),
    SyntheticDatasetSpec("graph_3", "Synthetic Graph 3"),
                                                                                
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


from __future__ import annotations

from collections import deque
from dataclasses import dataclass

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

                                                                                         
                                                                                      
                                                                                            
                         
        alpha = min(0.70, max(0.0, (len(matrix) - (self.warmup_count + 2)) / 14.0))
        scaled = (1.0 - alpha) * fixed_scaled + alpha * z_scaled
        return [row.astype(float, copy=True) for row in scaled]

    def transform(self, x: np.ndarray) -> np.ndarray:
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

                                                                                
                                                                                   
                                                     
        for index in range(min(self.n_features, 7)):
            transformed[index] = np.sign(transformed[index]) * np.log1p(abs(transformed[index]))

                                                                                      
                                                                                   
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
                    0.82,        
                    1.85,       
                    0.46,          
                    1.80,       
                    1.35,                
                    0.36,         
                    1.85,            
                    0.34,                  
                    0.42,            
                    0.22,                        
                    1.25,                                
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


def extract_features_with_profile(window: np.ndarray, profile: str = "basic") -> np.ndarray:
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
            1.45,        
            2.30,       
            0.70,          
            2.05,                   
            1.35,                
            0.55,         
            2.00,            
            0.40,                  
            0.55,            
            0.30,                        
            0.70,                   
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



import numpy as np
from typing import Dict, List, Tuple
import json
from dataclasses import dataclass
from statistics import mean as stats_mean
import time
from functools import lru_cache


@dataclass
class AnalysisResult:
    """Результат статистического анализа набора данных."""

    mean: float
    median: float
    std_dev: float
    variance: float
    min_val: float
    max_val: float
    range_val: float
    outlier_percentage: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mean": self.mean,
            "median": self.median,
            "std_dev": self.std_dev,
            "variance": self.variance,
            "min": self.min_val,
            "max": self.max_val,
            "range": self.range_val,
            "outlier_percentage": self.outlier_percentage,
        }


@lru_cache(maxsize=128)
def _pairs_count(windows: int) -> int:
    """Количество пар окон (кэшируется, чтобы не пересчитывать)."""
    return windows * (windows - 1) // 2


class OptimizedDataAnalyzer:
    """Анализ числовых данных: статистика и поиск корреляций."""

    WINDOW_SIZE = 20

    def __init__(self, 
                 data_size: int = 1000,
                   use_numpy: bool = True, 
                   seed: int = 42):
        if data_size <= 0:
            raise ValueError("data_size должен быть положительным")
        self.data_size = data_size
        self.use_numpy = use_numpy
        self._rng = np.random.default_rng(seed)
        self.data = self._generate_data()
        self._last_stats = None
        self._last_correlations: List[Dict] = []

    def _generate_data(self) -> np.ndarray:
        return self._rng.uniform(0, 1000, self.data_size)

    # ---------- статистика ----------
    def calculate_statistics(self) -> AnalysisResult:
        start = time.perf_counter()
        if self.use_numpy:
            result = self._stats_numpy()
        else:
            result = self._stats_python()
        self._last_stats = result
        self._stats_time = time.perf_counter() - start
        return result

    def _stats_numpy(self) -> AnalysisResult:
        data = np.asarray(self.data, dtype=float)
        mean = float(np.mean(data))
        variance = float(np.var(data))
        q1, q3 = np.percentile(data, [25, 75])
        iqr = q3 - q1
        outliers = np.sum((data < q1 - 1.5 * iqr) | (data > q3 + 1.5 * iqr))
        return AnalysisResult(
            mean=mean,
            median=float(np.median(data)),
            std_dev=float(np.sqrt(variance)),
            variance=variance,
            min_val=float(np.min(data)),
            max_val=float(np.max(data)),
            range_val=float(np.ptp(data)),
            outlier_percentage=float(outliers) / len(data) * 100,
        )

    def _stats_python(self) -> AnalysisResult:
        values = sorted(float(x) for x in self.data)
        n = len(values)
        mean = stats_mean(values)
        variance = sum((x - mean) ** 2 for x in values) / n
        mid = n // 2
        median = values[mid] if n % 2 else (values[mid - 1] + values[mid]) / 2
        q1 = values[int(0.25 * (n - 1))]
        q3 = values[int(0.75 * (n - 1))]
        iqr = q3 - q1
        outliers = sum(
            1 for x in values 
                       if x < q1 - 1.5 * iqr or x > q3 + 1.5 * iqr)
        return AnalysisResult(
            mean=mean,
            median=median,
            std_dev=variance**0.5,
            variance=variance,
            min_val=values[0],
            max_val=values[-1],
            range_val=values[-1] - values[0],
            outlier_percentage=outliers / n * 100,
        )

    # ---------- корреляции ----------
    @staticmethod
    def _calculate_correlation(first, second) -> float:
        a = np.asarray(first, dtype=float)
        b = np.asarray(second, dtype=float)
        if a.std() == 0 or b.std() == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    def find_correlations(self, sample_size: int = 100) -> List[Dict]:
        if sample_size < 0:
            raise ValueError("sample_size не может быть отрицательным")

        window = self.WINDOW_SIZE
        windows = len(self.data) // window
        if windows < 2:
            self._last_correlations = []
            return []

        total_pairs = _pairs_count(windows)
        count = min(sample_size, total_pairs)
        pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(windows) for j in range(i + 1, windows)
        ]
        chosen = self._rng.choice(len(pairs), size=count, replace=False)

        found = []
        for index in chosen:
            i, j = pairs[int(index)]
            first = self.data[i * window:(i + 1) * window]
            second = self.data[j * window:(j + 1) * window]
            found.append(
                {
                    "pair": (i, j),
                    "correlation": self._calculate_correlation(first, second),
                }
            )

        found.sort(key=lambda item: abs(item["correlation"]), reverse=True)
        self._last_correlations = found[:10]
        return self._last_correlations

    # ---------- сохранение ----------
    def save_results(self, filename: str = "results.json") -> None:
        statistics = self.calculate_statistics()
        correlations = self.find_correlations(sample_size=100)
        report = {
            "metadata": {
                "data_size": self.data_size,
                "use_numpy": self.use_numpy,
                "calculation_time_sec": round(self._stats_time, 6),
            },
            "statistics": (
                 statistics.to_dict()
            ),
            "top_correlations": [
                {"pair": list(item["pair"]), "correlation": item["correlation"]}
                for item in correlations
            ],
        }
        with open(filename, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)

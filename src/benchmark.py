from __future__ import annotations

import functools
import statistics
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

import torch

if TYPE_CHECKING:
  from typing import ParamSpec

  P = ParamSpec("P")
  T = TypeVar("T")

BENCHMARK_ATTR = "_benchmark_name"


def benchmark(name: str | None = None) -> Callable[[Callable[P, T]], Callable[P, T]]:
  def decorator(func: Callable[P, T]) -> Callable[P, T]:
    benchmark_name = name if name is not None else func.__name__.lstrip("_")
    setattr(func, BENCHMARK_ATTR, benchmark_name)
    return func

  return decorator


@dataclass
class BenchmarkStats:
  times: list[float] = field(default_factory=list)

  @property
  def mean(self) -> float:
    return statistics.mean(self.times) if self.times else 0.0

  @property
  def stdev(self) -> float:
    return statistics.stdev(self.times) if len(self.times) > 1 else 0.0

  @property
  def total(self) -> float:
    return sum(self.times)

  @property
  def max_time(self) -> float:
    return max(self.times) if self.times else 0.0

  @property
  def min_time(self) -> float:
    return min(self.times) if self.times else 0.0


class BenchmarkTimer:
  WARMUP_CALLS = 5

  def __init__(self, enabled: bool = False, device: torch.device | None = None):
    self.enabled = enabled
    self.device = device
    self.stats: dict[str, BenchmarkStats] = defaultdict(BenchmarkStats)
    self._warmup_counts: dict[str, int] = defaultdict(int)
    self._last_end_time: float | None = None
    self._warmup_complete: bool = False
    self._idle_times: dict[str, list[float]] = defaultdict(list)

  def _sync_device(self) -> None:
    if self.device is None:
      return
    if self.device.type == "cuda":
      torch.cuda.synchronize()
    elif self.device.type == "mps":
      torch.mps.synchronize()

  def measure(self, name: str, warmup: bool = False) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def decorator(func: Callable[P, T]) -> Callable[P, T]:
      @functools.wraps(func)
      def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
        if not self.enabled:
          return func(*args, **kwargs)

        self._sync_device()
        start = time.perf_counter()

        if self._warmup_complete and self._last_end_time is not None:
          idle = start - self._last_end_time
          if idle > 0:
            self._idle_times[name].append(idle)

        try:
          result = func(*args, **kwargs)
          return result
        finally:
          self._sync_device()
          end = time.perf_counter()
          elapsed = end - start

          should_record = True
          if warmup:
            self._warmup_counts[name] += 1
            should_record = self._warmup_counts[name] > self.WARMUP_CALLS
            if should_record and not self._warmup_complete:
              self._warmup_complete = True

          if should_record:
            self.stats[name].times.append(elapsed)
            self._last_end_time = end

      return wrapper

    return decorator

  def print_summary(self) -> None:
    if not self.enabled or not self.stats:
      return

    print("\n" + "=" * 90)
    print("BENCHMARK SUMMARY")
    print("=" * 90)

    longest_name = max(len(name) for name in self.stats)
    header_fmt = (
      f"{{:<{longest_name}}} | {{:>10}} | {{:>10}} | {{:>10}} | {{:>10}} | {{:>7}} | {{:>10}}"
    )
    row_fmt = f"{{:<{longest_name}}} | {{:>10.4f}} | {{:>10.4f}} | {{:>10.4f}} | {{:>10.4f}} | {{:>7}} | {{:>10.4f}}"

    print(
      header_fmt.format(
        "Component", "Mean (s)", "Std (s)", "Total (s)", "Max (s)", "Samples", "Idle (s)"
      )
    )
    print("-" * 90)

    sorted_stats = sorted(self.stats.items(), key=lambda x: x[1].total, reverse=True)

    for name, stat in sorted_stats:
      idle_total = sum(self._idle_times.get(name, []))
      print(
        row_fmt.format(
          name, stat.mean, stat.stdev, stat.total, stat.max_time, len(stat.times), idle_total
        )
      )

    print("-" * 90)

    total_time = sum(stat.total for stat in self.stats.values())
    all_idle = [t for times in self._idle_times.values() for t in times]
    total_idle = sum(all_idle)

    print(f"{'Total measured':<{longest_name}} | {total_time:>10.4f} s")
    if all_idle:
      avg_idle = statistics.mean(all_idle)
      print(
        f"{'Total idle':<{longest_name}} | {total_idle:>10.4f} s ({len(all_idle)} gaps, avg {avg_idle:.4f}s)"
      )

    slowest_name, slowest_stat = sorted_stats[0]
    percentage = (slowest_stat.total / total_time * 100) if total_time > 0 else 0
    print(
      f"\nSlowest component: {slowest_name} ({slowest_stat.mean:.4f}s avg, {percentage:.1f}% of total)"
    )
    print("=" * 90 + "\n")

  def get_stats(self) -> dict[str, BenchmarkStats]:
    return dict(self.stats)

  def configure(self, enabled: bool, device: torch.device | None = None) -> None:
    self.enabled = enabled
    self.device = device


TIMER = BenchmarkTimer()

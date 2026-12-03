#!/usr/bin/env python3
"""Estimate Tg from the continuous-cooling density output of in.glass."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FIT_SIZES = (5, 6, 7, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--rough-tg-k", required=True, type=float)
    parser.add_argument("--half-range-k", required=True, type=float)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def load_samples(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"LAMMPS density output not found: {path}")
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.shape[1] < 5:
        raise ValueError(
            f"Expected glass.txt columns step,temp,vol,mass,density,...; got {data.shape[1]}"
        )
    temperatures = data[:, 1]
    densities = data[:, 4]
    valid = np.isfinite(temperatures) & np.isfinite(densities) & (densities > 0)
    temperatures = temperatures[valid]
    densities = densities[valid]
    if len(temperatures) < 2 * max(FIT_SIZES):
        raise ValueError(
            f"Need at least {2 * max(FIT_SIZES)} valid cooling samples; got {len(temperatures)}"
        )
    order = np.argsort(temperatures)
    return temperatures[order], densities[order]


def fit_intersection(
    temperatures: np.ndarray, densities: np.ndarray, fit_size: int
) -> tuple[float, tuple[float, float], tuple[float, float]]:
    low_fit = np.polyfit(temperatures[:fit_size], densities[:fit_size], 1)
    high_fit = np.polyfit(temperatures[-fit_size:], densities[-fit_size:], 1)
    denominator = low_fit[0] - high_fit[0]
    if abs(denominator) < 1e-12:
        raise ValueError(f"Nearly parallel density fits for window size {fit_size}")
    tg_k = float((high_fit[1] - low_fit[1]) / denominator)
    return tg_k, tuple(low_fit), tuple(high_fit)


def save_plot(
    path: Path,
    pid: str,
    temperatures: np.ndarray,
    densities: np.ndarray,
    fit_size: int,
    tg_k: float,
    low_fit: tuple[float, float],
    high_fit: tuple[float, float],
) -> None:
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(temperatures, densities, "o-", markersize=3, label="Cooling density")
    axis.plot(temperatures, np.polyval(low_fit, temperatures), "--", label="Low-T fit")
    axis.plot(temperatures, np.polyval(high_fit, temperatures), "--", label="High-T fit")
    axis.scatter([tg_k], [np.polyval(low_fit, tg_k)], color="red", label=f"Tg={tg_k:.1f} K")
    axis.set(xlabel="Temperature (K)", ylabel="Density (g/cm3)", title=f"{pid}: fit size {fit_size}")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> int:
    args = parse_args()
    if args.half_range_k <= 0:
        raise ValueError("--half-range-k must be positive")
    temperatures, densities = load_samples(args.input)
    lower = args.rough_tg_k - args.half_range_k
    upper = args.rough_tg_k + args.half_range_k
    args.output.parent.mkdir(parents=True, exist_ok=True)

    estimates = []
    for fit_size in FIT_SIZES:
        try:
            tg_k, low_fit, high_fit = fit_intersection(
                temperatures, densities, fit_size
            )
        except ValueError as exc:
            estimates.append((fit_size, float("nan"), False, str(exc)))
            continue
        in_range = bool(np.isfinite(tg_k) and lower <= tg_k <= upper)
        estimates.append((fit_size, tg_k, in_range, ""))
        save_plot(
            args.output.parent / f"{args.pid}_tg_fit_{fit_size}.png",
            args.pid,
            temperatures,
            densities,
            fit_size,
            tg_k,
            low_fit,
            high_fit,
        )

    estimates_path = args.output.parent / f"{args.pid}_tg_estimates.csv"
    with estimates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fit_size", "Tg_K", "in_range", "error"])
        writer.writerows(
            (size, f"{value:.6f}", keep, error)
            for size, value, keep, error in estimates
        )

    accepted = np.array(
        [value for _, value, keep, _ in estimates if keep], dtype=float
    )
    if accepted.size == 0:
        values = ", ".join(f"{value:.2f}" for _, value, _, _ in estimates)
        raise ValueError(
            f"No fitted Tg is within [{lower:.2f}, {upper:.2f}] K; estimates: {values}"
        )

    tg_mean = float(np.mean(accepted))
    tg_std = float(np.std(accepted, ddof=0))
    args.output.write_text(f"{tg_mean:.2f}\n{tg_std:.2f}\n", encoding="utf-8")
    print(
        f"Tg={tg_mean:.2f} K from {accepted.size}/{len(FIT_SIZES)} in-range fits; "
        f"result={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

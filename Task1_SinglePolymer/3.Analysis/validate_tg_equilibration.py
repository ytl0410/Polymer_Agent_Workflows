#!/usr/bin/env python3
"""Reject physically unusable cells before the expensive Tg trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--target-temperature-k", required=True, type=float)
    parser.add_argument("--min-density", required=True, type=float)
    parser.add_argument("--max-density", required=True, type=float)
    parser.add_argument("--max-density-cv", required=True, type=float)
    parser.add_argument("--temperature-tolerance-k", required=True, type=float)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Equilibration samples not found: {args.input}")
    if not 0 < args.min_density < args.max_density:
        raise ValueError("Density limits must satisfy 0 < min < max")
    if args.max_density_cv <= 0 or args.temperature_tolerance_k <= 0:
        raise ValueError("CV and temperature tolerances must be positive")

    # fix ave/time writes: timestep, temperature, pressure, density, volume.
    data = np.loadtxt(args.input, comments="#", ndmin=2)
    if data.shape[1] < 5:
        raise ValueError(
            f"Expected step,temp,press,density,volume columns; got {data.shape[1]}"
        )
    valid = np.all(np.isfinite(data[:, :5]), axis=1) & (data[:, 3] > 0)
    data = data[valid]
    if len(data) < 10:
        raise ValueError(f"Need at least 10 valid equilibration samples; got {len(data)}")

    tail_count = max(10, len(data) // 5)
    tail = data[-tail_count:]
    mean_temperature = float(np.mean(tail[:, 1]))
    mean_pressure = float(np.mean(tail[:, 2]))
    mean_density = float(np.mean(tail[:, 3]))
    density_cv = float(np.std(tail[:, 3], ddof=0) / mean_density)

    failures = []
    if not args.min_density <= mean_density <= args.max_density:
        failures.append(
            f"mean density {mean_density:.6f} is outside "
            f"[{args.min_density:.6f}, {args.max_density:.6f}] g/cm3"
        )
    if density_cv > args.max_density_cv:
        failures.append(
            f"density CV {density_cv:.6f} exceeds {args.max_density_cv:.6f}"
        )
    if abs(mean_temperature - args.target_temperature_k) > args.temperature_tolerance_k:
        failures.append(
            f"mean temperature {mean_temperature:.3f} K differs from target "
            f"{args.target_temperature_k:.3f} K by more than "
            f"{args.temperature_tolerance_k:.3f} K"
        )

    summary = (
        f"Equilibration tail ({tail_count} samples): T={mean_temperature:.3f} K, "
        f"P={mean_pressure:.3f} atm, density={mean_density:.6f} g/cm3, "
        f"density_CV={density_cv:.6f}"
    )
    print(summary)
    if failures:
        raise ValueError("Equilibration validation failed: " + "; ".join(failures))
    print("Equilibration validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

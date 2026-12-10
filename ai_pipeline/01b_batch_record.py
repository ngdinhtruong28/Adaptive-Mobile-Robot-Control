#!/usr/bin/env python3
"""Batch recorder iterating over ai_pipeline/configs/data_collection_matrix.yaml."""

import argparse
from importlib import import_module
from pathlib import Path
import yaml

from common import REPO_ROOT

DEFAULT_MATRIX = REPO_ROOT / "ai_pipeline" / "configs" / "data_collection_matrix.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch record training/val/test bags from matrix YAML.")
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--run-id", default=None, help="Record only a specific run_id.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose bag directory exists.")
    parser.add_argument("--with-excitation", action="store_true", help="Drive cmd_vel automatically.")
    parser.add_argument("--no-prompt", action="store_true", help="Do not pause between mass/surface changes.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "raw_bags")
    args = parser.parse_args()

    rec_mod = import_module("01_record_bag")
    with open(args.matrix, "r", encoding="utf-8") as f:
        runs = yaml.safe_load(f).get("runs", [])

    selected = [
        r for r in runs
        if (args.split is None or r["split"] == args.split)
        and (args.run_id is None or r["run_id"] == args.run_id)
    ]
    if not selected:
        print("No matching runs found in matrix.")
        return

    prev_env = None
    for idx, r in enumerate(selected, start=1):
        run_id = r["run_id"]
        if args.skip_existing and (args.out_dir / run_id / "bag").exists():
            print(f"[{idx}/{len(selected)}] Skipping existing {run_id}")
            continue

        cur_env = (r["extra_mass_kg"], r["surface"])
        print(
            f"\n=== [{idx}/{len(selected)}] {run_id} "
            f"(split={r['split']}, mass=+{r['extra_mass_kg']}kg, surface={r['surface']}, traj={r['trajectory']}) ==="
        )
        if not args.no_prompt and cur_env != prev_env:
            ans = input(
                f"Setup Gazebo -> extra_mass={r['extra_mass_kg']} kg, surface={r['surface']}. "
                "Press ENTER to record (or 's' to skip): "
            ).strip().lower()
            if ans == "s":
                continue

        rec_mod.record_run(
            run_id=run_id,
            split=r["split"],
            scenario=r.get("scenario", "custom"),
            extra_mass_kg=r["extra_mass_kg"],
            surface=r["surface"],
            controller=r.get("controller", "pid"),
            trajectory=r["trajectory"],
            seed=r["seed"],
            duration_s=r.get("duration_s", 45),
            with_excitation=args.with_excitation,
            out_dir=args.out_dir,
        )
        prev_env = cur_env


if __name__ == "__main__":
    main()

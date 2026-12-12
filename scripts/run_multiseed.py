import argparse
import tempfile
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Run the same audit configuration across seeds")
    parser.add_argument("--config", default="configs/audit_100k.yaml")
    parser.add_argument("--seeds", default="42,123,2026")
    args = parser.parse_args()

    base_path = ROOT / args.config
    data = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    base_output = data["output_dir"].rstrip("/")
    base_asset = data["asset_dir"].rstrip("/")

    for seed_text in args.seeds.split(","):
        seed = int(seed_text.strip())
        data["seed"] = seed
        data["output_dir"] = f"{base_output}/seed-{seed}"
        data["asset_dir"] = f"{base_asset}/seed-{seed}"
        data["checkpoint_dir"] = f"{data['output_dir']}/checkpoints"

        with tempfile.TemporaryDirectory(prefix="bench-audit-") as temp_dir:
            config_path = Path(temp_dir) / f"audit_seed_{seed}.yaml"
            config_path.write_text(
                yaml.safe_dump(data, sort_keys=False),
                encoding="utf-8",
            )
            from scripts.run_pipeline import run

            run(str(config_path))


if __name__ == "__main__":
    main()

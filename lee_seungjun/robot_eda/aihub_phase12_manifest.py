"""Build a scoped Phase 12 manifest after verifying a new checkpoint's SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("real", "gazebo"))
    parser.add_argument("frozen_manifest", type=Path)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("hashes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    name = "region" if args.mode == "real" else "gazebo_mask"
    record = json.loads(args.hashes.read_text())[name]
    checkpoint = (args.results_root / record["path"]).resolve()
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            raise ValueError(f"Phase 12 {name} checkpoint SHA-256 mismatch")

    config = json.loads(args.frozen_manifest.read_text())
    if args.mode == "real":
        config["schema"] = "phase12-offline-observations-v1"
        config["region_checkpoint"] = str(checkpoint)
    else:
        config["phase12_gazebo_mask"] = str(checkpoint)
    with args.output.open("x") as stream:
        json.dump(config, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

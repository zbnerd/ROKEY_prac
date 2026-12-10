"""Run the frozen phase-nine inference API in the existing NGC Python process."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from .inference.product import Observations


def main(manifest):
    torch.set_num_threads(3)
    with redirect_stdout(sys.stderr):
        model=Observations(manifest)
    print(json.dumps({"ready":True}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        try:
            with redirect_stdout(sys.stderr):
                rgb=np.load(request["rgb"],allow_pickle=False)
                depth=np.load(request["depth"],allow_pickle=False)
                robot=np.load(request["robot"],allow_pickle=False) if request.get("robot") else None
                if robot is not None:
                    path=Path(request["robot"]).with_suffix(".png")
                    Image.fromarray(robot).save(path)
                else:
                    path=None
                result=model.predict(rgb,depth,request["intrinsics"],robot_image=path,
                                     diagnostics=request.get("diagnostics", False))
            print(json.dumps(result,allow_nan=False),flush=True)
        except (RuntimeError,ValueError,OSError) as exc:
            print(json.dumps({"error":str(exc)}),flush=True)


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    main(**vars(p.parse_args()))


if __name__ == "__main__":
    cli()

"""Run the frozen CUDA worker over its existing JSON Lines and NPY protocol."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .geometry import valid_depth


class InferenceWorker:
    def __init__(self, script, manifest, python, pythonpath):
        if not Path(script).is_file() or not Path(manifest).is_file():
            raise ValueError("The worker script and frozen manifest are required with enable_ml")
        env={**os.environ,"PYTHONPATH":pythonpath}
        # The CUDA worker uses its preexisting import path. ROS never imports PyTorch.
        self.proc=subprocess.Popen([python,"-u",script,manifest],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        self.ready = False
        self.scratch = tempfile.TemporaryDirectory(prefix="suction_sim_")

    def predict(self, rgb, depth, robot, camera, diagnostics=False):
        if self.proc.poll() is not None:
            raise RuntimeError("The frozen perception worker exited")
        if not self.ready:
            ready=self.proc.stdout.readline()
            if not ready or not json.loads(ready).get("ready"):
                raise RuntimeError("The frozen perception worker did not load")
            self.ready=True
        paths={}
        for key,value in (("rgb",rgb),("depth",np.where(valid_depth(depth),np.rint(depth*1000),0).astype(np.uint16)),("robot",robot)):
            if value is not None:
                path=Path(self.scratch.name)/f"{key}.npy"
                np.save(path,value,allow_pickle=False)
                paths[key]=str(path)
        request = dict(paths, intrinsics=camera.intrinsic())
        if diagnostics:
            request["diagnostics"] = True
        self.proc.stdin.write(json.dumps(request)+"\n")
        self.proc.stdin.flush()
        result=self.proc.stdout.readline()
        if not result:
            raise RuntimeError("The frozen worker closed the response stream")
        return json.loads(result)

    def stop(self):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def cleanup(self):
        self.scratch.cleanup()

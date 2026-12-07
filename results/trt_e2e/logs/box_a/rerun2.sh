#!/usr/bin/env bash
# After rerun.sh: DEIMv2 again, with onnxsim pinned (the newest release imports ml_dtypes).
while ! grep -q RERUNDONE /workspace/rerun_main.log; do sleep 60; done
sed -i 's/onnxsim tensorrt-cu12==10.3.0/onnxsim==0.4.36 tensorrt-cu12==10.3.0/' /workspace/fdet.sh
bash /workspace/fdet.sh deimv2
echo RERUN2DONE

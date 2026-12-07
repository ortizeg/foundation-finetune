cd /workspace/ffm
printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pin.txt
pip install -q -c /tmp/pin.txt "numpy<2" "onnxruntime==1.23.2" opencv-python-headless "pydantic>=2" loguru "supervision==0.29.1" pycocotools orjson pyyaml httpx hydra-core tqdm matplotlib 2>&1 | grep -v -i warn | tail -3
pip uninstall -y -q opencv-python 2>/dev/null; pip install -q --force-reinstall --no-deps opencv-python-headless==4.10.0.84 2>&1 | grep -v -i warn | tail -1
HF_TOKEN=$(cat /root/.hf_token) python -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-deimm-e1_lr2','deimm_e1_lr2_640.onnx'),'/workspace/det/onnx/deimm_640_e1_lr2.onnx')"
PYTHONPATH=/workspace/ode_src python common/det_e2e.py /workspace/det/manifest.json --out /workspace/trt/det > /workspace/trt/det.log 2>&1
grep -v "libprotobuf\|^\[\|DEBUG\|INFO" /workspace/trt/det.log | tail -30
echo ALLDONE

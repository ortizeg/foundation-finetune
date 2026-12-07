import json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, torchvision.transforms as T
from PIL import Image
tf = T.Compose([T.Resize((640, 640)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
so = ort.SessionOptions(); so.intra_op_num_threads = 8
s = ort.InferenceSession(sys.argv[1], so, providers=["CPUExecutionProvider"])
dump = {}
for f in sorted(Path("/workspace/data/merged5/valid").glob("*.jpg")):
    im = Image.open(f).convert("RGB"); w, h = im.size
    out = dict(zip([o.name for o in s.get_outputs()], s.run(None, {"images": tf(im)[None].numpy(), "orig_target_sizes": np.array([[w, h]], np.int64)})))
    dump[f.name] = [{"bbox_xyxy": [max(0.0, float(b[0])), max(0.0, float(b[1])), min(float(w), float(b[2])), min(float(h), float(b[3]))], "class_id": int(c), "confidence": float(p)}
                    for c, b, p in zip(out["labels"][0], out["boxes"][0], out["scores"][0]) if p >= 0.01]
Path(sys.argv[2]).write_text(json.dumps(dump)); print("boxes", sum(map(len, dump.values())))

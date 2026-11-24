import json, sys, numpy as np
from collections import Counter, defaultdict
dump = json.load(open(sys.argv[1])); recs=[json.loads(l) for l in open(sys.argv[2])]
C=["player","ball","referee","rim","number"]
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0])); iy=max(0,min(a[3],b[3])-max(a[1],b[1]))
    i=ix*iy; return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-9)
npred=[];ngt=[];per=defaultdict(list);pc=Counter();gc=Counter();ious=defaultdict(list)
for r in recs:
    P=dump[r["file_name"]]; G=r["boxes"]; npred.append(len(P)); ngt.append(len(G))
    for p in P: pc[C[p["class_id"]]]+=1
    for g in G: gc[C[g["class_id"]]]+=1
    used=set()
    for g in G:
        best=(0,None)
        for k,p in enumerate(P):
            if p["class_id"]!=g["class_id"] or k in used: continue
            v=iou(p["bbox_xyxy"],g["bbox_xyxy"])
            if v>best[0]: best=(v,k)
        if best[1] is not None and best[0]>0.3:
            used.add(best[1]); p=P[best[1]]["bbox_xyxy"]; gg=g["bbox_xyxy"]
            gw,gh=gg[2]-gg[0],gg[3]-gg[1]
            per[C[g["class_id"]]].append([(p[0]+p[2]-gg[0]-gg[2])/2,(p[1]+p[3]-gg[1]-gg[3])/2,(p[2]-p[0])/gw,(p[3]-p[1])/gh, gw, gh])
            ious[C[g["class_id"]]].append(best[0])
npred=np.array(npred);ngt=np.array(ngt)
print("pred/img mean %.1f max %d ; gt/img mean %.1f max %d"%(npred.mean(),npred.max(),ngt.mean(),ngt.max()))
print("images pred<gt-3:",(npred<ngt-3).sum(),"pred>gt+3:",(npred>ngt+3).sum())
print("pred counts",dict(pc));print("gt counts",dict(gc))
for c in C:
    a=np.array(per[c]);
    if not len(a): continue
    print(f"{c:8s} matched {len(a):4d}/{gc[c]} recall@.3 {len(a)/gc[c]:.2f} meanIoU {np.mean(ious[c]):.3f} dx {a[:,0].mean():+.1f}px dy {a[:,1].mean():+.1f}px w_ratio {np.median(a[:,2]):.3f} h_ratio {np.median(a[:,3]):.3f} gt_w {np.median(a[:,4]):.0f} gt_h {np.median(a[:,5]):.0f}")

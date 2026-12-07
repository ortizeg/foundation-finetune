# stop the prematurely started foundation pass, then run detectors first and foundation after
for pid in $(ps -eo pid,args | grep -E "fdet\.sh|t4_run\.sh|trt_eval\.py|det_e2e\.py|det\.sh|pip install" | grep -v grep | grep -v restart | awk '{print $1}'); do kill $pid 2>/dev/null; done
rm -f /workspace/trt/det/*.plan
cat > /workspace/chain.sh <<'EOT'
bash /workspace/det.sh > /workspace/det.log 2>&1
bash /workspace/fdet.sh > /workspace/fdet.log 2>&1
echo CHAINDONE >> /workspace/fdet.log
EOT
nohup bash /workspace/chain.sh > /dev/null 2>&1 &

# kill every job started from /workspace scripts (not this shell)
for g in $(ps -eo pgid,args | grep -E "chain\.sh|det\.sh|fdet\.sh|export\.py|trt_eval\.py" | grep -v grep | awk '{print $1}' | sort -u); do [ "$g" != "$(ps -o pgid= $$ | tr -d ' ')" ] && kill -- -$g 2>/dev/null; done
sleep 2; ps -eo pid,args | grep -E "python|chain|det\.sh" | grep -v grep | cut -c1-120

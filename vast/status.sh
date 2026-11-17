#!/usr/bin/env bash
# Fleet status: every instance, its $/hr and age, and spend vs the night's cap.
#   vast/status.sh [start_credit] [cap]
START=${1:-206.11}; CAP=${2:-150}
vastai show instances --raw | python3 -c "
import json,sys
rows=json.load(sys.stdin); tot=0
for i in rows:
    h=(i.get('duration') or 0)/3600; d=i.get('dph_total') or 0; tot+=d
    print(f\"{i['id']:>10} {str(i.get('label')):<22} {str(i.get('gpu_name')):<14} {str(i.get('actual_status')):<9} \${d:.3f}/h {h:5.1f}h\")
print(f'{len(rows)} instances, burn \${tot:.2f}/h')"
vastai show user --raw | python3 -c "
import json,sys;c=json.load(sys.stdin)['credit'];s=$START-c
print(f'credit \${c:.2f}  spent \${s:.2f} of \${$CAP} cap' + ('  OVER CAP' if s>$CAP else ''))"

ps -eo pid,ppid,pgid,etime,args --forest | grep -v "ps -eo" | grep -E "workspace|python|bash|pip|export" | cut -c1-150

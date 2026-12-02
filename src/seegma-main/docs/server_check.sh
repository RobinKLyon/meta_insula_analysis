#!/usr/bin/env bash
# What to look at before a job on a shared server, and after it. Reads only; changes nothing.
#     bash ~/seegma/docs/server_check.sh          # at once
#     bash ~/seegma/docs/server_check.sh du       # and the size of your folders (slow)
# See docs/server.md.

echo "== $(hostname), $(date '+%F %H:%M')"

echo; echo "== Cores and load (a load near the number of cores means a busy machine)"
echo "cores: $(nproc)"
uptime

echo; echo "== Memory, GB"
free -g | head -2

echo; echo "== Disks (above 90 % there is no room for a job)"
df -h -x tmpfs -x devtmpfs -x squashfs -x overlay 2>/dev/null | awk 'NR == 1 || $NF ~ /^\/($|scratch|data)/'

echo; echo "== Who uses the CPU now"
ps -eo user:14,pcpu,pmem,etime,comm --sort=-pcpu | head -6

echo; echo "== Yours"
echo "tmux sessions:"; tmux ls 2>/dev/null || echo "  none"
echo "processes, by CPU:"
ps -u "$USER" -o pid,etime,pcpu,pmem,args --sort=-pcpu | head -8 | cut -c1-120
echo "temporary files: TMPDIR=${TMPDIR:-/tmp (the system disk)}"
if [ "$1" = du ]; then        # slow on tens of GB: only when asked
    for d in /scratch/$USER /data1/$USER /data2/$USER "$HOME"; do
        [ -d "$d" ] && printf 'used: %s\t%s\n' "$(du -sh "$d" 2>/dev/null | cut -f1)" "$d"
    done
else
    echo "(add the word 'du' to see how much each of your folders holds; it takes a while)"
fi

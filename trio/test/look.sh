#!/usr/bin/env bash
# What are a test or the model doing right now? Writes it to results/look.txt. It only looks, nothing is stopped.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
ours='test/[a-z_]+\.py|llm\.py (serve|chat|bench|ask)|/opencode\.py|run_[a-z]+\.sh'
{
    date; uptime; sysctl vm.swapusage kern.memorystatus_level hw.memsize iogpu.wired_limit_mb kern.boottime; vm_stat; pmset -g therm
    echo; echo "== ours"; ps -Ao pid,ppid,etime,time,%cpu,rss,state,command | grep -E "$ours" | grep -v 'grep\|look\.sh' | cut -c1-220
    echo; echo "== the largest programs"; ps -Amo pid,rss,%cpu,etime,comm | head -30 | cut -c1-160
    for p in $(pgrep -f 'python.*test/[a-z_]+\.py|python.*llm\.py (serve|chat|bench|ask)'); do echo; echo "== $p"; sample "$p" 2 -file /dev/stdout | head -170 | cut -c1-220; done
} > results/look.txt 2>&1
echo "written to trio/results/look.txt"

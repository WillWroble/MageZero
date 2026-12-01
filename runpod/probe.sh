# Host probe: CPU model, cores and quota, and a quick CPU benchmark (one core, and 16 processes like the game threads),
# to compare hosts by the hardware the game generator depends on. Output: $OUT/script.log.
set -x
(cd $OUT && python3 -m http.server 8000 >/dev/null 2>&1 &)  # pods without the volume: read $OUT through the pod's port 8000
lscpu | grep -E '^(Model name|CPU\(s\)|Thread|Core|Socket|CPU max MHz)'
nproc; cat /sys/fs/cgroup/cpu.max; free -g | grep Mem
python3 - <<'PY'
import time, multiprocessing as mp
def work(_):
    t = time.perf_counter(); s = 0
    for i in range(20_000_000): s += i * i % 7
    return time.perf_counter() - t
print("1 core: %.2f s" % work(0))
for n in (16, 32):
    with mp.Pool(n) as p:
        t = time.perf_counter(); r = p.map(work, range(n)); w = time.perf_counter() - t
    print("%d processes: wall %.2f s, mean per process %.2f s" % (n, w, sum(r) / n))
PY
sleep 600  # time to read the results before the pod terminates itself

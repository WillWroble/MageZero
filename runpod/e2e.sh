# The end-to-end RL loop (src/magezero/runner.py) on one GPU pod, with $RUN (a run.yml in the repo) and XMage at
# $MAGE_COMMIT (built first if missing). The run's directory is $OUT on the volume (run.json, metrics.log, data/,
# models/, logs/); a relaunch with the same name resumes it. Run by launch.py --script.
set -ex
apt-get install -y -qq curl unzip >/dev/null
bash runpod/build-xmage.sh  # once per mage commit
source runpod/java.sh
pip install -q h5py flask waitress msgpack pyyaml
(lscpu; free -g; echo "nproc $(nproc)  cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)") > $OUT/cpu.txt
nvidia-smi > $OUT/gpu.txt
# $FROM (optional): start from that run's gen 0 (its games, model 0 and their state), e.g. to try settings from gen 1
if [ -n "$FROM" ] && [ ! -f $OUT/run.json ]; then
  F=/workspace/runs/$FROM
  mkdir -p $OUT/data $OUT/models && cp -r $F/data/gen0 $OUT/data/ && cp -r $F/models/gen0 $OUT/models/
  python3 -c "import json; s = json.load(open('$F/run.json')); s['gens'] = {'0': s['gens']['0']}; json.dump(s, open('$OUT/run.json', 'w'), indent=2)"
fi
# $CURRICULUM (optional): replaces the run's curriculum
PYTHONPATH=src python -u -m magezero.runner --run $RUN --root $OUT --xmage /workspace/xmage/$MAGE_COMMIT --work /tmp/mz \
  ${CURRICULUM:+--curriculum $CURRICULUM}

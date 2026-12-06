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
PYTHONPATH=src python -u -m magezero.runner --run $RUN --root $OUT --xmage /workspace/xmage/$MAGE_COMMIT --work /tmp/mz

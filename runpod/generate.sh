# Data generation on a GPU pod: serves $MODEL (a model directory under the repo) on port 50052, for each seat that
# isn't offline, and runs (a local copy of) the XMage distribution at /workspace/xmage/$MAGE_COMMIT (built first if missing) with each config
# in $CONFIG (space-separated files in the repo), one after another. Each config's output_file paths say where its
# shards go; its game log tail and sims/s lines land in $OUT. Run by launch.py --script.
set -ex
apt-get install -y -qq curl unzip git-lfs >/dev/null
if [ -n "$FILES_URL" ]; then  # no network volume (community cloud): inputs come from the files pod, outputs go back to it
  fetch() { mkdir -p $(dirname $1) && curl -sfS --retry 5 -o $1 "$FILES_URL/${1#/workspace/runs/}"; }
  fetch /workspace/runs/_xmage/$MAGE_COMMIT.tar.gz
  mkdir -p /workspace/xmage/$MAGE_COMMIT && tar xzf /workspace/runs/_xmage/$MAGE_COMMIT.tar.gz --no-same-owner -C /workspace/xmage/$MAGE_COMMIT
  if [ -n "$CKPT" ]; then fetch $MODEL/$CKPT; fi
  if [ -n "$OPP_CKPT" ]; then fetch $OPP_MODEL/$OPP_CKPT; fi
  (while sleep 300; do python3 runpod/upload.py $OUT; done) &  # the logs, to watch the run
fi
bash runpod/build-xmage.sh  # once per mage commit
source runpod/java.sh
pip install -q h5py flask waitress msgpack pyyaml
(lscpu; echo "nproc $(nproc)  cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)  cfs_quota_us $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)") > $OUT/cpu.txt  # community pods get a share of the host
nvidia-smi > $OUT/gpu.txt
# THREADS=auto: one game thread per core of the pod's CPU quota (cgroup v2, else v1), else 16 as on the secure pods
if [ "$THREADS" = auto ]; then
  { read q p < /sys/fs/cgroup/cpu.max; } 2>/dev/null \
    || { q=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) && p=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); } 2>/dev/null || q=max
  THREADS=$([ "$q" = max ] || [ "$q" = -1 ] && echo 16 || echo $(( q / p )))
fi
echo "game threads ${THREADS:-config}" >> $OUT/cpu.txt
# the model, from this pod's own clone (at the launched commit)
git lfs install --local >/dev/null && git lfs pull --include="$MODEL/model.pt.gz"
# $CKPT (optional): serve that checkpoint file of $MODEL (e.g. model-e4-s10000.pt.gz) instead of its model.pt.gz
if [ -n "$CKPT" ]; then mkdir -p /tmp/ckpt && cp $MODEL/$CKPT /tmp/ckpt/model.pt.gz && MODEL=/tmp/ckpt; fi
# server logs go to the container disk (their tails are copied to the volume below): a server that logs straight to
# the volume blocks when the volume stalls, and then fails or hangs every game
python -u src/magezero/server.py --model $MODEL --port 50052 2>&1 | grep -v "^\[REQ" > /tmp/server.log &
(while sleep 60; do tail -n 300 /tmp/server.log > $OUT/server.log; if [ -f /tmp/server-opp.log ]; then tail -n 300 /tmp/server-opp.log > $OUT/server-opp.log; fi; done) &
until curl -sf localhost:50052/healthz; do sleep 2; done
# $OPP_MODEL (optional): a second model on port 50053, for configs whose server.opponent_port points player_b there
if [ -n "$OPP_MODEL" ]; then
  git lfs pull --include="$OPP_MODEL/model.pt.gz"
  # $OPP_CKPT (optional): as $CKPT, for $OPP_MODEL
  if [ -n "$OPP_CKPT" ]; then mkdir -p /tmp/opp-ckpt && cp $OPP_MODEL/$OPP_CKPT /tmp/opp-ckpt/model.pt.gz && OPP_MODEL=/tmp/opp-ckpt; fi
  python -u src/magezero/server.py --model $OPP_MODEL --port 50053 2>&1 | grep -v "^\[REQ" > /tmp/server-opp.log &
  until curl -sf localhost:50053/healthz; do sleep 2; done
fi
# a local copy per pod, without the card database: XMage builds its own (db/) on startup. A shared or copied
# database breaks when another pod is using it (failed connections, decks loading with cards missing)
mkdir -p /tmp/xmage && cp -r /workspace/xmage/$MAGE_COMMIT/{lib,decks,config} /tmp/xmage/ && X=/tmp/xmage
for C in $CONFIG; do
  N=$(basename $C .yml)
  # $TAG, $PRIORS, $TARGET_PRIORS and $OPP_PRIORS (default: none, false, $PRIORS, $PRIORS) fill a config's @TAG@ /
  # @PRIORS@ / @TARGET_PRIORS@ / @OPP_PRIORS@
  # $THREADS and $TIMEOUT_MS (optional) override the config's game threads and search timeout, for slower pods;
  # $GAMES and $MAX_PENDING (optional) its number of games and both seats' max_pending
  # $NOISE and $NOISE_B (optional) player A's and player B's Dirichlet noise eps, e.g. 0.15 (A's is the first dirichlet_eps)
  # $PIMC, $SEE_HAND, $SAMPLE and $TEMP (optional) set both seats' mcts.pimc, hiddenInfo.see_opponent_hand,
  # selection.sample and selection.temperature (sampling is on for both seats or neither); PIMC and SEE_HAND skip an
  # offline seat (player B in every config), which keeps perfect information, unless $OFFLINE_PIMC is true
  NET=$([ "$OFFLINE_PIMC" != true ] && sed -n '/^player_b:/,$p' $C | grep -q "offline_mode: true" && echo "0,/^player_b:/" || true)
  sed -e "s|@TAG@|$TAG|g" -e "s|@TARGET_PRIORS@|${TARGET_PRIORS:-${PRIORS:-false}}|g" -e "s|@PRIORS@|${PRIORS:-false}|g" -e "s|@OPP_PRIORS@|${OPP_PRIORS:-${PRIORS:-false}}|g" ${THREADS:+-e "s|^  threads: .*|  threads: $THREADS|"} ${GAMES:+-e "s|^  games: .*|  games: $GAMES|"} ${MAX_PENDING:+-e "s|^    max_pending: .*|    max_pending: $MAX_PENDING|"} \
    ${NOISE:+-e "0,/^    dirichlet_eps: .*/s//    dirichlet_eps: $NOISE/"} ${NOISE_B:+-e "/^player_b:/,/^    dirichlet_eps: /s/^    dirichlet_eps: .*/    dirichlet_eps: $NOISE_B/"} \
    ${PIMC:+-e "${NET}s|^    pimc: .*|    pimc: $PIMC|"} ${SEE_HAND:+-e "${NET}s|^    see_opponent_hand: .*|    see_opponent_hand: $SEE_HAND|"} \
    ${SAMPLE:+-e "s|^    sample: .*|    sample: $SAMPLE|"} ${TEMP:+-e "s|^    temperature: .*|    temperature: $TEMP|"} \
    ${TIMEOUT_MS:+-e "s|timeout_ms: .*|timeout_ms: $TIMEOUT_MS|"} $C > $OUT/$N.yml
  # shards are written on the container disk and copied to the volume when the run is done, so a stalled or
  # restarted volume can't leave a partial shard where a finished one should be
  sed "s|output_file: /|output_file: /tmp/shards/|" $OUT/$N.yml > /tmp/$N.yml
  grep output_file /tmp/$N.yml | awk '{print $2}' | xargs -n1 dirname | xargs mkdir -p
  # the game log is large: it stays on the container disk, with its tail and the sims/s lines copied to the volume
  (while sleep 60; do tail -n 500 /tmp/$N.log > $OUT/$N-java-tail.log; grep "Total: simulated" /tmp/$N.log > $OUT/$N-sims.log || true; done) &
  LOOP=$!
  (cd $X && java -Xms2g -Xmx${HEAP:-48g} -XX:+UseParallelGC --add-opens=java.base/java.lang=ALL-UNNAMED \
    -Dlog4j.configuration=file:config/log4j.properties -jar lib/mage-magezero-1.4.58.jar /tmp/$N.yml > /tmp/$N.log 2>&1)
  kill $LOOP || true  # (set -e)
  tail -n 2000 /tmp/$N.log > $OUT/$N-java-tail.log
  grep "Total: simulated" /tmp/$N.log > $OUT/$N-sims.log || true
  grep -E "Successful:|Failed:|win rate" /tmp/$N.log > $OUT/$N-result.txt || true
  for f in $(grep output_file $OUT/$N.yml | awk '{print $2}'); do mkdir -p $(dirname $f) && cp /tmp/shards$f $f; done
  if [ -n "$FILES_URL" ]; then python3 runpod/upload.py $(grep output_file $OUT/$N.yml | awk '{print $2}'); fi
done

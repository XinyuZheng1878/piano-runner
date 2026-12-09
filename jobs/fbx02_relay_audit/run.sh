# Rerun of fbx01 with the right state dir (.runner_state_local_<m>).
# Before G/H restart: jobs whose run.sh sits in $W/relay_{g,h}/jobs but never started (no runner pid) would start on G/H. fbg82_rsac_s0 / fbh83_rsac_s1 were
# moved to C8 on 12-08 (their run.sh in the repo was renamed, but the relay copy was never removed): rename those relay copies so they cannot start. Lists every other
# never-started relay job for review. Renames only; no process is touched. 1 core, seconds.
for m in g h; do
  R=$W/relay_$m/jobs; ST=$W/.runner_state_local_$m; echo "== $m relay $R state $ST"
  for id in fbg82_rsac_s0 fbh83_rsac_s1; do [ -f $R/$id/run.sh ] && mv $R/$id/run.sh $R/$id/run.sh.moved_to_c8 && echo "disabled $m/$id"; done
  for jd in $R/*/; do id=$(basename $jd); [ -f $jd/run.sh ] || continue; [ -n "$ST" ] && [ -f $ST/$id/pid ] && continue; echo "NEVER STARTED (would start): $m/$id"; done
done
ls -d $W/.runner_state* 

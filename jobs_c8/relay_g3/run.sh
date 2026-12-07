# Relay for machine G (no GitHub access): jobs_g/ -> $W/relay_g/jobs, $W/relay_g/results -> results/ (pushed by this runner).
R=$W/relay_g; mkdir -p $R/jobs $R/results
REPO=$(cd $CODE/.. && pwd)
while true; do
  for jd in $REPO/jobs_g/*/; do id=$(basename $jd); mkdir -p $R/jobs/$id; cp -f $jd/* $R/jobs/$id/ 2>/dev/null; done
  for rd in $R/results/*/; do id=$(basename $rd); mkdir -p $REPO/results/$id; cp -f $rd/* $REPO/results/$id/ 2>/dev/null; done
  cp -f $R/results/_host_g.txt $REPO/results/_host_g.txt 2>/dev/null
  sleep 60
done

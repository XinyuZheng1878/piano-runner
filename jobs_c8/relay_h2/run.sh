# Relay for machine H (no GitHub access): jobs_h/ -> $W/relay_h/jobs, $W/relay_h/results -> results/ (pushed by this runner).
R=$W/relay_h; mkdir -p $R/jobs $R/results
REPO=$(cd $CODE/.. && pwd)
while true; do
  for jd in $REPO/jobs_h/*/; do id=$(basename $jd); mkdir -p $R/jobs/$id; cp -f $jd/* $R/jobs/$id/ 2>/dev/null; done
  for rd in $R/results/*/; do id=$(basename $rd); mkdir -p $REPO/results/$id; cp -f $rd/* $REPO/results/$id/ 2>/dev/null; done
  cp -f $R/results/_host_h.txt $REPO/results/_host_h.txt 2>/dev/null
  sleep 60
done

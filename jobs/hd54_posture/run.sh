# Mark each take's hand posture (正确 / 错误 type / 未标注, from the take name) in the summary csv, README and shadow posture.tsv. Single thread, seconds.
PY=$W/env2/bin/python; S=$W/human/sim
cd $CODE/human-hand/recon
for SES in 20261024 20261202 20261105 20261109 20261111; do
  $PY session_readme.py $S $SES --shadow_root $W/human/shadow || exit 2
  cp $S/$SES/README.md $OUT/README_$SES.md; cp $S/${SES}_summary.csv $OUT/
  cp $W/human/shadow/$SES/posture.tsv $OUT/posture_$SES.tsv 2>/dev/null; cp $W/human/shadow/${SES}_有误/posture.tsv $OUT/posture_${SES}_有误.tsv 2>/dev/null
done
ls $OUT

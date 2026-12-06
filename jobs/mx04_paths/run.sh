# Read-only: list human data locations for the weekly report.
G=/inspire/hdd/global_user/xuguangjun-253208580299
echo "== raw"; ls $G/data/ShangYin/ ; ls $G/data/ShangYin/20261202 | head -3; ls $G/data/ShangYin/20261202 | wc -l; ls $G/data/ShangYin/20261202/$(ls $G/data/ShangYin/20261202 | head -1)
echo "== human"; ls $W/human; for d in $W/human/*; do echo "-- $d"; ls $d | head -5; done
echo "== sim"; ls $W/human/sim/20261202 | head -3; ls $W/human/sim/20261202 | wc -l; ls $W/human/sim/20261202/$(ls $W/human/sim/20261202 | head -1)
echo "== shadow"; ls $W/human/shadow/20261202 | head -3; ls $W/human/shadow/20261202 | wc -l
du -sh $W/human/* 2>/dev/null
find $W/human -maxdepth 3 -type d -name "*误*" -o -maxdepth 3 -type d -name "*bad*" 2>/dev/null | head

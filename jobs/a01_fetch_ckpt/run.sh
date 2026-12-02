# Copy two specialist checkpoints into results so the Mac can test the planner on top of them.
for r in sp2_137 sp_470 sp2_261; do cp $W/runs/$r/ckpt.zip $OUT/$r.zip; done; ls -la $OUT

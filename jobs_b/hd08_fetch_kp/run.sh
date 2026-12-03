# Wait for the pilot keypoints (hd04 cam3, hd06 cam1/cam5) and copy the small npz files into results.
T=$(ls -d $W/human/kp2d/*哈农_No.1_TIME_36S_BPM_100_TAKE_01*)
for i in $(seq 1 120); do [ -f "$T/CAM_1.npz" ] && [ -f "$T/CAM_3.npz" ] && [ -f "$T/CAM_5.npz" ] && break; sleep 60; done
mkdir -p $OUT/kp; cp "$T"/CAM_*.npz $OUT/kp/; ls -la $OUT/kp

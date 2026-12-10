# plan9 (RM75 + L20, pure planning)

Where plan8 (all_c01) loses frames, 6 clips (54,195,247,389,430,108), counting missed target frames:

| | never sounded | late onset | ends too early | gap mid-note | note dropped by DP | wrong frames |
|---|---|---|---|---|---|---|
| x1 (stock arm) | 564 | 303 | 734 | 303 | 251 | 265 |
| x30 (stiff arm) | 142 | 112 | 781 | 81 | 250 | 746 |

- With a stiff arm, "ends too early" is 57% of the missed frames. 614 of its 781 frames are the plan itself lifting the finger before the note ends (CUT when the arm moves on to the next hand position). Without CUT, the finger keeps its command but is dragged off the key.
- Rehearse-and-patch (repair9.py) was tested and NOT adopted. Leading the arm command before missed onsets, and lifting the nearest idle finger at wrong presses, both made clip 54 worse: each patch caused new errors elsewhere.

Fix: the hand-window DP (phrase_dp9.py, written by GPT, exact vs brute force) also charges `w_cut` per held-note frame a move would cut. eval9.py, 14 clips (diag/clips14.txt):

| w_cut | x1 mean F1 | x30 mean F1 |
|---|---|---|
| 0 (= plan8) | 0.352 | 0.534 |
| 0.3 | 0.362 | 0.540 |
| 1 (chosen) | 0.364 | 0.549 |
| 3 | 0.364 | 0.549 |

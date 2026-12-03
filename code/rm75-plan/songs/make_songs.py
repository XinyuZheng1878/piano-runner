"""Simple right-hand melodies (one note at a time, narrow range) as PIG-style .proto files (finger in note.part).
Ode to Joy is the same 15-note phrase the real right hand already plays (rm_piano_player right_hand_ode_to_joy.yaml)."""
import json, os
from note_seq.protobuf import music_pb2
D = os.path.join(os.path.dirname(__file__), "songs")
C4 = 60
SONGS = {  # (midi pitch, beats); right-hand finger guess in part (1 index .. 4 little; the planner reassigns)
    "ode_to_joy": [(64,1),(64,1),(65,1),(67,1),(67,1),(65,1),(64,1),(62,1),(60,1),(60,1),(62,1),(64,1),(64,1.5),(62,.5),(62,2)],
    "twinkle":    [(60,1),(60,1),(67,1),(67,1),(69,1),(69,1),(67,2),(65,1),(65,1),(64,1),(64,1),(62,1),(62,1),(60,2)],
}
def write(name, notes, beat):
    seq = music_pb2.NoteSequence(); t = 0.0
    lo = min(p for p, _ in notes)
    for p, b in notes:
        n = seq.notes.add(); n.pitch = p; n.velocity = 80; n.start_time = t; n.end_time = t + b * beat - 0.05
        n.part = min(4, max(1, 1 + (p - lo) // 2)); t += b * beat
    seq.total_time = t
    open(os.path.join(D, f"{name}.proto"), "wb").write(seq.SerializeToString())
    return t
clips = []
for name, notes in SONGS.items():
    for beat in (0.5, 0.3):  # 120 and 200 bpm (0.3 s/note = the real hand's current tempo)
        fn = f"{name}_{int(beat*1000)}ms"
        T = write(fn, notes, beat)
        clips.append(dict(file=fn + ".proto", t0=0.0, t1=round(T, 2), n_notes=len(notes), category="single",
                          notes_per_s=round(len(notes) / T, 2)))
json.dump({"clips": clips}, open(os.path.join(D, "clips.json"), "w"), indent=1)
print(json.dumps(clips, indent=1))

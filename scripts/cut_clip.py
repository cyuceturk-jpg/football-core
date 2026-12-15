"""Stream-copy cut (no re-encode) with PyAV. Usage: python scripts/cut_clip.py in.mp4 out.mp4 start_s dur_s"""
import sys
import av

src, dst, start, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
inp = av.open(src)
vs = inp.streams.video[0]
out = av.open(dst, "w")
os_ = out.add_stream_from_template(vs)
inp.seek(int(start / vs.time_base), stream=vs, backward=True)  # lands on the keyframe at/before start
t0 = None
for p in inp.demux(vs):
    if p.dts is None:
        continue
    t = float(p.pts * vs.time_base) if p.pts is not None else None
    if t is None or t < start - 5:
        continue
    if t0 is None:
        t0 = p.pts if p.is_keyframe else None
        if t0 is None:
            continue
    if (p.pts - t0) * vs.time_base > dur:
        break
    p.stream = os_
    p.pts -= t0; p.dts -= t0
    out.mux(p)
out.close()

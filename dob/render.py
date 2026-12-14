"""Turn film keyframes into an MP4 with slow push-ins and crossfades (ffmpeg)."""
import json, subprocess, os

FPS = 24


def to_video(out_dir, name="film"):
    meta = json.load(open(f"{out_dir}/{name}/film.json"))
    shots = meta["shots"]
    inputs, filters = [], []
    for i, s in enumerate(shots):
        d = s.get("duration_s", 3)
        frames = int(d * FPS)
        inputs += ["-i", f"{out_dir}/{s['img']}"]  # one frame in; zoompan makes d*FPS frames
        zoom = "min(zoom+0.0009,1.12)" if i % 2 == 0 else "if(eq(on,0),1.12,max(zoom-0.0009,1.0))"
        filters.append(f"[{i}:v]scale=2048:-2,zoompan=z='{zoom}':d={frames}:"
                       f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1024x576:fps={FPS},"
                       f"format=yuv420p,setpts=PTS-STARTPTS[v{i}]")
    xf, last, t = 0.5, "v0", shots[0].get("duration_s", 3)
    for i in range(1, len(shots)):
        filters.append(f"[{last}][v{i}]xfade=transition=fade:duration={xf}:offset={t - xf}[x{i}]")
        last, t = f"x{i}", t + shots[i].get("duration_s", 3) - xf
    out = f"{out_dir}/{name}/{name}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filters),
           "-map", f"[{last}]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out]
    subprocess.run(cmd, check=True)
    return out

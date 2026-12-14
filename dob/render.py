"""Turn film keyframes into an MP4 (ffmpeg if available) and an animated GIF preview (Pillow)."""
import json, os, shutil, subprocess
from PIL import Image

FPS = 24


def to_gif(out_dir: str, out_gif: str, name: str = "film", width: int = 512) -> str:
    """Create a smooth crossfaded animated GIF directly via Pillow (zero ffmpeg dependency)."""
    meta = json.load(open(f"{out_dir}/{name}/film.json"))
    shots = meta["shots"]
    height = int(width * 9 / 16)
    imgs = [Image.open(f"{out_dir}/{s['img']}").convert("RGB").resize((width, height), Image.LANCZOS) for s in shots]

    frames: list[Image.Image] = []
    durations: list[int] = []
    for i, im in enumerate(imgs):
        frames.append(im)
        durations.append(int(shots[i].get("duration_s", 3) * 650))
        nxt = imgs[(i + 1) % len(imgs)]
        for alpha in (0.25, 0.5, 0.75):
            frames.append(Image.blend(im, nxt, alpha))
            durations.append(90)

    os.makedirs(os.path.dirname(out_gif) or ".", exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out_gif


def to_video(out_dir: str, name: str = "film") -> str:
    """Render MP4 with ffmpeg when available; fall back cleanly to animated GIF via Pillow."""
    gif_out = f"{out_dir}/{name}/{name}.gif"
    to_gif(out_dir, gif_out, name=name)
    if not shutil.which("ffmpeg"):
        return gif_out

    meta = json.load(open(f"{out_dir}/{name}/film.json"))
    shots = meta["shots"]
    inputs, filters = [], []
    for i, s in enumerate(shots):
        d = s.get("duration_s", 3)
        frames = int(d * FPS)
        inputs += ["-i", f"{out_dir}/{s['img']}"]
        zoom = "min(zoom+0.0009,1.12)" if i % 2 == 0 else "if(eq(on,0),1.12,max(zoom-0.0009,1.0))"
        filters.append(
            f"[{i}:v]scale=2048:-2,zoompan=z='{zoom}':d={frames}:"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1024x576:fps={FPS},"
            f"format=yuv420p,setpts=PTS-STARTPTS[v{i}]"
        )
    xf, last, t = 0.5, "v0", shots[0].get("duration_s", 3)
    for i in range(1, len(shots)):
        filters.append(f"[{last}][v{i}]xfade=transition=fade:duration={xf}:offset={t - xf}[x{i}]")
        last, t = f"x{i}", t + shots[i].get("duration_s", 3) - xf
    out = f"{out_dir}/{name}/{name}.mp4"
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filters),
        "-map", f"[{last}]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", out,
    ]
    subprocess.run(cmd, check=True)
    return out

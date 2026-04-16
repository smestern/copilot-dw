from pathlib import Path
import argparse
import subprocess
import tempfile
import sys

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def ffconcat_escape(p: Path) -> str:
    s = p.resolve().as_posix()
    return s.replace("'", r"'\''")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render images from ./video into an MP4 using ffmpeg."
    )
    parser.add_argument("--input-dir", default="./video", help="Directory with images")
    parser.add_argument("--output", default="output.mp4", help="Output MP4 file")
    parser.add_argument("--fps", type=float, default=30.0, help="Frames per second")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg executable path")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        return 1

    images = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        print(f"No images found in {input_dir}", file=sys.stderr)
        return 1

    frame_duration = 1.0 / args.fps

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        list_file = Path(f.name)
        for img in images:
            f.write(f"file '{ffconcat_escape(img)}'\n")
            f.write(f"duration {frame_duration:.12f}\n")
        # Repeat last frame so its duration is applied by concat demuxer
        f.write(f"file '{ffconcat_escape(images[-1])}'\n")

    cmd = [
        args.ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-vsync",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(Path(args.output)),
    ]

    try:
        subprocess.run(cmd, check=True)
        print(f"Created: {args.output}")
        return 0
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg failed with exit code {e.returncode}", file=sys.stderr)
        return e.returncode
    finally:
        try:
            list_file.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
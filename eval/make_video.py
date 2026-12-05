"""Turn frames saved with PROJECT_RECORD_DIR into mp4 files (one per run folder).

    conda activate vfm
    pip install imageio[ffmpeg]
    python eval/make_video.py results/frames
"""
import glob
import os
import sys

import imageio.v2 as imageio


def main(root, fps=10):
    for run in sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)):
        frames = sorted(glob.glob(os.path.join(run, "*.jpg")))
        if not frames:
            continue
        out = run.rstrip("/\\\\") + ".mp4"
        with imageio.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
            for f in frames:
                w.append_data(imageio.imread(f))
        print("%s: %d frames -> %s" % (run, len(frames), out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "frames"))

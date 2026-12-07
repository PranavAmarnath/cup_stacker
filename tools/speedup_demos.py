#!/usr/bin/env python3
"""Speed up demo videos and add a Pi-style "autonomous, 4x speed" badge (bottom left).

    python3 speedup_demos.py "/path/to/Demos - 1x Speed"            # 4x (default)
    python3 speedup_demos.py "/path/to/Demos - 1x Speed" --speed 5

Writes to a sibling folder "Demos - 4x Speed" (MP4, H.264, no audio). iPhone HDR clips are
tone-mapped to normal (SDR) color so they don't look washed out in Slides/PowerPoint.
Needs ffmpeg/ffprobe on PATH (macOS: brew install ffmpeg) and Pillow (pip install pillow).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

VIDEO_EXT = ('.mov', '.mp4', '.m4v')
FONTS = ['/usr/share/fonts/opentype/inter/Inter-Medium.otf',      # Linux (Inter)
         '/Library/Fonts/Inter-Medium.otf',
         '/System/Library/Fonts/HelveticaNeue.ttc',               # macOS
         '/System/Library/Fonts/Helvetica.ttc',
         'C:/Windows/Fonts/segoeui.ttf']                          # Windows


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,color_transfer', '-of', 'json', path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)['streams'][0]
    return s['width'], s['height'], s.get('color_transfer', '')


def font(size):
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def badge(text, short_side, path):
    """Rounded, semi-transparent dark bubble with white text, sized to the video."""
    fs = max(14, round(short_side * 0.032))
    f = font(fs)
    x0, y0, x1, y1 = f.getbbox(text)
    px, py = round(fs * 0.7), round(fs * 0.45)
    w, h = (x1 - x0) + 2 * px, (y1 - y0) + 2 * py
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=round(h * 0.28), fill=(30, 30, 30, 150))
    d.text((px - x0, py - y0), text, font=f, fill=(255, 255, 255, 240))
    img.save(path)
    return round(short_side * 0.035)          # margin from the frame edge


def process(src, dst, speed, text, tmp):
    w, h, transfer = probe(src)
    png = os.path.join(tmp, 'badge.png')
    m = badge(text, min(w, h), png)
    hdr = transfer in ('arib-std-b67', 'smpte2084')
    tone = ('zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
            'zscale=t=bt709:m=bt709:r=tv,') if hdr else ''
    vf = (f'[0:v]{tone}setpts=PTS/{speed},fps=30,format=yuv420p[v];'
          f'[v][1:v]overlay={m}:H-h-{m}:format=auto,format=yuv420p')
    subprocess.run(['ffmpeg', '-v', 'error', '-stats', '-y', '-i', src, '-i', png,
                    '-filter_complex', vf, '-an', '-c:v', 'libx264', '-preset', 'medium',
                    '-crf', '20', '-movflags', '+faststart', dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', help='folder with the 1x videos')
    ap.add_argument('--speed', type=int, default=4)
    ap.add_argument('--text', default='autonomous, {s}x speed')
    a = ap.parse_args()
    src_dir = os.path.abspath(a.folder)
    out_dir = os.path.join(os.path.dirname(src_dir), f'Demos - {a.speed}x Speed')
    os.makedirs(out_dir, exist_ok=True)
    text = a.text.format(s=a.speed)
    vids = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(VIDEO_EXT))
    if not vids:
        sys.exit(f'No videos in {src_dir}')
    with tempfile.TemporaryDirectory() as tmp:
        for f in vids:
            dst = os.path.join(out_dir, os.path.splitext(f)[0] + f'_{a.speed}x.mp4')
            print(f'{f} -> {dst}')
            process(os.path.join(src_dir, f), dst, a.speed, text, tmp)
    print(f'Done: {out_dir}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Speed up demo videos and add a Pi-style "autonomous, 4x speed" badge (bottom left).

    python3 speedup_demos.py "/path/to/Demos - 1x Speed"            # 4x (default)
    python3 speedup_demos.py "/path/to/Demos - 1x Speed" --speed 5
    python3 speedup_demos.py "/path/to/Robustness" --captions captions.csv

Captions (optional): a CSV with lines   video_name,start_s,end_s,text   where the times are in the
ORIGINAL (1x) video, e.g.   IMG_7500.MOV,42,52,Human: moves the stack
Each caption shows as a pill at the top left while that part plays (like Pi's "Human: ..." labels).
Captions that overlap in time stack downward (no gaps), each shown >= --min-caption s (default 4).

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


def load_captions(path):
    """{video file name: [(start_s, end_s, text), ...]} from a CSV (times in the 1x video)."""
    import csv
    caps = {}
    with open(path, newline='') as f:
        for row in csv.reader(f):
            if len(row) < 4 or row[0].strip().startswith('#'):
                continue
            name, a, b, text = row[0].strip(), float(row[1]), float(row[2]), ','.join(row[3:]).strip()
            caps.setdefault(name, []).append((a, b, text))
    return caps


def badge(text, short_side, path):
    """Rounded, semi-transparent dark bubble with white text, sized to the video."""
    fs = max(14, round(short_side * 0.032))
    f = font(fs)
    x0, _, x1, _ = f.getbbox(text)
    _, y0, _, y1 = f.getbbox('Hg()')          # same height for every badge, whatever the text
    px, py = round(fs * 0.7), round(fs * 0.45)
    w, h = (x1 - x0) + 2 * px, (y1 - y0) + 2 * py
    img = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=round(h * 0.28), fill=(30, 30, 30, 150))
    d.text((px - x0, py - y0), text, font=f, fill=(255, 255, 255, 240))
    img.save(path)
    return round(short_side * 0.035)          # margin from the frame edge


def process(src, dst, speed, text, tmp, captions=()):
    w, h, transfer = probe(src)
    png = os.path.join(tmp, 'badge.png')
    m = badge(text, min(w, h), png)
    inputs = ['-i', src, '-i', png]
    hdr = transfer in ('arib-std-b67', 'smpte2084')
    tone = ('zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,'
            'zscale=t=bt709:m=bt709:r=tv,') if hdr else ''
    vf = (f'[0:v]{tone}setpts=PTS/{speed},fps=30,format=yuv420p[v0];'
          f'[v0][1:v]overlay={m}:H-h-{m}:format=auto[v1]')
    last = 'v1'
    # Caption pills at the top left. Captions showing at the same time stack downward with no gaps:
    # split the timeline wherever one starts or ends and give each piece its own row.
    caps = sorted(captions)
    pngs = []
    for i, (_, _, ctext) in enumerate(caps):
        pngs.append(os.path.join(tmp, f'cap{i}.png'))
        badge(ctext, min(w, h), pngs[i])
    ch = Image.open(pngs[0]).height if pngs else 0
    cuts = sorted({t for a, b, _ in caps for t in (a, b)})
    pieces = {}                                          # (caption, row) -> [(start, end), ...]
    for t0, t1 in zip(cuts, cuts[1:]):
        on = [i for i, (a, b, _) in enumerate(caps) if a <= t0 and b >= t1]
        for row, i in enumerate(on):
            p = pieces.setdefault((i, row), [])
            if p and abs(p[-1][1] - t0) < 1e-9:
                p[-1] = (p[-1][0], t1)
            else:
                p.append((t0, t1))
    n = 2
    for (i, row), spans in sorted(pieces.items()):
        inputs += ['-i', pngs[i]]
        y = m + row * (ch + m // 4)
        en = '+'.join(f'gte(t,{a / speed:.3f})*lt(t,{b / speed:.3f})' for a, b in spans)
        vf += f";[{last}][{n}:v]overlay={m}:{y}:format=auto:enable='{en}'[c{n}]"
        last = f'c{n}'
        n += 1
    vf += f';[{last}]format=yuv420p'
    subprocess.run(['ffmpeg', '-v', 'error', '-stats', '-y', *inputs,
                    '-filter_complex', vf, '-an', '-c:v', 'libx264', '-preset', 'medium',
                    '-crf', '20', '-movflags', '+faststart', dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', help='folder with the 1x videos')
    ap.add_argument('--speed', type=int, default=4)
    ap.add_argument('--text', default='autonomous, {s}x speed')
    ap.add_argument('--captions', help='CSV: video_name,start_s,end_s,text (1x times)')
    ap.add_argument('--min-caption', type=float, default=4.0,
                    help='show each caption at least this many seconds in the sped-up video')
    a = ap.parse_args()
    src_dir = os.path.abspath(a.folder)
    out_dir = os.path.join(os.path.dirname(src_dir), f'Demos - {a.speed}x Speed')
    os.makedirs(out_dir, exist_ok=True)
    text = a.text.format(s=a.speed)
    caps = load_captions(a.captions) if a.captions else {}
    hold = a.min_caption * a.speed                  # in 1x seconds
    caps = {k: [(s, max(e, s + hold), t) for s, e, t in v] for k, v in caps.items()}
    vids = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(VIDEO_EXT))
    if not vids:
        sys.exit(f'No videos in {src_dir}')
    with tempfile.TemporaryDirectory() as tmp:
        for f in vids:
            dst = os.path.join(out_dir, os.path.splitext(f)[0] + f'_{a.speed}x.mp4')
            print(f'{f} -> {dst}')
            process(os.path.join(src_dir, f), dst, a.speed, text, tmp, caps.get(f, []))
    print(f'Done: {out_dir}')


if __name__ == '__main__':
    main()

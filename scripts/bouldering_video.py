#!/usr/bin/env python3
"""Render visually reviewed bouldering plans; never infer colors or attempts.
Dependencies: opencv-python, numpy, Pillow, imageio-ffmpeg (or ffmpeg in PATH).
All plan times and face anchors are ORIGINAL SOURCE seconds and pixels.
"""
import argparse
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from climbing_plan import prepare_plan

COLOR_ORDER = ['紫色', '绿色', '黄色', '橙色', '红色']
# No default HDR tone map: the plan must contain a user-approved explicit chain.


def ffmpeg():
    path = shutil.which('ffmpeg')
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError('FFmpeg unavailable; locate an installed copy or install authorized dependencies.') from exc


def run(args):
    p = subprocess.run([ffmpeg(), '-nostdin', '-hide_banner'] + args,
                       capture_output=True, encoding='utf-8', errors='replace')
    if p.returncode:
        raise RuntimeError(p.stderr[-5000:])
    return p


def digest(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def absolute_file(value):
    p = pathlib.Path(value).expanduser()
    if not p.is_absolute() or not p.is_file():
        raise ValueError(f'Existing absolute file path required: {value}')
    if '\n' in str(p) or '\r' in str(p):
        raise ValueError('Newline characters in file paths are unsupported.')
    return p.resolve()


def probe(value):
    path = absolute_file(value)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot decode video: {path}')
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    p = subprocess.run([ffmpeg(), '-nostdin', '-hide_banner', '-i', str(path)],
                       capture_output=True, encoding='utf-8', errors='replace')
    text = p.stderr
    duration = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)', text)
    if not duration or min(size) <= 0 or fps <= 0:
        raise ValueError(f'Invalid video metadata: {path}')
    seconds = int(duration[1]) * 3600 + int(duration[2]) * 60 + float(duration[3])
    rotation = re.search(r'rotation of ([\-\d.]+)', text)
    if rotation and abs(float(rotation[1])) % 360 > 0.1:
        raise ValueError('Rotated source: normalize orientation first and verify its time/coordinate mapping.')
    if 'smpte2084' in text:
        color = 'unsupported-pq'
    elif 'arib-std-b67' in text:
        color = 'hlg'
    elif 'bt709' in text:
        color = 'sdr'
    else:
        color = 'unknown'
    return {'path': str(path), 'duration': seconds, 'frames': count, 'fps': fps,
            'size': size, 'has_audio': 'Audio:' in text, 'color_mode': color,
            'streams': text}


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number.')
    return float(value)


def natural(value):
    return tuple((1, int(x)) if x.isdigit() else (0, x.casefold())
                 for x in re.split(r'(\d+)', value))


def ordered(clips):
    """Return None unless ALL actual start-tape colors were visually verified."""
    if any(c.get('color_verified') is not True or c.get('color') not in COLOR_ORDER for c in clips):
        return None
    return sorted(clips, key=lambda c: (COLOR_ORDER.index(c['color']), natural(pathlib.Path(c['file']).name), c['id']))


def validate_plan(plan):
    if plan.get('speed', 1) != 1:
        raise ValueError('Bouldering stays at original speed; use difficulty_video.py for difficulty.')
    prepared = prepare_plan(plan, style='bouldering')
    clips = prepared['clips']
    ids = set()
    for c in clips:
        ident = c.get('id')
        if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', ident) or ident in ids:
            raise ValueError('Clip ids must be unique, filesystem-safe strings.')
        ids.add(ident)
        absolute_file(c['file'])
        start, end = number(c['start'], 'start'), number(c['end'], 'end')
        if start < 0 or end <= start:
            raise ValueError(f'Invalid source interval: {ident}')
        for flag in ['attempts_reviewed', 'boundaries_reviewed', 'privacy_reviewed']:
            if c.get(flag) is not True:
                raise ValueError(f'Human review required: {ident}.{flag}')
        if 'color_verified' in c and not isinstance(c['color_verified'], bool):
            raise ValueError('color_verified must be boolean.')
        for track in c.get('masks', []):
            if track.get('view') not in ('front', 'side', 'front_or_side'):
                raise ValueError('Only visible front/side bystander faces may be masked; reject back-of-head tracks.')
            a, b = number(track['start'], 'mask.start'), number(track['end'], 'mask.end')
            if a < start or b > end or a >= b or track.get('visual_reviewed') is not True:
                raise ValueError(f'Mask interval must be reviewed and inside selected source interval: {ident}')
            anchors = track.get('anchors', [])
            if len(anchors) < 2:
                raise ValueError('At least two face anchors required.')
            previous = -math.inf
            for row in anchors:
                if len(row) != 5:
                    raise ValueError('Face anchors must be [source_s,x,y,w,h].')
                t, x, y, w, h = [number(v, 'anchor') for v in row]
                if t <= previous or w <= 0 or h <= 0:
                    raise ValueError('Anchors require strictly increasing times and positive width/height.')
                previous = t
            if anchors[0][0] > a or anchors[-1][0] < b:
                raise ValueError('Anchors must cover the entire mask interval, including entry and exit.')
    return clips


def face_boxes(c, source_t):
    boxes = []
    for track in c.get('masks', []):
        if track.get('view') in ('back', 'back_of_head'):
            continue
        if track['start'] <= source_t <= track['end']:
            anchors = np.asarray(track['anchors'], dtype=float)
            boxes.append([float(np.interp(source_t, anchors[:, 0], anchors[:, i])) for i in range(1, 5)])
    return boxes


def sticker(frame, boxes):
    for x, y, w, h in boxes:
        center = (int(round(x + w / 2)), int(round(y + h / 2)))
        rx = max(3, int(math.ceil(w * 0.68 + 2)))
        ry = max(3, int(math.ceil(h * 0.78 + 2)))
        cv2.ellipse(frame, center, (rx, ry), 0, 0, 360, (249, 236, 228), -1, cv2.LINE_AA)
        cv2.ellipse(frame, center, (max(1, rx - 2), max(1, ry - 2)), 0, 0, 360, (232, 196, 137), -1, cv2.LINE_8)
        cv2.ellipse(frame, center, (max(1, rx - 3), max(1, ry - 3)), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_8)
        pts = []
        radius = min(rx, ry) * 0.39
        for i in range(10):
            angle = -math.pi / 2 + i * math.pi / 5
            r = radius if i % 2 == 0 else radius * 0.45
            pts.append([int(center[0] + math.cos(angle) * r), int(center[1] + math.sin(angle) * r)])
        cv2.fillPoly(frame, [np.asarray(pts, dtype=np.int32)], (255, 255, 255), cv2.LINE_AA)
    return frame


def sheet(args):
    info = probe(args.input)
    output = pathlib.Path(args.output)
    if output.exists() or not output.parent.is_dir():
        raise ValueError('Use a new image filename in an existing output directory.')
    clip = None
    if args.plan:
        plan = json.loads(absolute_file(args.plan).read_text(encoding='utf-8'))
        clip = next((c for c in validate_plan(plan) if c['id'] == args.clip), None)
        if clip is None or pathlib.Path(clip['file']).resolve() != pathlib.Path(info['path']):
            raise ValueError('Selected clip id must match input file.')
    cap = cv2.VideoCapture(info['path'])
    times = [number(float(t), 'time') for t in args.times.split(',')]
    frames = []
    for t in times:
        if not 0 <= t < info['duration']:
            raise ValueError('Preview time outside source.')
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            raise ValueError(f'Preview decode failed at requested source time {t}')
        actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if clip:
            sticker(f, face_boxes(clip, actual))
        if args.crop:
            x1, y1, x2, y2 = [int(x) for x in args.crop.split(',')]
            if not (0 <= x1 < x2 <= f.shape[1] and 0 <= y1 < y2 <= f.shape[0]):
                raise ValueError('Invalid crop rectangle.')
            f = f[y1:y2, x1:x2]
        frames.append((t, actual, Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))))
    cap.release()
    width = args.width
    height = round(width * frames[0][2].height / frames[0][2].width)
    cols = min(5, len(frames))
    canvas = Image.new('RGB', (cols * width, math.ceil(len(frames) / cols) * (height + 34)), 'white')
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, (t, actual, image) in enumerate(frames):
        x, y = i % cols * width, i // cols * (height + 34)
        canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (x, y + 34))
        d.text((x + 4, y + 8), f'source {actual:.3f}s (req {t:.3f})', font=font, fill='black')
    canvas.save(output)
    return {'preview': str(output.resolve()), 'color_preview': 'Decoded preview only; verify HLG normalization separately.'}


def check(path, expected=None, full=True):
    result = probe(path)
    if expected is not None and abs(result['duration'] - expected) > 0.15:
        raise ValueError(f'Unexpected duration: {path}')
    if full:
        run(['-v', 'error', '-xerror', '-i', str(path), '-map', '0:v:0', '-map', '0:a:0?', '-f', 'null', '-'])
        result['full_decode_ok'] = True
    if result['has_audio']:
        audio = run(['-i', str(path), '-vn', '-af', 'volumedetect', '-f', 'null', '-'])
        level = re.search(r'mean_volume: ([\-\w.]+) dB', audio.stderr)
        result['audio_mean_db'] = level[1] if level else None
    result.pop('streams')
    return result


def encode_options(color='sdr'):
    """SDR stays BT.709 8-bit. HLG is an explicit opt-in, never the default."""
    if color == 'hlg':
        return ['-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-threads', '2',
                '-pix_fmt', 'yuv420p10le', '-profile:v', 'high10', '-g', '60',
                '-color_primaries', 'bt2020', '-color_trc', 'arib-std-b67',
                '-colorspace', 'bt2020nc', '-color_range', 'tv']
    if color != 'sdr':
        raise ValueError('encode color must be sdr or hlg.')
    return ['-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-g', '60', '-color_primaries', 'bt709',
            '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv']


def reviewed_source_color(c, info):
    actual = info['color_mode']
    declared = c.get('source_color', actual)
    if actual == 'unsupported-pq' or declared not in ('hlg', 'sdr'):
        raise ValueError('Unsupported/unknown color metadata; do not relabel HDR.')
    if actual in ('hlg', 'sdr') and declared != actual:
        raise ValueError('source_color cannot override known source metadata or relabel HDR as SDR.')
    if actual == 'unknown' and c.get('color_conversion_reviewed') is not True:
        raise ValueError('Missing-tag source_color requires human color review.')
    return declared


def normalize(c, info, path, fps, encode_color='sdr'):
    expected_frames = round((c['end'] - c['start']) * fps)
    duration = expected_frames / fps
    if expected_frames < 1 or c['end'] > info['duration'] + 0.04:
        raise ValueError('Selected interval is too short or outside source duration.')
    # fps needs a little source past the last tick, or the final frame is dropped.
    read_seconds = duration + 2.5 / fps
    color = reviewed_source_color(c, info)
    if encode_color == 'hlg':
        if color != 'hlg':
            raise ValueError('keep_hlg encode only applies to real HLG sources; do not relabel SDR as HLG.')
        # Matrix-only 8-bit to 10-bit. Transfer stays HLG; this is not a tag rewrite and not a tone map.
        vf = ('scale=in_color_matrix=bt2020:in_range=tv:out_color_matrix=bt2020:out_range=tv,'
              f'fps={fps},setsar=1,format=yuv420p10le')
    elif color == 'hlg':
        if c.get('color_conversion_reviewed') is not True:
            raise ValueError('HDR mapping is not an approved default: confirm a source-matched short sample first.')
        from difficulty_video import validate_hlg_filter
        approved_filter = validate_hlg_filter(c)
        vf = approved_filter + f',fps={fps},setsar=1'
    else:
        vf = f'fps={fps},setsar=1'
    vf += ',tpad=stop_mode=clone:stop_duration=0.12'
    args = ['-loglevel', 'error', '-n', '-ss', str(c['start']), '-i', info['path']]
    if not info['has_audio']:
        args += ['-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=stereo']
    args += ['-t', f'{read_seconds:.9f}', '-map', '0:v:0', '-map', '0:a:0' if info['has_audio'] else '1:a:0',
             '-vf', vf, '-af', f'atrim=duration={duration:.9f},asetpts=PTS-STARTPTS,aresample=44100,apad=whole_dur={duration:.9f}']
    run(args + encode_options(encode_color) + ['-frames:v', str(expected_frames),
                                                '-c:a', 'pcm_s16le', '-ar', '44100', '-ac', '2', '-map_metadata', '-1', str(path)])
    return duration


def mask(c, base, dst, size, fps, duration, encode_color='sdr'):
    expected = round(duration * fps)
    args = [ffmpeg(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{size[0]}x{size[1]}', '-r', str(fps),
            '-i', 'pipe:0', '-i', str(base), '-t', f'{duration:.9f}', '-map', '0:v:0', '-map', '1:a:0']
    if encode_color == 'hlg':
        decode_vf = 'scale=in_color_matrix=bt2020:in_range=tv:out_range=full,format=bgr24'
        color = ['-vf', 'scale=in_range=full:out_range=tv:in_color_matrix=bt2020:out_color_matrix=bt2020,'
                        'format=yuv420p10le,setparams=range=tv:color_primaries=bt2020:'
                        'color_trc=arib-std-b67:colorspace=bt2020nc',
                 '-filter_threads', '1']
    elif encode_color == 'sdr':
        decode_vf = 'scale=in_color_matrix=bt709:in_range=limited:out_range=full,format=bgr24'
        color = ['-vf', 'scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p,'
                        'setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
                 '-filter_threads', '1']
    else:
        raise ValueError('encode color must be sdr or hlg.')
    decode = [ffmpeg(), '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror', '-i', str(base),
              '-an', '-vf', decode_vf,
              '-filter_threads', '1', '-frames:v', str(expected), '-vsync', '0',
              '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1']
    count = marked = 0
    log, decode_log = dst.with_suffix('.log'), dst.with_suffix('.decode.log')
    with log.open('xb') as err, decode_log.open('xb') as derr:
        decoder = subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=derr)
        proc = subprocess.Popen(args + color + encode_options(encode_color) + ['-c:a', 'copy', str(dst)],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
        try:
            for count in range(expected):
                needed, chunks = size[0] * size[1] * 3, []
                while needed:
                    raw = decoder.stdout.read(needed)
                    if not raw:
                        raise RuntimeError('Face-mask decode ended early.')
                    chunks.append(raw)
                    needed -= len(raw)
                frame = np.frombuffer(b''.join(chunks), dtype=np.uint8).reshape(size[1], size[0], 3).copy()
                boxes = face_boxes(c, c['start'] + count / fps)
                if boxes:
                    sticker(frame, boxes)
                    marked += 1
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            decoder.stdout.close()
            code, decode_code = proc.wait(), decoder.wait()
        except BaseException:
            for worker in (proc, decoder):
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait()
            raise
        finally:
            if not proc.stdin.closed:
                proc.stdin.close()
            if not decoder.stdout.closed:
                decoder.stdout.close()
    if code or decode_code or log.read_text(encoding='utf-8').strip() or decode_log.read_text(encoding='utf-8').strip():
        raise RuntimeError(f'Face render failed; inspect {log} and {decode_log}')
    return marked


def export_mp4(src, dst):
    run(['-loglevel', 'error', '-n', '-i', str(src), '-c:v', 'copy', '-c:a', 'aac',
         '-b:a', '128k', '-ar', '44100', '-ac', '2', '-movflags', '+faststart',
         '-video_track_timescale', '30000', '-map_metadata', '-1', str(dst)])


def render(args):
    plan = json.loads(absolute_file(args.plan).read_text(encoding='utf-8'))
    clips = validate_plan(plan)
    output = pathlib.Path(args.output).expanduser()
    if not output.is_absolute() or output.exists() or not output.parent.is_dir():
        raise ValueError('Use a NEW absolute output directory whose parent already exists; never overwrite exports.')
    fps = plan.get('output_fps', 30)
    if type(fps) is not int or not 1 <= fps <= 120:
        raise ValueError('output_fps must be an integer from 1 to 120.')
    concat_requested = plan.get('concatenate', True)
    if type(concat_requested) is not bool:
        raise ValueError('concatenate must be boolean.')
    infos = {c['id']: probe(c['file']) for c in clips}
    if len({tuple(i['size']) for i in infos.values()}) != 1 or any(any(v % 2 for v in i['size']) for i in infos.values()):
        raise ValueError('Normalize different/odd dimensions without distortion first.')
    needs_hlg = False
    for c in clips:
        info = infos[c['id']]
        color = reviewed_source_color(c, info)
        if c['end'] > info['duration'] + 0.04 or round((c['end'] - c['start']) * fps) < 1:
            raise ValueError('Selected source interval is outside duration or shorter than one frame.')
        needs_hlg = needs_hlg or color == 'hlg'
    policy = plan.get('color_policy')
    if needs_hlg:
        if policy == 'sdr_bt709':
            if not isinstance(plan.get('hlg_filter'), str) or not plan['hlg_filter'].strip():
                raise ValueError('Confirm explicit SDR color_policy and sample-approved hlg_filter; never silently apply experimental HDR defaults.')
            from difficulty_video import validate_hlg_filter
            approved_filter = validate_hlg_filter(plan)
            for c in clips:
                if reviewed_source_color(c, infos[c['id']]) == 'hlg':
                    if c.get('color_conversion_reviewed') is not True:
                        raise ValueError('HDR short sample needs human color approval before a full render.')
                    c['hlg_filter'] = approved_filter
                    c['hlg_filter_reviewed'] = plan['hlg_filter_reviewed']
                    c['hlg_filter_evidence'] = plan['hlg_filter_evidence']
            available = run(['-filters']).stdout
            if not all(name in available for name in ['zscale', 'tonemap']):
                raise ValueError('HLG conversion needs zscale and tonemap; do not just relabel colors.')
        elif policy == 'keep_hlg':
            if plan.get('keep_hlg_reviewed') is not True or not isinstance(plan.get('keep_hlg_evidence'), str) or not plan['keep_hlg_evidence'].strip():
                raise ValueError('keep_hlg is not a default. Require keep_hlg_reviewed and keep_hlg_evidence for this batch only.')
        else:
            raise ValueError('Confirm explicit SDR color_policy and sample-approved hlg_filter; never silently apply experimental HDR defaults.')
    elif policy not in (None, 'sdr_bt709', 'keep_hlg'):
        raise ValueError('color_policy must be sdr_bt709 or an explicit keep_hlg opt-in.')
    hashes = {i['path']: digest(i['path']) for i in infos.values()}
    output.mkdir()
    work = output / 'analysis'
    singles = output / 'clips'
    work.mkdir()
    singles.mkdir()
    def clip_encode_color(c):
        if policy == 'keep_hlg' and reviewed_source_color(c, infos[c['id']]) == 'hlg':
            return 'hlg'
        return 'sdr'

    report = {'sources_sha256': hashes, 'rules': {'style': 'bouldering', 'speed': 1, 'color_order': COLOR_ORDER, 'sort_basis': 'start-tape', 'color_policy': policy}, 'selection_and_dedup': prepare_plan(plan, 'bouldering'), 'clips': []}
    selected = {}
    for c in clips:
        info = infos[c['id']]
        enc = clip_encode_color(c)
        base = work / (c['id'] + '_normalized.mkv')
        duration = normalize(c, info, base, fps, enc)
        used = base
        covered = 0
        if c.get('masks'):
            used = work / (c['id'] + '_private.mkv')
            covered = mask(c, base, used, info['size'], fps, duration, enc)
        dst = singles / (c['id'] + '.mp4')
        export_mp4(used, dst)
        verified = check(dst, duration)
        if verified['frames'] != round(duration * fps) or not verified['has_audio']:
            raise ValueError(f'Frame/audio mismatch: {dst}')
        verified.update(id=c['id'], start=c['start'], end=c['end'], color=c.get('color'),
                        exact_duration=duration, intermediate=str(used), masked_frames=covered,
                        original_audio_present=info['has_audio'], encode_color=enc)
        report['clips'].append(verified)
        selected[c['id']] = verified
        print(f'Clip {c["id"]}: {duration:.3f}s validated', flush=True)
    order = ordered(clips)
    mixed_transfer = policy == 'keep_hlg' and len({clip_encode_color(c) for c in clips}) > 1
    report['concatenated'] = bool(order and concat_requested and not mixed_transfer)
    if order and concat_requested and not mixed_transfer:
        lines = ['ffconcat version 1.0']
        for c in order:
            r = selected[c['id']]
            quoted = pathlib.Path(r['intermediate']).as_posix().replace("'", "'\\''")
            lines += [f"file '{quoted}'", f'duration {r["exact_duration"]:.9f}']
        listing = work / 'concat.ffconcat'
        listing.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        dst = output / 'bouldering_compilation.mp4'
        run(['-loglevel', 'warning', '-n', '-f', 'concat', '-safe', '0', '-i', str(listing),
             '-map', '0:v:0', '-map', '0:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '128k',
             '-af', 'aresample=async=1:first_pts=0', '-movflags', '+faststart', '-video_track_timescale', '30000', str(dst)])
        expected = sum(r['exact_duration'] for r in selected.values())
        report['final'] = check(dst, expected)
        if report['final']['frames'] != sum(r['frames'] for r in selected.values()):
            raise ValueError('Final frame count mismatch.')
        report['order'] = [c['id'] for c in order]
        cap = cv2.VideoCapture(str(dst))
        offset = 0
        for c in order:
            r = selected[c['id']]
            single = cv2.VideoCapture(r['path'])
            for frame_i in [0, r['frames'] - 1]:
                single.set(cv2.CAP_PROP_POS_FRAMES, frame_i)
                ok, a = single.read()
                cap.set(cv2.CAP_PROP_POS_FRAMES, offset + frame_i)
                good, b = cap.read()
                if not ok or not good or float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()) >= 0.1:
                    raise ValueError('Compilation boundary mismatch.')
            single.release()
            offset += r['frames']
        cap.release()
        report['join_frames_verified'] = True
    else:
        if mixed_transfer and order and concat_requested:
            report['no_concat_reason'] = 'keep_hlg does not concatenate mixed HLG and SDR; each clip keeps its own transfer.'
        elif not concat_requested:
            report['no_concat_reason'] = 'Disabled by plan'
        else:
            report['no_concat_reason'] = 'At least one start-tape color unknown, unverified or outside permitted five colors.'
    archive = output / 'bouldering_clips.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED) as z:
        for r in report['clips']:
            z.write(r['path'], pathlib.Path(r['path']).name)
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(clips) or z.testzip() is not None:
            raise ValueError('ZIP validation failed.')
    report['zip'] = str(archive)
    report['source_hashes_unchanged'] = all(digest(p) == h for p, h in hashes.items())
    if not report['source_hashes_unchanged']:
        raise ValueError('Source changed during render. Do not claim sources unchanged.')
    report['visual_privacy_postcheck_required'] = any(c.get('masks') for c in clips)
    (output / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'output': str(output), 'concatenated': report['concatenated'],
            'final': report.get('final', {}).get('path'), 'zip': str(archive),
            'visual_privacy_postcheck_required': report['visual_privacy_postcheck_required'],
            'no_concat_reason': report.get('no_concat_reason')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('probe')
    a.add_argument('--input', required=True)
    a = sub.add_parser('sheet')
    a.add_argument('--input', required=True)
    a.add_argument('--times', required=True)
    a.add_argument('--output', required=True)
    a.add_argument('--width', type=int, default=270)
    a.add_argument('--crop')
    a.add_argument('--plan')
    a.add_argument('--clip')
    a = sub.add_parser('render')
    a.add_argument('--plan', required=True)
    a.add_argument('--output', required=True)
    a = sub.add_parser('check')
    a.add_argument('--input', required=True)
    a.add_argument('--expected', type=float)
    args = p.parse_args()
    if args.command == 'probe':
        result = probe(args.input)
    elif args.command == 'sheet':
        result = sheet(args)
    elif args.command == 'render':
        result = render(args)
    else:
        result = check(args.input, args.expected)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)

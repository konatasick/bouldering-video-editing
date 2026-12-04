#!/usr/bin/env python3
"""难度视频：只执行人工选定的线路、尝试、边界、全身框和路人脸轨迹。

--schema 查看计划字段；--plan 绝对计划路径 --output 不存在的绝对目录 --jobs 2。
固定 3 倍速、30fps，原片时间和原图坐标；不扫描素材、不联网、不自动审核。
镜头、顺序解码、PCM 拼接与技术验证复用已测试 renderer.py 的核心实现。
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import wave
import zipfile

import cv2
import numpy as np

try:
    from climbing_plan import prepare_plan
except ModuleNotFoundError as exc:
    if exc.name != 'climbing_plan':
        raise

    def prepare_plan(plan, style='difficulty'):
        raise RuntimeError('缺少 climbing_plan.py；不能绕过人工线路身份与尝试筛选。')


FPS = 30
SPEED = 3.0
SAMPLE_RATE = 48000
SAMPLES_PER_FRAME = SAMPLE_RATE // FPS
SCHEMA = {
    'schema_version': 1,
    'input_files': ['/absolute/user-selected/source.mp4'],
    'style': 'difficulty', 'highest_attempts_reviewed': True,
    'selection': [{'file': '/absolute/user-selected/source.mp4', 'midpoint_reviewed': True,
                   'person_present': True, 'clothing_evidence': '当前批次衣着与人工身份检查证据'}],
    'tie_decision_evidence': '',
    'speed': 3, 'output_fps': 30, 'color_policy': 'sdr_bt709',
    'hlg_filter': None, 'hlg_filter_reviewed': False, 'hlg_filter_evidence': '',
    'clips': [{
        'id': 'route_001_attempt_01', 'file': '/absolute/user-selected/source.mp4',
        'start': 0.0, 'end': 18.0, 'route_color': '紫色', 'route_color_verified': True,
        'route_id': 'route_001', 'route_verified': True, 'completion_ratio': 1.0,
        'completed': True, 'attempts_reviewed': True, 'tie_selected': False,
        'route_evidence': '当前线路实际起点手点与布局的人工证据',
        'boundaries_reviewed': True, 'privacy_reviewed': True, 'color_conversion_reviewed': True,
        'person_keys': [[0.0, 160, 640, 140, 230], [12.0, 180, 180, 120, 250],
                        [14.0, 180, 180, 120, 250], [18.0, 160, 640, 140, 230]],
        'top_time': 12.0, 'descent_time': 14.0,
        'masks': [{'start': 1.0, 'end': 2.0, 'view': 'side',
                   'visual_reviewed': True, 'face_visible_reviewed': True,
                   'visual_overlap_reviewed': False, 'visual_overlap_evidence': '',
                   'anchors': [[1.0, 20, 800, 32, 40], [2.0, 40, 800, 32, 40]]}],
    }],
    '说明': ['此结构仅说明接口；true 必须来自人工检查，不是可直接使用的已审核计划。',
             'input_files 是用户明确列出的绝对文件列表，禁止目录扫描。',
             'prepare_plan(plan, style="difficulty")["clips"] 提供筛选、去重和排序结果。',
             'completion_ratio 为 0～1；允许同文件不同独立线路窗口，id 必须唯一安全。',
             'person_keys 为含手脚余量的原图全身框，首尾覆盖 start/end，时间严格递增。',
             'start <= top_time <= descent_time < end；下降必须有足够帧退回全景。',
             '只遮人工确认的正侧脸；背头和最终镜头外的脸跳过；未知类别停止。',
             '几何框相交仅在 visual_overlap_reviewed=true 且有 evidence 时允许。',
             '每源必须 color_conversion_reviewed=true；PQ/未知色彩停止。',
             'HLG 必须显式 sdr_bt709、用户认可的 hlg_filter 字符串及审核证据；无默认色调映射。',
             '不实现尚未认可的 HDR 保留 HEVC10 方案；技术验证不等于人工验收。'],
}


def ffmpeg():
    executable = shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError('需要 PATH 中的 FFmpeg 或已安装的 imageio-ffmpeg。') from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def command(args):
    return [ffmpeg(), '-nostdin', '-hide_banner'] + [str(a) for a in args]


def run(args):
    proc = subprocess.run(command(args), capture_output=True, encoding='utf-8', errors='replace')
    if proc.returncode:
        raise RuntimeError(f'FFmpeg 退出 {proc.returncode}: {proc.stderr[-6000:]}')
    return proc


def sha256(path):
    result = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(data)
    return result.hexdigest()


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} 必须是有限数字。')
    return float(value)


def existing_file(value):
    if not isinstance(value, str) or any(c in value for c in '\n\r\x00'):
        raise ValueError('文件路径须为不含换行符或空字符的字符串。')
    path = pathlib.Path(value)
    if not path.is_absolute() or not path.is_file():
        raise ValueError(f'需要已存在的绝对文件路径: {value}')
    return path.resolve()


def new_output(value):
    path = pathlib.Path(value)
    if not path.is_absolute() or path.exists() or not path.parent.is_dir():
        raise ValueError('拒绝覆盖：输出必须是不存在的绝对目录，且父目录已存在。')
    if any(c in str(path) for c in '\n\r\x00'):
        raise ValueError('输出路径不能包含换行符或空字符。')
    return path.resolve()


def probe(path):
    path = existing_file(str(path))
    proc = subprocess.run(command(['-i', path]), capture_output=True,
                          encoding='utf-8', errors='replace')
    text = proc.stderr
    lines = [line.strip() for line in text.splitlines() if 'Stream #' in line and 'Video:' in line]
    if len(lines) != 1:
        raise ValueError(f'需要且只能有一个主视频流: {path}')
    video = lines[0]
    duration = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)', text)
    if not duration:
        raise ValueError(f'无法读取容器时长: {path}')
    seconds = int(duration[1]) * 3600 + int(duration[2]) * 60 + float(duration[3])
    rotation = re.search(r'rotation of ([\-\d.]+)', text)
    if rotation and abs(float(rotation[1])) % 360 > 0.01:
        raise ValueError('旋转元数据尚未规范化，不能猜测人物坐标映射。')
    sar = re.search(r'SAR (\d+):(\d+)', video)
    if sar and sar[1] != sar[2]:
        raise ValueError('非方形像素源不能在保持尺寸的同时无拉伸规范化。')
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'OpenCV 无法读取视频规格: {path}')
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if min(size) <= 0 or any(x % 2 for x in size) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('无效规格或奇数尺寸；不允许静默改变原片尺寸。')
    if 'smpte2084' in video:
        color = 'pq'
    elif 'arib-std-b67' in video:
        color = 'hlg'
    elif re.search(r'(?:\(|,\s*)bt709(?:/bt709/bt709)?(?:,|\))', video):
        color = 'sdr'
    else:
        color = 'unknown'
    color_range = 'limited' if re.search(r'\(tv[,)]', video) else (
        'full' if re.search(r'\(pc[,)]', video) else None)
    return {'path': str(path), 'duration': seconds, 'size': size, 'fps': fps,
            'frames_metadata': frames, 'has_audio': 'Audio:' in text,
            'color_mode': color, 'color_range': color_range, 'video_stream': video,
            'audio_streams': [line.strip() for line in text.splitlines() if 'Audio:' in line]}


def validate_keys(rows, label, start, end, size):
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError(f'{label} 至少需要两个原片时间锚点。')
    previous = -math.inf
    for row in rows:
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError(f'{label} 每项须为 [time,x,y,w,h]。')
        t, x, y, w, h = [finite(value, label) for value in row]
        if t <= previous or t < 0 or min(w, h) <= 0:
            raise ValueError(f'{label} 需要非负严格递增时间及正尺寸。')
        if x < 0 or y < 0 or x + w > size[0] + 0.01 or y + h > size[1] + 0.01:
            raise ValueError(f'{label} 框超出原图；不能承诺保留未拍到的手脚。')
        previous = t
    if rows[0][0] > start or rows[-1][0] < end:
        raise ValueError(f'{label} 锚点须覆盖整个对应区间。')


def interpolate(rows, time):
    keys = np.asarray(rows, dtype=np.float64)
    return np.array([np.interp(time, keys[:, 0], keys[:, column]) for column in range(1, 5)])


def frame_count(clip):
    # 输出时间栅格包含且仅包含源 start + j*0.1 < end 的采样点。
    return int(math.ceil((clip['end'] - clip['start']) * FPS / SPEED - 1e-9))


def validate_hlg_filter(plan):
    value = plan.get('hlg_filter')
    if (plan.get('hlg_filter_reviewed') is not True or
            not isinstance(plan.get('hlg_filter_evidence'), str) or not plan['hlg_filter_evidence'].strip()):
        raise ValueError('HLG 滤镜必须已有用户样片认可，填写 hlg_filter_reviewed 和 hlg_filter_evidence。')
    if not isinstance(value, str) or not 1 <= len(value) <= 4096:
        raise ValueError('hlg_filter 必须是显式的 1～4096 字符滤镜字符串；没有默认值。')
    # 限制为本地色彩滤镜与数值参数，禁止 movie、脚本文件、图标签或外部输入。
    if not re.fullmatch(r'[A-Za-z0-9_=:.+/,\-]+', value):
        raise ValueError('hlg_filter 包含不允许的字符；仅支持无外部输入的色彩滤镜链。')
    parts = value.split(',')
    names = [part.split('=', 1)[0] for part in parts]
    if names != ['zscale', 'format', 'zscale', 'tonemap', 'zscale', 'format']:
        raise ValueError('hlg_filter 须为已验证的线性化→浮点→色域→色调映射→SDR→像素格式六段链，不读取外部素材。')
    options = []
    for part in parts:
        if '=' not in part:
            raise ValueError('hlg_filter 每个阶段必须有显式参数。')
        name, argument = part.split('=', 1)
        if name == 'format':
            options.append({'format': argument})
            continue
        current = {}
        for item in argument.split(':'):
            if '=' not in item:
                raise ValueError('hlg_filter 只接受显式 key=value 色彩参数。')
            key, content = item.split('=', 1)
            if key in current or not content or '=' in content:
                raise ValueError('hlg_filter 参数不得重复、为空或含嵌套赋值。')
            current[key] = content
        options.append(current)
    required = [(0, {'pin': 'bt2020', 'tin': 'arib-std-b67', 'min': 'bt2020nc', 't': 'linear'}),
                (1, {'format': 'gbrpf32le'}), (2, {'p': 'bt709'}),
                (4, {'t': 'bt709', 'm': 'bt709'}), (5, {'format': 'yuv420p'})]
    if any(options[index].get(key) != content for index, pairs in required for key, content in pairs.items()):
        raise ValueError('HLG 链须真实线性化、转色域和色调映射后输出 BT.709，不能仅改标签或末尾转回 HDR。')
    if (options[0].get('rin') not in ('limited', 'full') or
            options[4].get('r') not in ('limited', 'tv') or not options[3].get('tonemap') or
            options[3]['tonemap'] == 'none'):
        raise ValueError('HLG 链必须明确输入范围、有效色调映射以及 limited SDR 输出范围。')
    if (options[2].get('t', 'linear') != 'linear' or options[2].get('tin', 'linear') != 'linear' or
            options[2].get('m', 'gbr') != 'gbr' or options[2].get('min', 'gbr') != 'gbr' or
            options[4].get('p', 'bt709') != 'bt709' or options[4].get('tin', 'linear') != 'linear'):
        raise ValueError('用户链的中间工作空间必须保持线性 RGB、最终色域必须是 BT.709。')
    return value


def validate_plan(plan, prepared=None):
    if not isinstance(plan, dict) or plan.get('schema_version', 1) != 1:
        raise ValueError('计划必须是 schema_version=1 的 JSON 对象。')
    for name, expected in [('speed', 3), ('output_fps', 30)]:
        if name in plan and (type(plan[name]) not in (int, float) or plan[name] != expected):
            raise ValueError(f'{name} 固定为 {expected}。')
    if plan.get('color_policy') != 'sdr_bt709':
        raise ValueError('必须显式 color_policy="sdr_bt709"；尚未认可的 HDR 保留方案不实现。')
    inputs = plan.get('input_files')
    if not isinstance(inputs, list) or not inputs:
        raise ValueError('需要用户明确的非空 input_files 绝对文件列表。')
    allowed = {existing_file(value) for value in inputs}
    selection = prepare_plan(copy.deepcopy(plan), 'difficulty') if prepared is None else prepared
    clips = copy.deepcopy(selection['clips'])
    if not isinstance(clips, list) or not clips:
        raise ValueError('人工筛选结果需包含非空 clips。')
    seen, infos = set(), {}
    hlg_filter = None
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValueError('每个 clip 必须是对象。')
        identity = clip.get('id')
        if not isinstance(identity, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', identity) or identity in seen:
            raise ValueError('clip.id 必须唯一，且为 1～100 位 ASCII 字母、数字、下划线或连字符。')
        seen.add(identity)
        path = existing_file(clip.get('file'))
        if path not in allowed:
            raise ValueError(f'源文件不在用户明确的 input_files 中: {path}')
        for review in ('boundaries_reviewed', 'privacy_reviewed', 'color_conversion_reviewed'):
            if clip.get(review) is not True:
                raise ValueError(f'{identity}.{review} 必须由人工检查后填写 true。')
        key = str(path)
        if key not in infos:
            infos[key] = probe(path)
        info = infos[key]
        start, end = finite(clip.get('start'), 'start'), finite(clip.get('end'), 'end')
        top, descent = finite(clip.get('top_time'), 'top_time'), finite(clip.get('descent_time'), 'descent_time')
        if not 0 <= start <= top <= descent < end or end > info['duration'] + 0.02:
            raise ValueError(f'区间须满足 0<=start<=top_time<=descent_time<end<=片长: {identity}')
        last = start + (frame_count(clip) - 1) * SPEED / FPS
        if frame_count(clip) < 3 or descent > last - SPEED / FPS + 1e-8:
            raise ValueError('下降区间未覆盖足够输出帧，不能渐进退回全景。')
        if type(clip.get('completed')) is not bool:
            raise ValueError('completed 必须由提供者填写为布尔值。')
        ratio = finite(clip.get('completion_ratio'), 'completion_ratio')
        if not 0 <= ratio <= 1:
            raise ValueError('completion_ratio 必须为 0～1。')
        if info['color_mode'] not in ('hlg', 'sdr'):
            raise ValueError(f'拒绝未知/PQ 色彩源；不得用 source_color 强行改标签: {path.name}')
        if info['color_mode'] == 'hlg':
            if 'bt2020nc/bt2020/arib-std-b67' not in info['video_stream'] or info['color_range'] is None:
                raise ValueError('HLG 需要明确的 BT.2020 色度、矩阵及范围元数据。')
            if hlg_filter is None:
                hlg_filter = validate_hlg_filter(plan)
            expected_range = 'limited' if info['color_range'] == 'limited' else 'full'
            if f'rin={expected_range}' not in hlg_filter:
                raise ValueError('HLG 显式滤镜输入范围与此源元数据不同，不能默改用户认可的链。')
            clip['_hlg_filter'] = hlg_filter
        validate_keys(clip.get('person_keys'), f'{identity}.person_keys', start, end, info['size'])
        masks = clip.get('masks', [])
        if not isinstance(masks, list):
            raise ValueError('masks 必须是轨迹对象列表。')
        for index, mask in enumerate(masks):
            if not isinstance(mask, dict) or mask.get('visual_reviewed') is not True:
                raise ValueError('每个 mask 必须是人工 visual_reviewed=true 的轨迹对象。')
            view = mask.get('view')
            if view not in ('front', 'side', 'front_or_side', 'back', 'back_of_head'):
                raise ValueError('mask.view 须人工分类；不能自动判断正侧脸或背头。')
            if view not in ('back', 'back_of_head') and mask.get('face_visible_reviewed') is not True:
                raise ValueError('仅遮人工确认正脸/侧脸可见的轨迹。')
            a, b = finite(mask.get('start'), 'mask.start'), finite(mask.get('end'), 'mask.end')
            if not start <= a < b <= end:
                raise ValueError('mask 区间必须包含在选定剪辑区间内。')
            validate_keys(mask.get('anchors'), f'masks[{index}].anchors', a, b, info['size'])
        clip['file'] = key
    if len({tuple(info['size']) for info in infos.values()}) != 1:
        raise ValueError('合集要求原尺寸一致；拒绝拉伸或静默改变单段尺寸。')
    if hlg_filter is not None:
        filters = run(['-filters']).stdout
        for name in ('zscale', 'tonemap'):
            if not re.search(rf'\s{re.escape(name)}\s', filters):
                raise ValueError(f'缺少真实 HDR 转换滤镜 {name}。')
    return clips, infos


def smoothstep(value):
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


class Camera:
    def __init__(self, clip, size):
        self.clip = clip
        self.width, self.height = size
        self.aspect = self.width / self.height
        self.center = np.array([self.width / 2, self.height / 2], dtype=float)
        self.zoom_height = float(self.height)
        self.descent_height = None
        last = clip['start'] + (frame_count(clip) - 1) * SPEED / FPS
        self.full_time = min(last, clip['end'] - min(1.0, (clip['end'] - clip['descent_time']) * 0.25))
        self.minimum_ratio = 1.0
        self.full_body_contained = True
        self.previous_time = None
        self.previous_height = float(self.height)
        self.max_center_step = 0.0

    def frame(self, source_time):
        x, y, w, h = interpolate(self.clip['person_keys'], source_time)
        margin = max(6.0, h * 0.12)
        left, top = max(0.0, x - margin), max(0.0, y - margin)
        right, bottom = min(self.width, x + w + margin), min(self.height, y + h + margin)
        needed = max(bottom - top, (right - left) / self.aspect)
        target = min(float(self.height), max(needed, h * 2.6))
        dt = SPEED / FPS if self.previous_time is None else source_time - self.previous_time
        self.zoom_height += (target - self.zoom_height) * (1.0 - math.exp(-dt / 0.6))
        elapsed = source_time - self.clip['start']
        ramp = smoothstep(elapsed / 10.0)
        crop_height = self.height * (1.0 - ramp) + self.zoom_height * ramp
        descending = source_time >= self.clip['descent_time']
        if descending:
            if self.descent_height is None:
                self.descent_height = self.previous_height
            progress = smoothstep((source_time - self.clip['descent_time']) /
                                  (self.full_time - self.clip['descent_time']))
            crop_height = self.descent_height + (self.height - self.descent_height) * progress
        crop_height = min(float(self.height), max(needed, crop_height))
        if elapsed >= 10.0 - 1e-8 and not descending:
            if needed > h * 4.0 + 0.01:
                raise ValueError('人物框过宽：原宽高比、全身余量与至少1/4高度不能同时满足。')
            crop_height = min(crop_height, h * 4.0)
            self.minimum_ratio = min(self.minimum_ratio, h / crop_height)
        crop_width = crop_height * self.aspect
        old_center = self.center.copy()
        desired_center = np.array([x + w / 2, y + h / 2])
        self.center += (desired_center - self.center) * (1.0 - math.exp(-dt / 0.65))
        low_x, high_x = max(crop_width / 2, right - crop_width / 2), min(self.width - crop_width / 2, left + crop_width / 2)
        low_y, high_y = max(crop_height / 2, bottom - crop_height / 2), min(self.height - crop_height / 2, top + crop_height / 2)
        if low_x > high_x + 0.01 or low_y > high_y + 0.01:
            raise ValueError('全身框无法装入当前保持宽高比的裁切窗口。')
        self.center[0] = np.clip(self.center[0], low_x, max(low_x, high_x))
        self.center[1] = np.clip(self.center[1], low_y, max(low_y, high_y))
        self.max_center_step = max(self.max_center_step, float(np.linalg.norm(self.center - old_center)))
        crop_left, crop_top = float(self.center[0] - crop_width / 2), float(self.center[1] - crop_height / 2)
        if not (crop_left <= x + 0.02 and crop_top <= y + 0.02 and
                crop_left + crop_width >= x + w - 0.02 and crop_top + crop_height >= y + h - 0.02):
            self.full_body_contained = False
            raise ValueError('裁切窗口未完整包含输入全身框。')
        self.previous_time, self.previous_height = source_time, crop_height
        return [crop_left, crop_top, crop_width, float(crop_height)], [float(v) for v in (x, y, w, h)]


def crop_frame(frame, rect):
    left, top, width, height = rect
    if abs(height - frame.shape[0]) < 1e-7:
        return frame
    # 两轴相同缩放系数，不使用独立整数裁切宽高造成拉伸。
    scale = height / frame.shape[0]
    matrix = np.array([[scale, 0.0, left], [0.0, scale, top]], dtype=np.float64)
    return cv2.warpAffine(frame, matrix, (frame.shape[1], frame.shape[0]),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def sticker_rect(box, size):
    x, y, w, h = box
    px, py = max(4.0, w * 0.20), max(4.0, h * 0.20)
    return (max(0, int(math.floor(x - px))), max(0, int(math.floor(y - py))),
            min(size[0] - 1, int(math.ceil(x + w + px))), min(size[1] - 1, int(math.ceil(y + h + py))))


def intersects(rect, body):
    x, y, w, h = body
    return rect[0] < x + w and rect[2] > x and rect[1] < y + h and rect[3] > y


def mask_frame(frame, clip, source_time, body, viewport=None):
    count = 0
    for track in clip.get('masks', []):
        if not track['start'] <= source_time <= track['end'] or track.get('view') in ('back', 'back_of_head'):
            continue
        if (track.get('view') not in ('front', 'side', 'front_or_side') or
                track.get('visual_reviewed') is not True or track.get('face_visible_reviewed') is not True):
            raise ValueError('不能遮未人工审核的正脸/侧脸轨迹。')
        box = interpolate(track['anchors'], source_time)
        rect = sticker_rect(box, (frame.shape[1], frame.shape[0]))
        if viewport is not None:
            vx, vy, vw, vh = viewport
            # 最终视窗边缘保留插值核的三像素安全余量。
            if not intersects([box[0], box[1], box[0] + box[2], box[1] + box[3]],
                              [vx - 3, vy - 3, vw + 6, vh + 6]):
                continue
        if intersects(rect, body):
            evidence = track.get('visual_overlap_evidence')
            if (track.get('visual_overlap_reviewed') is not True or
                    not isinstance(evidence, str) or not evidence.strip()):
                raise ValueError(f'原片 {source_time:.3f}s 遮挡余量与主角框相交，需人工 visual_overlap_reviewed 与 evidence。')
        x1, y1, x2, y2 = rect
        cv2.rectangle(frame, (x1, y1), (x2, y2), (215, 106, 36), -1, cv2.LINE_8)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        radius = min(x2 - x1, y2 - y1) * 0.33
        points = []
        for index in range(10):
            angle = -math.pi / 2 + index * math.pi / 5
            r = radius if index % 2 == 0 else radius * 0.45
            points.append([round(cx + math.cos(angle) * r), round(cy + math.sin(angle) * r)])
        cv2.fillPoly(frame, [np.asarray(points, dtype=np.int32)], (255, 255, 255), cv2.LINE_8)
        count += 1
    return count


def encode_options():
    return ['-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-threads', '2',
            '-pix_fmt', 'yuv420p', '-bf', '0', '-g', '60', '-keyint_min', '1', '-sc_threshold', '0',
            '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709',
            '-color_range', 'tv', '-map_metadata', '-1']


def prepare_audio(clip, info, destination, count):
    samples = count * SAMPLES_PER_FRAME
    args = ['-loglevel', 'error', '-n']
    if info['has_audio']:
        args += ['-ss', f'{clip["start"]:.9f}', '-t', f'{clip["end"] - clip["start"]:.9f}',
                 '-i', info['path'], '-map', '0:a:0', '-vn',
                 '-af', f'asetpts=PTS-STARTPTS,atempo=1.5,atempo=2,aresample={SAMPLE_RATE},'
                        f'apad=whole_len={samples},atrim=end_sample={samples},asetpts=PTS-STARTPTS']
    else:
        args += ['-f', 'lavfi', '-i', f'anullsrc=r={SAMPLE_RATE}:cl=stereo',
                 '-af', f'atrim=end_sample={samples},asetpts=PTS-STARTPTS']
    run(args + ['-c:a', 'pcm_s16le', '-ar', str(SAMPLE_RATE), '-ac', '2', destination])
    with wave.open(str(destination), 'rb') as stream:
        if stream.getnframes() != samples or stream.getframerate() != SAMPLE_RATE or stream.getnchannels() != 2:
            raise RuntimeError('PCM 音轨样本数不匹配。')
    return samples


def read_exact(stream, count):
    chunks, remaining = [], count
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def terminate(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def render_video(clip, info, audio, destination, work, stem, count):
    duration = count / FPS
    width, height = info['size']
    color = clip['_hlg_filter'] + ',' if info['color_mode'] == 'hlg' else ''
    vf = color + 'setpts=(PTS-STARTPTS)/3,tpad=stop_mode=clone:stop_duration=0.3,' \
        'fps=fps=30:start_time=0:round=near,setsar=1,scale=in_color_matrix=bt709:out_range=full,format=bgr24'
    decode_args = ['-loglevel', 'error', '-xerror', '-threads', '2', '-ss', f'{clip["start"]:.9f}',
                   '-t', f'{clip["end"] - clip["start"]:.9f}', '-i', info['path'], '-an', '-vf', vf,
                   '-filter_threads', '1', '-frames:v', str(count), '-fps_mode', 'passthrough',
                   '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1']
    key_times = sorted({0.0, (clip['top_time'] - clip['start']) / SPEED,
                        (clip['descent_time'] - clip['start']) / SPEED})
    encode_args = ['-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                   '-s:v', f'{width}x{height}', '-r', str(FPS), '-i', 'pipe:0', '-i', audio,
                   '-map', '0:v:0', '-map', '1:a:0', '-t', f'{duration:.9f}']
    encode_args += encode_options() + ['-force_key_frames', ','.join(f'{t:.9f}' for t in key_times),
                                      '-vf', 'scale=in_range=full:out_range=limited:out_color_matrix=bt709,'
                                             'format=yuv420p,setparams=range=limited:color_primaries=bt709:'
                                             'color_trc=bt709:colorspace=bt709,setsar=1',
                                      '-filter_threads', '1', '-c:a', 'pcm_s16le', destination]
    decoder = encoder = None
    camera = Camera(clip, info['size'])
    marked_frames, keyframes, crops = 0, [], []
    requested = {'start': clip['start'], 'zoom_10_original_seconds': clip['start'] + 10.0,
                 'top': clip['top_time'], 'descent': clip['descent_time'], 'full_view_before_end': camera.full_time,
                 'last': clip['start'] + (count - 1) * SPEED / FPS}
    key_indices = {}
    for label, time in requested.items():
        if clip['start'] <= time < clip['end']:
            index = max(0, min(count - 1, round((time - clip['start']) * FPS / SPEED)))
            key_indices.setdefault(index, []).append(label)
    decode_log, encode_log = work / (stem + '_decode.log'), work / (stem + '_encode.log')
    with decode_log.open('xb') as derr, encode_log.open('xb') as eerr:
        try:
            decoder = subprocess.Popen(command(decode_args), stdout=subprocess.PIPE, stderr=derr)
            encoder = subprocess.Popen(command(encode_args), stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=eerr)
            last_decoded_raw = None
            for index in range(count):
                raw = read_exact(decoder.stdout, width * height * 3)
                if len(raw) != width * height * 3:
                    # 容器时长可能向上舍入，只容许干净退出后的最后一个空采样。
                    if index == count - 1 and not raw and last_decoded_raw is not None and decoder.wait() == 0:
                        raw = last_decoded_raw
                    else:
                        raise RuntimeError(f'顺序解码提前终止: {index}/{count}，查看 {decode_log}')
                last_decoded_raw = raw
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
                source_time = clip['start'] + index * SPEED / FPS
                rect, body = camera.frame(source_time)
                marked = mask_frame(frame, clip, source_time, body, viewport=rect)
                marked_frames += bool(marked)
                frame = crop_frame(frame, rect)
                encoder.stdin.write(frame.tobytes())
                crops.append([index, source_time, *rect, body[3] / rect[3], marked])
                if index in key_indices:
                    preview = work / f'{stem}_{index:06d}.png'
                    ok, image = cv2.imencode('.png', frame)
                    if not ok:
                        raise RuntimeError('无法生成关键帧预览。')
                    preview.write_bytes(image.tobytes())
                    keyframes.append({'labels': key_indices[index], 'frame': index, 'source_time': source_time,
                                      'output_time': index / FPS, 'crop_xywh': rect,
                                      'person_box_xywh': body, 'preview': str(preview)})
            encoder.stdin.close()
            encoder.stdin = None
            extra = decoder.stdout.read(1)
            decoder.stdout.close()
            if extra or decoder.wait() or encoder.wait():
                raise RuntimeError(f'渲染进程失败，查看 {decode_log} 与 {encode_log}')
        except BaseException:
            terminate(decoder)
            terminate(encoder)
            raise
        finally:
            if decoder and decoder.stdout and not decoder.stdout.closed:
                decoder.stdout.close()
            if encoder and encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
    errors = {'decoder': decode_log.read_text(encoding='utf-8', errors='replace').strip(),
              'encoder': encode_log.read_text(encoding='utf-8', errors='replace').strip()}
    if any(errors.values()):
        raise RuntimeError(f'FFmpeg 报告渲染错误: {errors}')
    audit = work / (stem + '_camera.json')
    write_report(audit, {'columns': ['frame', 'source_time', 'crop_x', 'crop_y', 'crop_w', 'crop_h',
                                     'person_height_fraction', 'active_masks'], 'frames': crops})
    return {'frames_written': count, 'masked_frames': marked_frames, 'keyframes': keyframes,
            'camera_audit': str(audit), 'full_body_boxes_contained': camera.full_body_contained,
            'min_person_fraction_after_10s_before_descent': camera.minimum_ratio if
            clip['descent_time'] > clip['start'] + 10 else None, 'full_view_source_time': camera.full_time,
            'max_center_step_original_pixels': camera.max_center_step, 'render_errors': errors,
            'tone_mapped': info['color_mode'] == 'hlg', 'hlg_filter_as_supplied': clip.get('_hlg_filter')}


def export_single(source, destination, duration):
    run(['-loglevel', 'error', '-n', '-i', source, '-map', '0:v:0', '-map', '0:a:0',
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-ar', str(SAMPLE_RATE), '-ac', '2',
         '-t', f'{duration:.9f}', '-movflags', '+faststart', '-video_track_timescale', '30000',
         '-map_metadata', '-1', destination])


def audio_statistics(path):
    args = ['-loglevel', 'error', '-xerror', '-i', path, '-map', '0:a:0', '-vn',
            '-ac', '2', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1']
    peak, squares, values = 0.0, 0.0, 0
    with pathlib.Path(path).with_suffix('.audio_decode.log').open('xb') as log:
        proc = subprocess.Popen(command(args), stdout=subprocess.PIPE, stderr=log)
        try:
            while True:
                data = read_exact(proc.stdout, 65536)
                if not data:
                    break
                if len(data) % 8:
                    raise RuntimeError('浮点双声道音频输出未按样本对齐。')
                block = np.frombuffer(data, dtype='<f4').astype(np.float64)
                if not np.isfinite(block).all():
                    raise RuntimeError('音频包含无效浮点样本。')
                peak = max(peak, float(np.max(np.abs(block))))
                squares += float(np.dot(block, block))
                values += block.size
            if proc.wait():
                raise RuntimeError('全量音频解码失败。')
        except BaseException:
            terminate(proc)
            raise
        finally:
            proc.stdout.close()
    errors = pathlib.Path(path).with_suffix('.audio_decode.log').read_text(encoding='utf-8', errors='replace').strip()
    if errors:
        raise RuntimeError(f'全量音频解码错误: {errors}')
    rms = math.sqrt(squares / values) if values else 0.0
    return {'peak_linear': peak, 'peak_dbfs': 20 * math.log10(peak) if peak else None,
            'rms_dbfs': 20 * math.log10(rms) if rms else None,
            'decoded_sample_frames': values // 2, 'decoded_duration': values / (2 * SAMPLE_RATE),
            'is_digital_silence': peak == 0.0, 'decode_errors': errors}


def validate_output(path, expected_frames, expected_size, audio_expected=True):
    info = probe(path)
    result = run(['-loglevel', 'error', '-xerror', '-nostats', '-progress', 'pipe:1',
                  '-i', path, '-map', '0:v:0', '-map', '0:a:0', '-f', 'null', '-'])
    measured = re.findall(r'^frame=(\d+)\s*$', result.stdout, re.MULTILINE)
    decoded_frames = int(measured[-1]) if measured else None
    if result.stderr.strip() or decoded_frames != expected_frames:
        raise RuntimeError(f'全量音画解码错误或帧数不匹配: {path}, {decoded_frames}/{expected_frames}, {result.stderr}')
    if (info['size'] != expected_size or not info['has_audio'] or info['color_mode'] != 'sdr' or
            abs(info['fps'] - FPS) > 0.01):
        raise RuntimeError('输出尺寸、帧率、音轨或 SDR 元数据不匹配。')
    duration = expected_frames / FPS
    if abs(info['duration'] - duration) > 0.06:
        raise RuntimeError(f'实测容器时长偏差过大: {info["duration"]}/{duration}')
    audio = audio_statistics(path)
    if abs(audio['decoded_duration'] - duration) > 2048 / SAMPLE_RATE:
        raise RuntimeError('音频实测长度与视频超出 AAC 单次填充容差。')
    if audio_expected and audio['is_digital_silence']:
        audio['warning'] = '音轨存在但为数字静音，请核对原片是否确实无声。'
    return {'path': str(path), 'expected_duration': duration, 'measured_container_duration': info['duration'],
            'measured_video_duration_from_frames': decoded_frames / FPS,
            'expected_frames': expected_frames, 'measured_decoded_frames': decoded_frames,
            'size': info['size'], 'fps_metadata': info['fps'], 'has_audio': info['has_audio'],
            'color_mode': info['color_mode'], 'full_av_decode_errors': result.stderr.strip(),
            'full_av_decode_ok': True, 'audio': audio, 'sha256': sha256(path)}


def encoded_keyframe_times(path):
    result = run(['-loglevel', 'info', '-skip_frame', 'nokey', '-i', path, '-map', '0:v:0', '-an',
                  '-vf', 'showinfo', '-fps_mode', 'passthrough', '-f', 'null', '-'])
    return [float(value) for value in re.findall(r'\bpts_time:([\d.e+\-]+)', result.stderr)]


def render_clip(clip, info, output, work, index):
    count = frame_count(clip)
    percent = f'{clip["completion_ratio"] * 100:.2f}'.rstrip('0').rstrip('.').replace('.', 'p')
    stem = f'{index:02d}_{percent}pct_{clip["id"]}'
    wav, mkv = work / (stem + '.wav'), work / (stem + '.mkv')
    destination = output / 'clips' / (stem + '.mp4')
    samples = prepare_audio(clip, info, wav, count)
    camera = render_video(clip, info, wav, mkv, work, stem, count)
    export_single(mkv, destination, count / FPS)
    checked = validate_output(destination, count, info['size'], info['has_audio'])
    key_times = encoded_keyframe_times(destination)
    top_output_time = (clip['top_time'] - clip['start']) / SPEED
    if not key_times or min(abs(time - top_output_time) for time in key_times) > 1 / FPS + 1e-6:
        raise RuntimeError('最高点附近未找到要求的编码关键帧。')
    checked['encoded_keyframe_output_times'] = key_times
    checked['top_keyframe_verified_within_one_output_frame'] = True
    print(f'独立片段验证完成 {stem}: {count} 帧，{count / FPS:.3f}s', flush=True)
    reviews = {key: value for key, value in clip.items() if 'review' in key or 'verified' in key}
    return {**checked, **camera, 'index': index, 'id': clip['id'], 'file': clip['file'],
            'start': clip['start'], 'end': clip['end'], 'completed_as_supplied': clip['completed'],
            'completion_ratio_as_supplied': clip['completion_ratio'], 'route_id_as_supplied': clip.get('route_id'),
            'top_source_time': clip['top_time'], 'descent_source_time': clip['descent_time'],
            'unquantized_duration': (clip['end'] - clip['start']) / SPEED,
            'duration_quantization_seconds': count / FPS - (clip['end'] - clip['start']) / SPEED,
            'pcm_sample_frames': samples, 'intermediate_mkv': str(mkv), 'pcm_wav': str(wav),
            'original_audio_present': info['has_audio'], 'silence_added_for_missing_audio': not info['has_audio'],
            'human_reviews_as_supplied_not_confirmed_by_program': reviews,
            'mask_reviews_as_supplied': clip.get('masks', []), 'source_specs': info,
            'visual_confirmation': 'pending_manual_review'}


def concat_list(path, entries):
    lines = ['ffconcat version 1.0']
    for file, duration in entries:
        escaped = pathlib.Path(file).as_posix().replace("'", "'\\''")
        lines.extend([f"file '{escaped}'", f'duration {duration:.12f}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def boundary_check(compilation, clips):
    final, results, offset = cv2.VideoCapture(str(compilation)), [], 0
    try:
        for clip in clips:
            single = cv2.VideoCapture(clip['path'])
            try:
                for index in [0, clip['measured_decoded_frames'] - 1]:
                    single.set(cv2.CAP_PROP_POS_FRAMES, index)
                    final.set(cv2.CAP_PROP_POS_FRAMES, offset + index)
                    ok_a, a = single.read()
                    ok_b, b = final.read()
                    if not ok_a or not ok_b:
                        raise RuntimeError('拼接边界帧无法读取。')
                    difference = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())
                    if difference > 0.1:
                        raise RuntimeError(f'拼接次序或边界图像不一致: {clip["index"]}, {index}, {difference}')
                    results.append({'clip_index': clip['index'], 'local_frame': index,
                                    'compilation_frame': offset + index, 'mean_abs_difference': difference})
            finally:
                single.release()
            offset += clip['measured_decoded_frames']
    finally:
        final.release()
    return results


def compile_clips(results, output, work, size):
    video_list, audio_list = work / 'video.ffconcat', work / 'audio.ffconcat'
    concat_list(video_list, [(r['intermediate_mkv'], r['expected_duration']) for r in results])
    concat_list(audio_list, [(r['pcm_wav'], r['pcm_sample_frames'] / SAMPLE_RATE) for r in results])
    destination = output / 'difficulty_compilation.mp4'
    count = sum(r['expected_frames'] for r in results)
    # 视频复制拼接，PCM 按样本拼接后只编码一次 AAC。
    run(['-loglevel', 'error', '-n', '-f', 'concat', '-safe', '0', '-i', video_list,
         '-f', 'concat', '-safe', '0', '-i', audio_list, '-map', '0:v:0', '-map', '1:a:0',
         '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-ar', str(SAMPLE_RATE), '-ac', '2',
         '-af', f'atrim=end_sample={count * SAMPLES_PER_FRAME},asetpts=PTS-STARTPTS',
         '-t', f'{count / FPS:.12f}', '-movflags', '+faststart', '-video_track_timescale', '30000',
         '-map_metadata', '-1', destination])
    checked = validate_output(destination, count, size, any(r['original_audio_present'] for r in results))
    checked['boundary_frame_comparisons'] = boundary_check(destination, results)
    checked['aac_encodes_in_compilation_audio_path'] = 1
    checked['pcm_total_sample_frames'] = count * SAMPLES_PER_FRAME
    checked['clip_timeline'] = []
    offset = 0
    for result in results:
        checked['clip_timeline'].append({'index': result['index'], 'id': result['id'], 'file': result['file'],
                                         'start_frame': offset, 'end_frame_exclusive': offset + result['expected_frames'],
                                         'start_time': offset / FPS, 'end_time': (offset + result['expected_frames']) / FPS})
        offset += result['expected_frames']
    return checked


def write_report(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def render(plan, output_value, jobs=2):
    if type(jobs) is not int or not 1 <= jobs <= 2:
        raise ValueError('jobs 只能为 1 或 2，避免无界并发。')
    output = new_output(output_value)
    prepared = prepare_plan(copy.deepcopy(plan), 'difficulty')
    clips, infos = validate_plan(plan, prepared)
    before = {path: sha256(path) for path in infos}
    output.mkdir()
    work = output / 'analysis'
    work.mkdir()
    (output / 'clips').mkdir()
    report_path = output / 'validation.json'
    report = {'schema_version': 1, 'status': 'rendering',
              'selection_report_as_supplied': {key: value for key, value in prepared.items() if key != 'clips'},
              'order': [{'index': index, 'id': c['id'], 'file': c['file'], 'completed': c['completed'],
                         'completion_ratio': c['completion_ratio']} for index, c in enumerate(clips, 1)],
              'rules': {'speed': SPEED, 'fps': FPS, 'audio_filter': 'atempo=1.5,atempo=2',
                        'sort': 'climbing_plan 人工选片后顺序', 'camera_zoom_ramp_original_seconds': 10,
                        'source_time_mapping': 'source_time = start + output_frame / 30 * 3',
                        'aspect_and_size_preserved': True, 'mask_style': '完全不透明蓝底白星',
                        'color_policy': plan['color_policy'], 'hlg_filter_as_supplied': plan.get('hlg_filter')},
              'limitations': ['身份、完成度、边界和路人轨迹不由程序重新判断，人工审核只记录。',
                              '全身余量和不遮主角依据人工框；稀疏或错误锚点仍须人工发现。',
                              'VFR 取样和片尾不足一个输出帧的向上量化不可当作源帧完全复刻。',
                              'atempo 保音高，但环境声可能有时间伸缩伪影；无配乐或自动增益。',
                              'HLG 仅执行用户明确认可的 SDR 链，色彩效果仍需核对最终编码。',
                              '下降退回全景期间有意解除至少1/4人物高度要求。',
                              '技术全量解码和 PCM 对齐不等于人工音画同步、隐私或动作验收。'],
              'source_hashes_before': before, 'clips': [], 'errors': [],
              'manual_acceptance': {'status': 'pending', 'identity': None, 'boundaries': None,
                                    'full_hands_feet': None, 'privacy': None, 'color': None, 'av_sync': None}}
    write_report(report_path, report)
    write_report(work / 'plan_as_supplied.json', plan)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = [executor.submit(render_clip, clip, infos[clip['file']], output, work, index)
                       for index, clip in enumerate(clips, 1)]
            for future in concurrent.futures.as_completed(futures):
                report['clips'].append(future.result())
                report['clips'].sort(key=lambda row: row['index'])
                write_report(report_path, report)
        report['compilation'] = compile_clips(report['clips'], output, work, next(iter(infos.values()))['size'])
        archive = output / 'difficulty_clips.zip'
        with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_STORED) as zip_file:
            for result in report['clips']:
                zip_file.write(result['path'], pathlib.Path(result['path']).name)
        with zipfile.ZipFile(archive) as zip_file:
            bad = zip_file.testzip()
            entries = [{'name': item.filename, 'crc32': f'{item.CRC:08x}', 'size': item.file_size}
                       for item in zip_file.infolist()]
            if bad is not None or len(entries) != len(clips):
                raise RuntimeError(f'ZIP CRC 或条目数量错误: {bad}')
        report['zip'] = {'path': str(archive), 'crc_ok': True, 'entries': entries, 'sha256': sha256(archive)}
        report['status'] = 'technical_validation_passed_manual_review_pending'
    except BaseException as exc:
        report['status'] = 'failed'
        report['errors'].append(f'{type(exc).__name__}: {exc}')
        raise
    finally:
        after = {}
        for path in before:
            try:
                after[path] = sha256(path)
            except OSError as exc:
                after[path] = f'无法重读: {exc}'
        report['source_hashes_after'] = after
        report['source_hashes_unchanged'] = after == before
        if not report['source_hashes_unchanged']:
            report['status'] = 'failed'
            report['errors'].append('原片哈希变化，不能报告原片未改动。')
        write_report(report_path, report)
    if not report['source_hashes_unchanged']:
        raise RuntimeError('原片哈希变化。')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan')
    parser.add_argument('--output')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--schema', action='store_true')
    args = parser.parse_args()
    if args.schema:
        result = SCHEMA
    else:
        if not args.plan or not args.output:
            parser.error('需要 --plan 和 --output；先由人工建立完整计划。')
        plan = json.loads(existing_file(args.plan).read_text(encoding='utf-8-sig'))
        report = render(plan, args.output, args.jobs)
        result = {'status': report['status'], 'validation': str(pathlib.Path(args.output) / 'validation.json'),
                  'compilation': report['compilation']['path'], 'zip': report['zip']['path'],
                  'manual_review_required': True}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'失败: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)

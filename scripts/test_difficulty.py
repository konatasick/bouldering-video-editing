#!/usr/bin/env python3
"""无素材回归：仅内存图像和 mock，不读取私人视频、不生成或渲染媒体。"""
import copy
import pathlib
import types
import unittest
from unittest import mock

import numpy as np

import difficulty_video as d


def source(name='source2.mp4'):
    return str((pathlib.Path(d.__file__).parent / name).resolve())


def clip(identity='route_01', file=None, ratio=1.0, completed=True):
    return {'id': identity, 'file': file or source(), 'start': 1.0, 'end': 19.0,
            'top_time': 13.0, 'descent_time': 15.0, 'completed': completed, 'completion_ratio': ratio,
            'attempts_reviewed': True, 'boundaries_reviewed': True, 'privacy_reviewed': True,
            'color_conversion_reviewed': True, 'route_color': '紫色', 'route_color_verified': True,
            'route_id': identity, 'route_verified': True, 'route_evidence': '人工确认实际起点和路线布局',
            'person_keys': [[1.0, 62, 196, 30, 62], [7.0, 72, 130, 30, 62],
                            [11.0, 82, 70, 30, 62], [13.0, 82, 38, 30, 62],
                            [15.0, 82, 38, 30, 62], [19.0, 62, 196, 30, 62]], 'masks': []}


def plan(clips=None):
    clips = clips or [clip()]
    files = list(dict.fromkeys(c['file'] for c in clips))
    return {'schema_version': 1, 'style': 'difficulty', 'highest_attempts_reviewed': True,
            'input_files': files, 'selection': [{'file': f, 'midpoint_reviewed': True,
                                                'person_present': True, 'clothing_evidence': '本批次人工身份检查'}
                                               for f in files],
            'color_policy': 'sdr_bt709', 'clips': clips}


def info(path, mode='sdr'):
    label = 'bt2020nc/bt2020/arib-std-b67' if mode == 'hlg' else 'bt709'
    return {'path': str(path), 'duration': 20.0, 'size': [160, 284], 'fps': 30.0,
            'frames_metadata': 600, 'has_audio': True, 'color_mode': mode,
            'color_range': 'limited', 'video_stream': f'Video: hevc (tv, {label})', 'audio_streams': []}


def mask(view='side', x=8, y=210):
    return {'start': 1.0, 'end': 3.0, 'view': view, 'visual_reviewed': True,
            'face_visible_reviewed': True, 'anchors': [[1.0, x, y, 12, 16], [3.0, x, y, 12, 16]]}


class CameraTests(unittest.TestCase):
    def frames(self, value=None):
        value = value or clip()
        camera = d.Camera(value, [160, 284])
        rows = [camera.frame(value['start'] + j * d.SPEED / d.FPS)
                for j in range(d.frame_count(value))]
        return camera, rows

    def test_original_ten_seconds_and_quarter_height(self):
        camera, rows = self.frames()
        self.assertEqual(rows[0][0], [0, 0, 160, 284])
        self.assertGreater(rows[33][0][3], rows[100][0][3])
        self.assertGreater(rows[100][1][3] / rows[100][0][3], 0.25 - 1e-8)
        self.assertGreaterEqual(camera.minimum_ratio, 0.25 - 1e-8)
        self.assertEqual(clip()['start'] + 100 * d.SPEED / d.FPS, 11.0)
        self.assertAlmostEqual(100 / d.FPS, 10 / d.SPEED)

    def test_every_crop_preserves_aspect_and_hands_feet_margin(self):
        camera, rows = self.frames()
        for rect, body in rows:
            x, y, w, h = body
            left, top, cw, ch = rect
            self.assertAlmostEqual(cw / ch, 160 / 284)
            margin = max(6, h * 0.12)
            self.assertLessEqual(left, max(0, x - margin) + 1e-8)
            self.assertLessEqual(top, max(0, y - margin) + 1e-8)
            self.assertGreaterEqual(left + cw + 1e-8, min(160, x + w + margin))
            self.assertGreaterEqual(top + ch + 1e-8, min(284, y + h + margin))
        self.assertTrue(camera.full_body_contained)

    def test_descent_returns_to_full_view_before_last_frame(self):
        camera, rows = self.frames()
        self.assertLess(rows[140][0][3], 284)
        self.assertEqual(rows[-1][0], [0, 0, 160, 284])
        self.assertLess(camera.full_time, clip()['end'])
        self.assertTrue(all(abs(rect[3] - 284) < 1e-8 for rect, body in rows[170:]))

    def test_affine_scaling_is_identical_on_both_axes(self):
        image = np.zeros((284, 160, 3), dtype=np.uint8)
        rect = [20, 30, 80, 142]
        with mock.patch.object(d.cv2, 'warpAffine', return_value=image) as warp:
            result = d.crop_frame(image, rect)
        matrix = warp.call_args.args[1]
        self.assertEqual(matrix[0, 0], matrix[1, 1])
        self.assertEqual(warp.call_args.args[2], (160, 284))
        self.assertEqual(result.shape, image.shape)
        self.assertIs(d.crop_frame(image, [0, 0, 160, 284]), image)

    def test_fractional_window_uses_source_time_grid(self):
        c = dict(clip(), start=1.05, end=3.12, top_time=2, descent_time=2.5)
        camera, rows = self.frames(c)
        self.assertEqual(len(rows), 21)
        self.assertAlmostEqual(camera.previous_time, 3.05)
        self.assertEqual(rows[-1][0], [0, 0, 160, 284])


class PrivacyTests(unittest.TestCase):
    def image(self):
        return np.zeros((284, 160, 3), dtype=np.uint8)

    def test_front_and_side_masks_are_opaque(self):
        for view in ('front', 'side', 'front_or_side'):
            image = self.image()
            self.assertEqual(d.mask_frame(image, dict(clip(), masks=[mask(view)]), 1, [62, 196, 30, 62]), 1)
            self.assertTrue(np.all(np.any(image[210:227, 8:21] != 0, axis=2)))
            self.assertTrue(np.any(np.all(image == [255, 255, 255], axis=2)))

    def test_back_head_is_skipped(self):
        for view in ('back', 'back_of_head'):
            image = self.image()
            self.assertEqual(d.mask_frame(image, dict(clip(), masks=[mask(view)]), 1, [62, 196, 30, 62]), 0)
            self.assertFalse(np.any(image))

    def test_outside_final_viewport_is_skipped(self):
        image = self.image()
        self.assertEqual(d.mask_frame(image, dict(clip(), masks=[mask()]), 1, [62, 196, 30, 62],
                                      viewport=[80, 30, 60, 120]), 0)
        self.assertFalse(np.any(image))

    def test_interpolation_edge_margin_masks_near_viewport(self):
        image = self.image()
        self.assertEqual(d.mask_frame(image, dict(clip(), masks=[mask(x=67, y=30)]), 1,
                                      [90, 100, 20, 30], viewport=[80, 30, 60, 120]), 1)

    def test_unknown_or_unreviewed_face_rejected(self):
        for track in (mask('unknown'), dict(mask(), visual_reviewed=False),
                      dict(mask(), face_visible_reviewed=False)):
            with self.assertRaises(ValueError):
                d.mask_frame(self.image(), dict(clip(), masks=[track]), 1, [62, 196, 30, 62])

    def test_overlap_needs_both_human_review_and_evidence(self):
        original = mask(x=65)
        for track in (original, dict(original, visual_overlap_reviewed=True),
                      dict(original, visual_overlap_reviewed=False, visual_overlap_evidence='人工像素检查')):
            with self.assertRaisesRegex(ValueError, 'visual_overlap_reviewed'):
                d.mask_frame(self.image(), dict(clip(), masks=[track]), 1, [62, 196, 30, 62])
        approved = dict(original, visual_overlap_reviewed=True, visual_overlap_evidence='人工确认矩形交叠但未盖手脚')
        self.assertEqual(d.mask_frame(self.image(), dict(clip(), masks=[approved]), 1, [62, 196, 30, 62]), 1)
        self.assertNotIn('visual_overlap_reviewed', original)


class PlanTests(unittest.TestCase):
    def validate(self, value, mode='sdr'):
        with mock.patch.object(d, 'existing_file', side_effect=lambda s: pathlib.Path(s).resolve()), \
                mock.patch.object(d, 'probe', side_effect=lambda path: info(path, mode)) as probe, \
                mock.patch.object(d, 'run', return_value=types.SimpleNamespace(stdout=' zscale \n tonemap ')):
            result = d.validate_plan(value)
            return result, probe.call_count

    def test_sdr_without_hdr_filter_and_no_mutation(self):
        value = plan()
        before = copy.deepcopy(value)
        (clips, infos), calls = self.validate(value)
        self.assertEqual(calls, 1)
        self.assertEqual(value, before)
        self.assertNotIn('_hlg_filter', clips[0])

    def test_same_file_independent_routes_share_probe_cache(self):
        (clips, infos), calls = self.validate(plan([clip('line_a'), clip('line_b', ratio=0.8, completed=False)]))
        self.assertEqual(calls, 1)
        self.assertEqual(len(clips), 2)
        self.assertEqual(len(infos), 1)

    def test_sort_completed_then_ratio_then_natural_file_name(self):
        values = [clip('low', source('source1.mp4'), 0.7, False),
                  clip('ten', source('source10.mp4'), 0.8, False),
                  clip('two', source('source2.mp4'), 0.8, False),
                  clip('done', source('source20.mp4'))]
        (clips, infos), calls = self.validate(plan(values))
        self.assertEqual([c['id'] for c in clips], ['done', 'two', 'ten', 'low'])

    def test_same_route_keeps_highest_not_last(self):
        highest = clip('highest', ratio=0.9, completed=False)
        last = dict(clip('last', ratio=0.4, completed=False), route_id='highest')
        (clips, infos), calls = self.validate(plan([highest, last]))
        self.assertEqual([c['id'] for c in clips], ['highest'])

    def test_tie_requires_explicit_decision(self):
        a, b = clip('a'), dict(clip('b'), route_id='a')
        with self.assertRaises(ValueError):
            self.validate(plan([a, b]))
        value = plan([a, dict(b, tie_selected=True)])
        value['tie_decision_evidence'] = '用户明确选择 b'
        (clips, infos), calls = self.validate(value)
        self.assertEqual([c['id'] for c in clips], ['b'])

    def test_midpoint_absent_source_excluded(self):
        value = plan([clip('a'), clip('b', source('source3.mp4'))])
        value['selection'][1]['person_present'] = False
        (clips, infos), calls = self.validate(value)
        self.assertEqual([c['id'] for c in clips], ['a'])
        self.assertEqual(calls, 1)

    def test_required_manual_reviews_not_filled_automatically(self):
        for field in ('boundaries_reviewed', 'privacy_reviewed', 'color_conversion_reviewed'):
            c = clip()
            c[field] = False
            value = plan([c])
            with self.assertRaises(ValueError):
                self.validate(value)
            self.assertIs(value['clips'][0][field], False)

    def test_unsafe_and_duplicate_ids_rejected(self):
        for values in ([clip('../bad')], [clip('a'), clip('a')]):
            with self.assertRaises(ValueError):
                self.validate(plan(values))

    def test_outside_input_files_and_unknown_pq_rejected(self):
        value = plan()
        value['clips'][0]['file'] = source('unauthorized.mp4')
        with self.assertRaises(ValueError):
            self.validate(value)
        for mode in ('pq', 'unknown'):
            with self.assertRaisesRegex(ValueError, '未知/PQ'):
                self.validate(plan(), mode)

    def test_hlg_unapproved_or_missing_policy_rejected(self):
        with self.assertRaisesRegex(ValueError, '用户样片认可'):
            self.validate(plan(), 'hlg')
        value = plan()
        del value['color_policy']
        with self.assertRaisesRegex(ValueError, 'color_policy'):
            self.validate(value, 'hlg')
        value = plan()
        value['color_policy'] = 'hdr_preserve'
        with self.assertRaisesRegex(ValueError, '尚未认可'):
            self.validate(value, 'hlg')

    def test_hlg_no_shell_external_sources_overlong_or_fake_tags(self):
        approved = dict(plan(), hlg_filter_reviewed=True, hlg_filter_evidence='用户明确认可样片')
        for value in ('x' * 4097, 'movie=/private/file', 'setparams=color_trc=bt709',
                      'zscale=t=linear;movie=http://example.invalid', 'zscale=t=linear\n'):
            with self.assertRaises(ValueError):
                d.validate_hlg_filter(dict(approved, hlg_filter=value))

    def test_explicit_hlg_chain_passed_unchanged_only_with_review(self):
        # 此字符串和审核仅是 mock 验证夹具，不代表用户样片认可，不生成媒体。
        chain = ('zscale=pin=bt2020:tin=arib-std-b67:min=bt2020nc:rin=limited:'
                 'p=bt2020:t=linear:m=gbr:r=full:npl=100,format=gbrpf32le,zscale=p=bt709,'
                 'tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=limited,format=yuv420p')
        value = dict(plan(), hlg_filter=chain, hlg_filter_reviewed=True,
                     hlg_filter_evidence='仅测试 mock，不是实际样片验收')
        (clips, infos), calls = self.validate(value, 'hlg')
        self.assertEqual(clips[0]['_hlg_filter'], chain)
        self.assertNotIn('_hlg_filter', value['clips'][0])
        for bad in (chain + ',zscale=t=arib-std-b67', chain.replace('t=bt709', 't=arib-std-b67'),
                    chain.replace('p=bt709', 'p=bt709x'), chain.replace('tonemap=hable', 'tonemap=none')):
            with self.assertRaises(ValueError):
                self.validate(dict(value, hlg_filter=bad), 'hlg')
        with self.assertRaisesRegex(ValueError, '输入范围'):
            self.validate(dict(value, hlg_filter=chain.replace('rin=limited', 'rin=full')), 'hlg')
        with self.assertRaisesRegex(ValueError, '用户样片认可'):
            self.validate(dict(value, hlg_filter_reviewed=False), 'hlg')

    def test_source_color_cannot_override_metadata(self):
        value = plan()
        value['clips'][0]['source_color'] = 'sdr'
        with self.assertRaisesRegex(ValueError, '未知/PQ'):
            self.validate(value, 'pq')

    def test_insufficient_descent_rejected(self):
        value = plan([dict(clip(), descent_time=18.95)])
        with self.assertRaisesRegex(ValueError, '下降区间'):
            self.validate(value)

    def test_existing_output_rejected(self):
        with self.assertRaisesRegex(ValueError, '拒绝覆盖'):
            d.new_output(str(pathlib.Path(d.__file__).parent))


class ProbeTests(unittest.TestCase):
    def test_sdr_shorthand_is_known_partial_tags_are_unknown(self):
        cap = mock.MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = [160, 284, 600, 30]
        for labels, expected in [('bt709', 'sdr'), ('bt709/bt709/bt709', 'sdr'),
                                 ('bt709/unknown/unknown', 'unknown')]:
            cap.get.side_effect = [160, 284, 600, 30]
            stderr = f'Duration: 00:00:20.00\nStream #0:0: Video: h264 (tv, {labels}), 160x284'
            with mock.patch.object(d, 'existing_file', return_value=pathlib.Path(source())), \
                    mock.patch.object(d, 'command', return_value=['ffmpeg']), \
                    mock.patch.object(d.subprocess, 'run', return_value=types.SimpleNamespace(stderr=stderr)), \
                    mock.patch.object(d.cv2, 'VideoCapture', return_value=cap):
                self.assertEqual(d.probe(source())['color_mode'], expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Run deterministic, no-media regression examples for this skill.
Disable bytecode generation when running so test artifacts are not packaged.
"""
import copy
import pathlib
import unittest
from unittest.mock import patch

import numpy as np
import bouldering_video as editor
import climbing_plan as planner


def clip(ident, color, filename, verified=True):
    # Resolve mock paths on the current OS; no source file is read or created.
    filename = str(pathlib.Path(filename).resolve())
    return {'id': ident, 'file': filename, 'color': color, 'color_verified': verified,
            'start': 1.0, 'end': 10.0, 'attempts_reviewed': True,
            'boundaries_reviewed': True, 'privacy_reviewed': True, 'masks': [],
            'route_color': '绿色', 'route_color_verified': True,
            'route_id': ident, 'route_verified': True, 'route_evidence': 'Reviewed actual start hold and wall layout.',
            'completion_ratio': 0.7, 'completed': False}


def plan(*clips, style='bouldering'):
    paths = list(dict.fromkeys(c['file'] for c in clips))
    return {'style': style, 'highest_attempts_reviewed': True, 'input_files': paths,
            'selection': [{'file': path, 'midpoint_reviewed': True, 'person_present': True,
                           'clothing_evidence': 'Current-batch clothing confirmed in midpoint.'} for path in paths],
            'clips': list(clips)}


class RegressionExamples(unittest.TestCase):
    def test_five_color_order(self):
        values = [clip('red', '红色', '/source/video(1).mp4'),
                  clip('orange', '橙色', '/source/video(1).mp4'),
                  clip('yellow', '黄色', '/source/video(1).mp4'),
                  clip('green', '绿色', '/source/video(1).mp4'),
                  clip('purple', '紫色', '/source/video(1).mp4')]
        self.assertEqual([c['id'] for c in editor.ordered(values)],
                         ['purple', 'green', 'yellow', 'orange', 'red'])

    def test_natural_filename_order(self):
        values = [clip('a', '绿色', '/source/video(12).mp4'),
                  clip('b', '绿色', '/source/video(2).mp4')]
        self.assertEqual([c['id'] for c in editor.ordered(values)], ['b', 'a'])

    def test_unknown_color_blocks_all_concat(self):
        values = [clip('a', '绿色', '/source/a.mp4'), clip('b', None, '/source/b.mp4', False)]
        self.assertIsNone(editor.ordered(values))

    def test_unverified_green_blocks_concat(self):
        self.assertIsNone(editor.ordered([clip('a', '绿色', '/source/a.mp4', False)]))

    def test_outside_color_blocks_concat(self):
        self.assertIsNone(editor.ordered([clip('a', '蓝色', '/source/a.mp4')]))

    def test_original_time_anchor_interpolation(self):
        c = {'masks': [{'start': 4, 'end': 6, 'anchors': [[4, 10, 20, 30, 40], [6, 30, 40, 50, 60]]}]}
        np.testing.assert_allclose(editor.face_boxes(c, 5), [[20, 30, 40, 50]])
        self.assertEqual(editor.face_boxes(c, 3.9), [])
        self.assertEqual(editor.face_boxes(c, 6.1), [])

    def test_mask_is_opaque(self):
        rng = np.random.default_rng(3)
        a = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
        b = np.zeros_like(a)
        boxes = [[70, 70, 50, 60]]
        editor.sticker(a, boxes)
        editor.sticker(b, boxes)
        np.testing.assert_array_equal(a[75:125, 75:115], b[75:125, 75:115])

    def test_does_not_modify_outside_sticker(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        editor.sticker(frame, [[70, 70, 30, 40]])
        np.testing.assert_array_equal(frame[:15, :15], np.zeros((15, 15, 3), dtype=np.uint8))

    @patch.object(editor, 'absolute_file', side_effect=lambda value: pathlib.Path(value))
    def test_missing_attempt_review_blocks_render(self, unused):
        c = clip('a', '绿色', '/source/a.mp4')
        c['attempts_reviewed'] = False
        with self.assertRaisesRegex(ValueError, 'attempts_reviewed'):
            editor.validate_plan(plan(c))

    @patch.object(editor, 'absolute_file', side_effect=lambda value: pathlib.Path(value))
    def test_nonfinite_interval_blocks_render(self, unused):
        c = clip('a', '绿色', '/source/a.mp4')
        c['end'] = float('nan')
        with self.assertRaises(ValueError):
            editor.validate_plan(plan(c))

    @patch.object(editor, 'absolute_file', side_effect=lambda value: pathlib.Path(value))
    def test_duplicate_ids_block_render(self, unused):
        c = clip('a', '绿色', '/source/a.mp4')
        with self.assertRaises(ValueError):
            editor.validate_plan(plan(c, copy.deepcopy(c)))

    @patch.object(editor, 'absolute_file', side_effect=lambda value: pathlib.Path(value))
    def test_mask_without_full_anchor_coverage_blocks_render(self, unused):
        c = clip('a', '绿色', '/source/a.mp4')
        c['masks'] = [{'start': 4, 'end': 6, 'visual_reviewed': True, 'view': 'side',
                       'anchors': [[4.2, 10, 20, 30, 40], [6, 30, 40, 30, 40]]}]
        with self.assertRaisesRegex(ValueError, 'cover the entire'):
            editor.validate_plan(plan(c))

    @patch.object(editor, 'absolute_file', side_effect=lambda value: pathlib.Path(value))
    def test_valid_plan(self, unused):
        c = clip('a', '绿色', '/source/a.mp4')
        c['masks'] = [{'start': 4, 'end': 6, 'visual_reviewed': True, 'view': 'side',
                       'anchors': [[4, 10, 20, 30, 40], [6, 30, 40, 30, 40]]}]
        self.assertEqual(editor.validate_plan(plan(c)), [c])


class SharedRuleExamples(unittest.TestCase):
    def test_style_by_folder_name(self):
        self.assertEqual(planner.detect_style('/source/2026-抱石'), 'bouldering')
        self.assertEqual(planner.detect_style('/source/2026-难度'), 'difficulty')
        for folder in ('/source/unknown', '/source/抱石-难度'):
            with self.assertRaises(ValueError):
                planner.detect_style(folder)

    def test_midpoint_absent_excludes_without_searching_video(self):
        a, b = clip('a', '绿色', '/source/a.mp4'), clip('b', '绿色', '/source/b.mp4')
        p = plan(a, b)
        p['selection'][1]['person_present'] = False
        result = planner.prepare_plan(p)
        self.assertEqual([c['id'] for c in result['clips']], ['a'])
        self.assertEqual(result['excluded_midpoint_attempt_ids'], ['b'])

    def test_missing_midpoint_evidence_rejected(self):
        p = plan(clip('a', '绿色', '/source/a.mp4'))
        p['selection'][0]['midpoint_reviewed'] = False
        with self.assertRaisesRegex(ValueError, 'midpoint'):
            planner.prepare_plan(p)

    def test_same_route_keeps_highest_not_last(self):
        high = clip('high', '绿色', '/source/video1.mp4')
        low = clip('last_low', '绿色', '/source/video2.mp4')
        high.update(route_id='same', completion_ratio=0.9)
        low.update(route_id='same', completion_ratio=0.5)
        result = planner.prepare_plan(plan(high, low))
        self.assertEqual([c['id'] for c in result['clips']], ['high'])
        self.assertEqual(result['excluded_same_route_attempt_ids'], ['last_low'])

    def test_same_color_different_routes_both_kept(self):
        a, b = clip('a', '绿色', '/source/a.mp4'), clip('b', '绿色', '/source/b.mp4')
        self.assertEqual(len(planner.prepare_plan(plan(a, b))['clips']), 2)

    def test_different_actual_colors_cannot_share_confirmed_route_id(self):
        a, b = clip('a', '绿色', '/source/a.mp4'), clip('b', '绿色', '/source/b.mp4')
        a.update(route_id='same', route_color='黄色')
        b.update(route_id='same', route_color='蓝色')
        with self.assertRaisesRegex(ValueError, 'Different hold colors'):
            planner.prepare_plan(plan(a, b))

    def test_unknown_routes_are_not_merged(self):
        a, b = clip('a', '绿色', '/source/a.mp4'), clip('b', '绿色', '/source/b.mp4')
        for c in (a, b):
            c.update(route_id='uncertain', route_verified=False, route_color_verified=False, route_color=None)
        self.assertEqual(len(planner.prepare_plan(plan(a, b))['clips']), 2)

    def test_hold_colors_are_independent_of_start_tape(self):
        a, b = clip('a', '紫色', '/source/a.mp4'), clip('b', '红色', '/source/b.mp4')
        a.update(route_color='蓝色', route_id='one', completion_ratio=0.8)
        b.update(route_color='蓝色', route_id='one', completion_ratio=0.9)
        result = planner.prepare_plan(plan(a, b))
        self.assertEqual([c['id'] for c in editor.ordered(result['clips'])], ['b'])

    def test_same_route_equal_highest_needs_user_decision(self):
        a, b = clip('a', '绿色', '/source/a.mp4'), clip('b', '绿色', '/source/b.mp4')
        a['route_id'] = b['route_id'] = 'same'
        p = plan(a, b)
        with self.assertRaisesRegex(ValueError, 'tie decision'):
            planner.prepare_plan(p)
        b['tie_selected'] = True
        p['tie_decision_evidence'] = 'User explicitly chose b among equally high attempts.'
        self.assertEqual(planner.prepare_plan(p)['clips'][0]['id'], 'b')

    def test_difficulty_orders_by_completion_not_tape(self):
        a, b = clip('low', '紫色', '/source/a.mp4'), clip('high', '红色', '/source/b.mp4')
        a['completion_ratio'] = 0.3
        b.update(completion_ratio=1.0, completed=True)
        self.assertEqual([c['id'] for c in planner.prepare_plan(plan(a, b, style='difficulty'))['clips']], ['high', 'low'])

    def test_back_head_never_masked(self):
        c = {'masks': [{'start': 4, 'end': 6, 'view': 'back',
                       'anchors': [[4, 10, 20, 30, 40], [6, 20, 30, 30, 40]]}]}
        self.assertEqual(editor.face_boxes(c, 5), [])

    def test_bouldering_rejects_difficulty_speed(self):
        p = plan(clip('a', '绿色', '/source/a.mp4'))
        p['speed'] = 3
        with self.assertRaisesRegex(ValueError, 'original speed'):
            editor.validate_plan(p)


class ColorApprovalExamples(unittest.TestCase):
    def test_known_hlg_cannot_be_relabelled_sdr(self):
        with self.assertRaisesRegex(ValueError, 'cannot override'):
            editor.reviewed_source_color({'source_color': 'sdr'}, {'color_mode': 'hlg'})

    def test_known_sdr_cannot_be_relabelled_hlg(self):
        with self.assertRaisesRegex(ValueError, 'cannot override'):
            editor.reviewed_source_color({'source_color': 'hlg'}, {'color_mode': 'sdr'})

    def test_missing_tags_need_human_review(self):
        with self.assertRaisesRegex(ValueError, 'human color review'):
            editor.reviewed_source_color({'source_color': 'sdr'}, {'color_mode': 'unknown'})
        self.assertEqual(editor.reviewed_source_color(
            {'source_color': 'sdr', 'color_conversion_reviewed': True}, {'color_mode': 'unknown'}), 'sdr')

    def test_hlg_has_no_automatic_filter(self):
        self.assertFalse(hasattr(editor, 'HLG_FILTER'))
        c = {'start': 1, 'end': 2, 'color_conversion_reviewed': True}
        with self.assertRaises(ValueError):
            editor.normalize(c, {'color_mode': 'hlg', 'duration': 3}, pathlib.Path('unused.mkv'), 30)


if __name__ == '__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Validate human midpoint selection and color-first route deduplication.
No video scanning, identity inference, color inference, or automatic review flags.
"""
import argparse
import json
import math
import pathlib
import re


def natural(value):
    return tuple((1, int(part)) if part.isdigit() else (0, part.casefold())
                 for part in re.split(r'(\d+)', value))


def detect_style(folder):
    name = pathlib.Path(folder).name
    boulder, difficulty = '抱石' in name, '难度' in name
    if boulder == difficulty:
        raise ValueError('Folder style unclear: confirm bouldering or difficulty before executing.')
    return 'bouldering' if boulder else 'difficulty'


def absolute_key(value):
    if not isinstance(value, str) or not value or '\n' in value or '\r' in value:
        raise ValueError('Source paths must be nonempty absolute strings without newlines.')
    path = pathlib.Path(value)
    if not path.is_absolute():
        raise ValueError('Absolute source path required.')
    return str(path.resolve())


def ratio(clip):
    value = clip.get('completion_ratio')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('completion_ratio must be a visually estimated finite number in [0,1].')
    if type(clip.get('completed')) is not bool:
        raise ValueError('completed must be a human-confirmed boolean.')
    if clip['completed'] and value != 1:
        raise ValueError('Confirmed completed attempt must have completion_ratio=1.')
    return float(value)


def prepare_plan(plan, style=None):
    """Return selected clips plus explicit midpoint/dedup/tie decision records."""
    if not isinstance(plan, dict):
        raise ValueError('Plan must be an object.')
    wanted = style or plan.get('style')
    if wanted not in ('bouldering', 'difficulty'):
        raise ValueError('Confirm style as bouldering or difficulty.')
    if plan.get('style') not in (None, wanted):
        raise ValueError('Wrong renderer for this plan style.')
    if plan.get('highest_attempts_reviewed') is not True:
        raise ValueError('Human highest_attempts_reviewed required; do not mechanically choose the last attempt.')
    inputs = plan.get('input_files')
    if not isinstance(inputs, list) or not inputs:
        raise ValueError('Explicit nonempty input_files list required; never discover unrelated folders.')
    sources = [absolute_key(path) for path in inputs]
    if len(sources) != len(set(sources)):
        raise ValueError('Duplicate input_files entries.')
    selections = plan.get('selection')
    if not isinstance(selections, list):
        raise ValueError('Human midpoint selection records required.')
    by_source = {}
    for selection in selections:
        path = absolute_key(selection.get('file'))
        if path not in sources or path in by_source:
            raise ValueError('Selection must cover each specified source exactly once.')
        if selection.get('midpoint_reviewed') is not True or type(selection.get('person_present')) is not bool:
            raise ValueError('Each source needs midpoint_reviewed=true and person_present boolean.')
        if not isinstance(selection.get('clothing_evidence'), str) or not selection['clothing_evidence'].strip():
            raise ValueError('Record current-batch clothing evidence, not a permanent identity template.')
        by_source[path] = selection
    if set(by_source) != set(sources):
        raise ValueError('Missing midpoint selection for one or more input files.')
    clips = plan.get('clips')
    if not isinstance(clips, list) or not clips:
        raise ValueError('Nonempty reviewed attempt clips required.')
    ids, candidates, rejected_midpoint = set(), [], []
    for original in clips:
        clip = dict(original)
        ident = clip.get('id')
        if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', ident) or ident in ids:
            raise ValueError('Each attempt needs a unique filesystem-safe id.')
        ids.add(ident)
        path = absolute_key(clip.get('file'))
        if path not in sources:
            raise ValueError('Clip outside explicit input_files.')
        if not by_source[path]['person_present']:
            rejected_midpoint.append(ident)
            continue
        clip['file'] = path
        for flag in ('attempts_reviewed', 'boundaries_reviewed'):
            if clip.get(flag) is not True:
                raise ValueError(f'Human {flag} required for {ident}.')
        ratio(clip)
        if type(clip.get('route_color_verified')) is not bool or type(clip.get('route_verified')) is not bool:
            raise ValueError('Record route_color_verified and route_verified as explicit booleans.')
        if clip['route_color_verified'] and (not isinstance(clip.get('route_color'), str) or not clip['route_color'].strip()):
            raise ValueError('Confirmed actual climbing-hold color required before route grouping.')
        if clip['route_verified']:
            if clip['route_color_verified'] is not True:
                raise ValueError('Confirm actual hold color BEFORE confirming same route.')
            if not isinstance(clip.get('route_id'), str) or not clip['route_id'].strip():
                raise ValueError('Confirmed route needs route_id.')
            if not isinstance(clip.get('route_evidence'), str) or not clip['route_evidence'].strip():
                raise ValueError('Confirmed route needs actual start-hold and layout evidence.')
        candidates.append(clip)
    if not candidates:
        raise ValueError('No attempts remain after midpoint selection.')
    groups, unknown, route_colors = {}, [], {}
    for clip in candidates:
        if not clip['route_verified']:
            unknown.append(clip)
            continue
        rid, color = clip['route_id'], clip['route_color'].strip()
        if rid in route_colors and route_colors[rid] != color:
            raise ValueError('Different hold colors cannot share one confirmed route_id.')
        route_colors[rid] = color
        groups.setdefault((color, rid), []).append(clip)
    chosen, lower, decisions = list(unknown), [], []
    for (color, rid), group in groups.items():
        best = max(ratio(clip) for clip in group)
        highest = [clip for clip in group if ratio(clip) == best]
        if len(highest) > 1:
            selected = [clip for clip in highest if clip.get('tie_selected') is True]
            if len(selected) != 1 or not isinstance(plan.get('tie_decision_evidence'), str) or not plan['tie_decision_evidence'].strip():
                raise ValueError('Equal highest attempts: ask for a tie decision; never default to the last attempt.')
            winner = selected[0]
        else:
            winner = highest[0]
        chosen.append(winner)
        discarded = [clip['id'] for clip in group if clip['id'] != winner['id']]
        lower.extend(discarded)
        decisions.append({'route_color': color, 'route_id': rid, 'keep': winner['id'],
                          'completion_ratio': best, 'exclude_same_route': discarded})
    if wanted == 'difficulty':
        chosen.sort(key=lambda clip: (not clip['completed'], -ratio(clip),
                                     natural(pathlib.Path(clip['file']).name), clip['id']))
    else:
        # Actual start-tape color ordering belongs to the bouldering renderer.
        chosen.sort(key=lambda clip: (natural(pathlib.Path(clip['file']).name), clip['id']))
    return {'style': wanted, 'clips': chosen, 'selection': selections,
            'excluded_midpoint_absent_sources': [path for path, value in by_source.items() if not value['person_present']],
            'excluded_midpoint_attempt_ids': rejected_midpoint, 'excluded_same_route_attempt_ids': lower,
            'dedup_decisions': decisions, 'kept_uncertain_route_ids': [clip['id'] for clip in unknown],
            'warning': 'Human evidence is required; this program never confirms identity, colors, heights, or privacy.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('prepare')
    check.add_argument('--plan', required=True)
    route = sub.add_parser('style')
    route.add_argument('--folder', required=True)
    args = parser.parse_args()
    if args.command == 'style':
        result = {'style': detect_style(args.folder)}
    else:
        path = pathlib.Path(absolute_key(args.plan))
        result = prepare_plan(json.loads(path.read_text(encoding='utf-8')))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""Read-only, bounded views of Tune snapshots for paged clients.

Snapshot scans happen on the compute node. No Ray imports or scheduler mutations.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from rexp.server.tuning import search_details, sorted_trials

ACTIVE = {'RUNNING', 'PAUSING'}
STATUSES = {'all', 'pareto', 'PENDING', 'RUNNING', 'PAUSING', 'PAUSED', 'TERMINATED', 'ERROR', 'CANCELLED'}
LIST_FIELDS = ('trial_id', 'number', 'display_name', 'description', 'status', 'submitted_at',
               'started_at', 'execution_started_at', 'finished_at', 'allocated_gpu_ids',
               'visible_devices', 'progress', 'total_samples', 'progress_unit', 'wait_reason')


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summary(paths, run_id):
    data = search_details(paths, run_id, include_trials=False)
    data.pop('trials', None)
    data['query_version'] = 1
    return data


def list_row(row, objectives):
    return {**{k: row[k] for k in LIST_FIELDS if k in row}, 'parameters': {}, 'history': [],
            'metrics': {k: row['metrics'][k] for k in objectives if finite(row['metrics'].get(k))}}


def trial_page(paths, run_id, *, page=1, page_size=50, sort='default', status='all', query='', active=False):
    if type(page) is not int or page < 1 or type(page_size) is not int or not 1 <= page_size <= 100:
        raise ValueError('page must be positive; page_size must be between 1 and 100')
    if status not in STATUSES or len(query) > 500:
        raise ValueError('Invalid trial filter')
    data = search_details(paths, run_id)
    objectives = data['search']['metrics']
    if sort not in {'default', 'time:newest', 'time:oldest'} and not (sort.startswith('metric:') and sort[7:] in objectives):
        raise ValueError('Unknown trial sort or objective')
    rows = [row for row in data['trials'] if (row['status'] in ACTIVE) == active]
    if status == 'pareto':
        front = set(data['pareto_trial_ids'])
        rows = [r for r in rows if r['trial_id'] in front]
    elif status != 'all':
        rows = [r for r in rows if r['status'] == status]
    words = query.casefold().split()
    if words:
        rows = [r for r in rows if all(w in ' '.join((r['trial_id'], r.get('display_name', ''),
                    r.get('description', ''), r.get('parameter_summary', ''),
                    json.dumps(r.get('parameters', {}), ensure_ascii=False))).casefold() for w in words)]
    tie = lambda r: (r.get('number', 0), r['trial_id'])
    if sort.startswith('time:'):
        def key(r):
            try:
                value = datetime.fromisoformat((r.get('submitted_at') or r.get('started_at') or '').replace('Z', '+00:00')).timestamp()
            except (ValueError, TypeError):
                return (True, 0, *tie(r))
            return (False, value * (-1 if sort == 'time:newest' else 1), *tie(r))
        rows.sort(key=key)
    elif sort.startswith('metric:'):
        metric = sort[7:]
        direction = 1 if objectives[metric] == 'min' else -1
        rows.sort(key=lambda r: (not finite(r['metrics'].get(metric)),
                  direction * r['metrics'][metric] if finite(r['metrics'].get(metric)) else 0, *tie(r)))
    total = len(rows)
    page = min(page, max(1, math.ceil(total / page_size)))
    return {'schema_version': 1, 'run_id': run_id, 'page': page, 'page_size': page_size, 'total': total,
            'updated_at': data['updated_at'], 'active': active,
            'trials': [list_row(r, objectives) for r in rows[(page-1)*page_size:page*page_size]]}


def trial_detail(paths, run_id, trial_id):
    data = search_details(paths, run_id)
    row = next((r for r in data['trials'] if r['trial_id'] == trial_id), None)
    if row is None:
        raise ValueError(f'Trial {trial_id} not found in {run_id}')
    return {'schema_version': 1, 'run_id': run_id, 'trial': row, 'updated_at': data['updated_at']}


def sample(rows, limit):
    if len(rows) <= limit:
        return rows
    return [rows[round(i*(len(rows)-1)/(limit-1))] for i in range(limit)]


def analytics(paths, run_id, metric):
    data = search_details(paths, run_id)
    objectives = data['search']['metrics']
    if metric not in objectives:
        raise ValueError('Unknown objective metric')
    success = [r for r in data['trials'] if r['status'] == 'TERMINATED' and finite(r['metrics'].get(metric))]
    success.sort(key=lambda r: (r.get('number', 0), r['trial_id']))
    direction = objectives[metric]
    best = None
    progress = []
    for row in success:
        value = row['metrics'][metric]
        best = value if best is None else min(best, value) if direction == 'min' else max(best, value)
        progress.append({'x': row['number'], 'y': value, 'best': best,
                         'id': row['trial_id'], 'label': row['display_name']})
    values = [r['metrics'][metric] for r in success]
    bins = []
    if values:
        low, high = min(values), max(values)
        if low == high:
            bins = [{'low': low, 'high': high, 'count': len(values)}]
        else:
            width = (high-low)/12
            bins = [{'low': low+i*width, 'high': low+(i+1)*width, 'count': 0} for i in range(12)]
            for value in values:
                bins[min(11, int((value-low)/width))]['count'] += 1
    leaders = sorted_trials(success, {metric: direction})[:20]
    shown = {r['trial_id']: r for r in sample(success, 300)+leaders}
    compact = []
    for row in shown.values():
        item = list_row(row, objectives)
        item['parameters'] = {k: v for k, v in row.get('parameters', {}).items() if k != '_rexp'}
        compact.append(item)
    # Final metrics and bounded sampled parameters only. Histograms/best/curve use ALL successes.
    base = {k: v for k, v in data.items() if k != 'trials'}
    return {**base, 'trials': compact, 'analytics': {'metric': metric, 'successful': len(success),
            'sampled': len(compact), 'histogram': bins, 'optimization': sample(progress, 350),
            'best': list_row(leaders[0], objectives) if leaders else None}}

"""Small-sample reference only: explicit source IDs and exclusion provenance."""
import math
from datetime import timedelta

def query_history(target, rows, source_ids, forbidden_ids, window_days=None,
                  endpoints=None, group=None, waiting=False):
    if window_days is not None and window_days <= 0:
        raise ValueError('window_days must be positive')
    t = target['issue_time']
    eligible, excluded, values = [], {}, []
    signed_values = {}
    seen = set()
    for j in rows:
        id = j['pkg_no']
        if id in seen:
            raise ValueError('duplicate history ID')
        seen.add(id)
        reasons = []
        if id == target['pkg_no']: reasons.append('self')
        if id in forbidden_ids: reasons.append('batch')
        if id not in source_ids: reasons.append('outside_pool')
        # Reject by membership first: forbidden outcomes never affect eligibility.
        if not reasons:
            for col, label in [('issue_time','issue'),('pay_time','pay'),('sign_time','sign')]:
                if j.get(col) is None: reasons.append('missing_'+label)
                elif j[col] >= t: reasons.append(label+'_not_before')
            y = j.get('y_total_hours')
            if y is None or not math.isfinite(y) or not 0 < y < 2160:
                reasons.append('invalid_label')
            if window_days is not None and j.get('sign_time') is not None and j['sign_time'] < t-timedelta(days=window_days):
                reasons.append('outside_window')
            if group and any(j.get(k)!=v for k,v in group.items()): reasons.append('group_mismatch')
            value = y
            if endpoints:
                u,v = (j.get(k) for k in endpoints)
                if u is None or v is None: reasons.append('missing_node')
                else:
                    if u >= t or v >= t: reasons.append('node_not_before')
                    value = (v-u).total_seconds()/3600
                    if not reasons: signed_values[id] = value
                    if value < 0 and not waiting: reasons.append('negative_interval')
                    if waiting: value = max(0.,value)
        if reasons: excluded[id] = reasons
        else:
            eligible.append(id); values.append(value)
    return dict(eligible_ids=eligible,excluded=excluded,values=values,
                reference_only=True,asof=t.isoformat(),raw_count=len(eligible),signed_values=signed_values)

def reference_mean(query):
    values = query['values']
    return dict(count=len(values),mean=math.fsum(values)/len(values) if values else None)

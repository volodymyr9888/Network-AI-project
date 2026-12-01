"""Causal onset score for live forecasts, separate from pointwise throughput errors."""
from risk_protocol import eligible, onsets


def forecast_incidents(rows, forecasts):
    if not rows:
        return dict(events=[], detected=0, missed=0, unavailable=0, false_alarms=[], pending=0)
    indices = {row[0]: i for i,row in enumerate(rows)}
    decisions=[]
    for f in forecasts:
        origin=f['issued_at']
        i=indices.get(origin)
        if i is None or origin<0:
            continue
        history=rows[max(0,i-127):i+1]
        if not eligible(history):
            continue
        decisions.append(dict(origin=origin,available=f.get('available_at_s'),
            alarm=any(v<.5*history[-1][2] for v in f['values'])))
    return score_decisions(rows, decisions)


def warning_incidents(rows, records):
    """Use actual telemetry classifier decisions, never reconstruct past warnings."""
    indices = {row[0]: i for i, row in enumerate(rows)}
    decisions = []
    for r in records:
        origin = r['issued_at']
        i = indices.get(origin)
        if i is not None and origin >= 0 and eligible(rows[max(0,i-127):i+1]):
            decisions.append(dict(origin=origin, available=r.get('available_at_s'), alarm=r['alarm']))
    return score_decisions(rows, decisions)


def score_decisions(rows, decisions):
    starts = onsets(rows)
    now = rows[-1][0] if rows else 0
    events=[]
    for start in starts:
        candidates=[d for d in decisions if d['origin']<start<=d['origin']+5]
        timely=[d for d in candidates if d['available'] is not None and d['available']<start]
        warnings=[d for d in timely if d['alarm']]
        first=min(warnings,key=lambda d:d['available']) if warnings else None
        events.append(dict(start_s=start,status='predicted' if first else 'missed' if timely else 'unavailable',
            warning_at_s=first['origin'] if first else None,
            available_at_s=first['available'] if first else None,
            lead_s=start-first['available'] if first else None,location='gnb → ue[0]'))
    false=[]
    pending=0
    for d in decisions:
        if not d['alarm'] or d['available'] is None or d['available']>=d['origin']+5:
            continue
        if d['origin']+6>now:
            pending+=1
            continue
        if not any(d['origin']<s<=d['origin']+5 for s in starts):
            if false and d['origin']==false[-1]['end_s']+1:
                false[-1]['end_s']=d['origin']
            else:
                false.append(dict(start_s=d['origin'],end_s=d['origin']))
    return dict(events=events,detected=sum(e['status']=='predicted' for e in events),
        missed=sum(e['status']=='missed' for e in events),
        unavailable=sum(e['status']=='unavailable' for e in events),false_alarms=false,pending=pending)

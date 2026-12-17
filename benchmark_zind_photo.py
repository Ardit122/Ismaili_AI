"""Assisted ZInD photo benchmark for Ismaili AI (academic use).
Run from project root. No new dependencies; reuse existing SVM variants and zoom picker.
Reference overlays identify targets only. Actual measurement uses manual clicks,
known wall width, and (known/optimized only) virtual camera calibration.
No full net wall area claimed: completeness of annotations is unverified.
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from benchmark_svm_photo import click_zoom
from benchmark_svm_wall_reference import wall_transform, opening_area

MODES = ('auto', 'known', 'optimized')


def evaluate(rec, wp, ops, shape, note=''):
    width = float(rec['reference_width_m'])
    K = np.asarray(rec['camera_matrix'], float)
    for mode in MODES:
        gross = H = None
        err = note
        if not note:
            try:
                H, gross = wall_transform(wp, K, shape, width, mode)
                if not np.isfinite(gross) or gross <= 0:
                    raise ValueError('Invalid wall area')
            except (ValueError, np.linalg.LinAlgError, cv2.error, OverflowError) as exc:
                err = str(exc)
                H = gross = None
        for i, opening in enumerate(rec['openings']):
            truth_w = float(rec['wall_area_m2'])
            truth_o = float(opening['area_m2'])
            row = dict(case=rec['case'], room=rec['room'], mode=mode,
                       opening_kind=opening['kind'], opening_index=opening['index'],
                       reference_width_m=width, true_wall_height_m=rec['wall_height_m'],
                       true_wall_m2=truth_w, true_opening_m2=truth_o,
                       predicted_wall_height_m='', predicted_wall_m2='', wall_error_pct='',
                       predicted_opening_m2='', opening_error_pct='', both_pass=False,
                       window_threshold_correct='', status='skipped' if note else 'failed',
                       note=err, wall_clicks=json.dumps(wp.tolist()) if wp is not None else '',
                       opening_clicks=json.dumps(ops[i].tolist()) if i < len(ops) and ops[i] is not None else '',
                       net_area_status='not verified complete')
            if H is not None:
                we = abs(gross-truth_w)/truth_w*100
                row.update(predicted_wall_height_m=gross/width, predicted_wall_m2=gross, wall_error_pct=we)
                try:
                    area = opening_area(H, ops[i])
                    oe = abs(area-truth_o)/truth_o*100
                    row.update(predicted_opening_m2=area, opening_error_pct=oe,
                               both_pass=bool(we<=9 and oe<=9), status='ok')
                    if opening['kind']=='windows':
                        row['window_threshold_correct']=bool((area>3.0)==(truth_o>3.0))
                except (ValueError, np.linalg.LinAlgError, cv2.error, OverflowError) as exc:
                    row['note']=str(exc)
            yield row


def preview(img, name):
    h,w=img.shape[:2]
    s=min(1.,1000/w,690/h)
    view=cv2.resize(img,(round(w*s),round(h*s)))
    # Extra strip; do not cover image corners.
    view=cv2.copyMakeBorder(view,36,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
    cv2.putText(view,'IDENTIFIKIM VETEM | ENTER = vazhdo | ESC = anashkalo',
                (8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    title=name+' - Identifiko murin dhe hapjen'
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            cv2.imshow(title,view)
            k=cv2.waitKey(50)&255
            if k in (10,13): return True
            if k==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: return False
    finally:
        cv2.destroyAllWindows()


def save(rows, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    exists=path.exists() and path.stat().st_size>0
    stamp=datetime.now(timezone.utc).isoformat()
    rows=[dict(timestamp_utc=stamp,**r) for r in rows]
    with path.open('a',newline='',encoding='utf-8' if exists else 'utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists: writer.writeheader()
        writer.writerows(rows)


def print_row(r):
    if r['status']=='ok':
        print(f"{r['mode']:10s} wall={r['predicted_wall_m2']:.4f} m2 (error {r['wall_error_pct']:.2f}%) | "
              f"opening={r['predicted_opening_m2']:.4f} m2 (error {r['opening_error_pct']:.2f}%) | BOTH <=9%: {r['both_pass']}")
    else:
        print(f"{r['mode']:10s} {r['status']}: {r['note']}")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepared',type=Path,default=Path('algorithm_tests/results/zind_prepared'))
    ap.add_argument('--out',type=Path,default=Path('algorithm_tests/results/zind_photo'))
    ap.add_argument('--cases',nargs='+',type=int,default=[3,5,9])
    a=ap.parse_args()
    records={r['case']:r for r in json.loads((a.prepared/'reference_labels.json').read_text(encoding='utf-8'))}
    selected=[f'case_{i:03d}' for i in dict.fromkeys(a.cases)]
    if any(c not in records for c in selected): ap.error('Unknown case ID')
    print('Rastet:', ', '.join(selected))
    print('Overlay vetem per identifikim. Kliko kufijte fizik ne foton pa konture.')
    all_rows=[]
    for name in selected:
        rec=records[name]
        print(f"\n{name} | {rec['room']} | gjeresia referente: {rec['reference_width_m']:.4f} m",flush=True)
        image=cv2.imread(str(a.prepared/'images'/f'{name}.jpg'))
        overlay=cv2.imread(str(a.prepared/'overlays'/f'{name}.jpg'))
        if image is None or overlay is None or image.shape!=overlay.shape:
            raise SystemExit(f'Missing or mismatched image/overlay: {name}')
        K=np.asarray(rec['camera_matrix'],float)
        if not np.allclose([K[0,2],K[1,2]],[(image.shape[1]-1)/2,(image.shape[0]-1)/2],atol=1):
            raise SystemExit(f'Image resolution does not match calibration: {name}')
        wp=None; ops=[]; note=''
        if not preview(overlay,name): note='Identification or visibility skipped'
        else:
            wp=click_zoom(image,name+' - MURI (jeshil ne preview)')
            if wp is None: note='Wall corners not selected'
            else:
                for o in rec['openings']:
                    pts=click_zoom(image,name+' - '+('DRITARJA' if o['kind']=='windows' else 'DERA')+' '+str(o['index']))
                    ops.append(pts)
                    if pts is None:
                        note='Opening corners not selected'; break
        rows=list(evaluate(rec,wp,ops,image.shape[:2],note))
        for r in rows: print_row(r)
        path=a.out/'photo_results.csv'; save(rows,path); all_rows.extend(rows)
        print('Saved:',path.resolve(),flush=True)
    print('\nSUMMARY (current run; skips and failures included in denominator)')
    for mode in MODES:
        rr=[r for r in all_rows if r['mode']==mode]; ok=sum(r['status']=='ok' for r in rr); passed=sum(r['both_pass'] for r in rr)
        print(f'{mode:10s} success {ok}/{len(rr)} | BOTH <=9%: {passed}/{len(rr)}')
    print('Assisted perspective crops of real panoramas; annotation-based truth; one home; no automatic detection or verified full net area.')

if __name__=='__main__': main()

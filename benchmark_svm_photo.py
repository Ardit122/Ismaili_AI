"""Ismaili AI: assisted wall/opening photo test, no projected corners as input.
Run in project root. Existing modules and database remain unchanged.
The dataset identifies the wall/opening and supplies wall width and evaluation truth.
Only manually selected image corners are passed to the measurement functions.
Known/optimized use supplied camera intrinsics; auto does not.
"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
from benchmark_svm_robustness import cases
from benchmark_svm_wall_reference import groups, wall_transform, opening_area

MODES = ('auto', 'known', 'optimized')


def click_zoom(image, title):
    """Two-stage picking: rough point then fine selection on an enlarged crop."""
    h, w = image.shape[:2]
    scale = min(1., 1100 / w, 700 / h)
    dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
    base = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA)
    pts = []
    rough = None
    roi = None
    labels = ('Lart majtas', 'Lart djathtas', 'Poshte djathtas', 'Poshte majtas')
    def mouse(event, x, y, flags, param):
        nonlocal rough, roi
        if event != cv2.EVENT_LBUTTONDOWN or len(pts) == 4:
            return
        if roi is None:
            rough = ((x+.5)*w/dw-.5, (y+.5)*h/dh-.5)
            cx, cy = map(round, rough)
            roi = (max(0,cx-55), max(0,cy-55), min(w,cx+56), min(h,cy+56))
        else:
            x0,y0,x1,y1 = roi
            zw,zh = (x1-x0)*5,(y1-y0)*5
            if 0 <= x < zw and 0 <= y < zh:
                pts.append([x0+(x+.5)/5-.5, y0+(y+.5)/5-.5])
                rough = roi = None
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    print(title + ': klik afersisht, pastaj klik sakte ne zmadhim. U=undo, R=reset, ENTER=prano, ESC=skip.', flush=True)
    try:
        while True:
            if roi is None:
                display = base.copy()
                screen = []
                for i, (x,y) in enumerate(pts):
                    p = (round((x+.5)*dw/w-.5), round((y+.5)*dh/h-.5))
                    screen.append(p)
                    cv2.circle(display,p,5,(0,0,255),-1)
                    cv2.putText(display,str(i+1),(p[0]+7,p[1]-7),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
                if len(screen)>1:
                    cv2.polylines(display,[np.array(screen,dtype=np.int32)],len(screen)==4,(0,200,255),1)
                msg = 'ENTER - prano' if len(pts)==4 else f'Pika {len(pts)+1}: {labels[len(pts)]}'
            else:
                x0,y0,x1,y1=roi
                display=cv2.resize(image[y0:y1,x0:x1],None,fx=5,fy=5,interpolation=cv2.INTER_LINEAR)
                msg=f'Pika {len(pts)+1}: klik sakte | U = prapa'
            cv2.rectangle(display,(0,0),(display.shape[1],25),(0,0,0),-1)
            cv2.putText(display,msg,(6,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(title, display)
            key = cv2.waitKey(30)&255
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                return None
            if key in (ord('u'),ord('U')):
                if roi is not None: rough=roi=None
                elif pts: pts.pop()
            if key in (ord('r'),ord('R')): pts.clear(); rough=roi=None
            if key in (10,13) and len(pts)==4:
                p=np.array(pts,dtype=float)
                # For upright wall views, the horizontal edge should point right.
                if (p[1,0] <= p[0,0] or p[2,0] <= p[3,0] or
                        not cv2.isContourConvex(p.astype(np.float32))):
                    print('Kontrollo rendin TL, TR, BR, BL. U ose R.',flush=True)
                    continue
                return p
    finally:
        cv2.destroyAllWindows()


def evaluate(wall, opening, wp, op, note=''):
    name,_,_,K,shape,width,true_wall=wall
    opening_name,kind,_,_,_,_,true_opening=opening
    for mode in MODES:
        row=dict(wall=name,opening=opening_name,kind=kind,mode=mode,
                 reference_width_m=width,true_wall_area_m2=true_wall,
                 true_opening_area_m2=true_opening,wall_points=json.dumps(wp.tolist()) if wp is not None else '',
                 opening_points=json.dumps(op.tolist()) if op is not None else '',
                 pred_wall_area_m2='',wall_error_pct='',pred_opening_area_m2='',opening_error_pct='',
                 both_pass=False,threshold_correct='',status='skipped',note=note)
        if wp is not None and op is not None:
            row['status']='failed'
            try:
                H,gross=wall_transform(wp,K,shape,width,mode)
                we=100*abs(gross-true_wall)/true_wall
                row.update(pred_wall_area_m2=gross,wall_error_pct=we)
                area=opening_area(H,op)
                oe=100*abs(area-true_opening)/true_opening
                row.update(pred_opening_area_m2=area,opening_error_pct=oe,both_pass=bool(we<=9 and oe<=9),status='ok')
                if kind=='window': row['threshold_correct']=bool((round(area,5)>3)==(round(true_opening,5)>3))
            except (ValueError,np.linalg.LinAlgError,cv2.error,OverflowError) as exc:
                row['note']=str(exc)
        yield row


def save(rows, output):
    output.mkdir(parents=True,exist_ok=True)
    path=output/'photo_results.csv'
    exists=path.exists() and path.stat().st_size>0
    stamp=datetime.now(timezone.utc).isoformat()
    rows=[dict(timestamp_utc=stamp,**r) for r in rows]
    with path.open('a',encoding='utf-8-sig' if not exists else 'utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists: writer.writeheader()
        writer.writerows(rows)
    return path


def self_test():
    K=np.array([[900.,0,639.5],[0,900.,359.5],[0,0,1.]])
    R=cv2.Rodrigues(np.array([.2,-.35,.04]))[0]
    def proj(p):
        p=np.array(p); xyz=np.c_[p,np.zeros(len(p))]@R.T+[-2.,-1.,8.]
        q=xyz@K.T; return q[:,:2]/q[:,2,None]
    wp=proj([[0,0],[5,0],[5,3],[0,3]])
    op=proj([[1,.5],[3,.5],[3,2.5],[1,2.5]])
    # Neither the GT projected points nor the opening width are usable as inputs.
    wall=('f:W1','wall',None,K,(720,1280),5.,15.)
    win=('f:W2_W1','window',None,K,(720,1280),999.,4.)
    rows=list(evaluate(wall,win,wp,op))
    assert all(r['both_pass'] and r['threshold_correct'] for r in rows),rows
    assert all(r['status']=='skipped' and not r['both_pass'] for r in evaluate(wall,win,None,None))
    print('SELF TEST OK: all 3 modes, no opening width or GT corner input; skip recorded.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',type=Path,default=Path('algorithm_tests/data/structured3d/downloads/scene_00000/scene_00000'))
    ap.add_argument('--output',type=Path,default=Path('algorithm_tests/results/svm_photo'))
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test(); return
    pairs=[(w,o) for w,os in groups(list(cases(a.scene))) for o in os]
    if not pairs: raise SystemExit('No in-frame wall-opening pairs')
    print('Candidate pairs (in frame, NOT necessarily visible):')
    for i,(w,o) in enumerate(pairs,1):
        print(f'{i:2d}. {w[0]} + {o[0].split(":",1)[1]} ({o[1]}) | wall width {w[5]:.4f} m')
    print('Use earlier overlays only to identify which wall/opening IDs correspond. Do not copy projected coordinates.')
    while True:
        selection=input('Zgjidh numrin e rastit (ENTER = perfundo): ').strip()
        if not selection: break
        if not selection.isdigit() or not 1<=int(selection)<=len(pairs):
            print('Numri nuk eshte i vlefshem.'); continue
        wall,opening=pairs[int(selection)-1]
        frame=wall[0].split(':',1)[0]
        image=cv2.imread(str(a.scene/'images'/f'{frame}.jpg'))
        if image is None or tuple(image.shape[:2])!=tuple(wall[4]): raise ValueError('Image missing or wrong size')
        print(f'Wall {wall[0]} | reference width {wall[5]:.4f} m | opening {opening[0]}')
        print('If any wall or opening corner is not visible, press ESC. Do not guess.')
        wp=click_zoom(image,'Muri '+wall[0].split(':')[1])
        op=None if wp is None else click_zoom(image,'Hapja '+opening[0].split(':')[1])
        note='Wall corners not selected' if wp is None else 'Opening corners not selected' if op is None else ''
        rows=list(evaluate(wall,opening,wp,op,note))
        for r in rows:
            if r['status']=='ok':
                print(f"{r['mode']:10s} wall={r['pred_wall_area_m2']:.4f} m2 (error {r['wall_error_pct']:.2f}%) | opening={r['pred_opening_area_m2']:.4f} m2 (error {r['opening_error_pct']:.2f}%) | BOTH <=9%: {r['both_pass']} | threshold correct: {r['threshold_correct']}")
            else: print(f"{r['mode']:10s} {r['status']}: {r['note']}")
        print('GT wall/opening:',round(wall[6],4),round(opening[6],4),'m2')
        print('Saved:',save(rows,a.output).resolve())
    print('Assisted clicks on rendered images; not automatic detection or real-photo validation. No net area, since other openings may exist. Repeated attempts are not independent.')

if __name__=='__main__': main()

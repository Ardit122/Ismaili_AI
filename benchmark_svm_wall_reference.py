"""Test Ismaili AI with ONE reference per wall, never an opening width.
Uses projected GT corners (optionally perturbed), not visual detection.
Requires the existing benchmark_svm_robustness.py and its dependencies.
"""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from benchmark_svm_robustness import cases
from svm_one_reference import calibrate, quad
from svm_geometric_test import fit_rectangle


def wall_transform(p, K, shape, width, mode):
    if mode == 'optimized':
        height, rms, fitted = fit_rectangle(p, K, width)
        dst = np.float32([[0,0],[width,0],[width,height],[0,height]])
        H = cv2.getPerspectiveTransform(fitted.astype(np.float32), dst)
    else:
        H, height, _ = calibrate(p, shape, width, mode=mode,
                                  focal_px=float((K[0,0]+K[1,1])/2) if mode=='known' else None)
    return H, width*height


def opening_area(H, points):
    p=quad(points)
    q=np.c_[p,np.ones(4)] @ H.T
    if np.any(np.abs(q[:,2])<1e-10) or np.any(q[:,2]*q[0,2]<=0):
        raise ValueError('Unstable opening projection')
    xy=q[:,:2]/q[:,2,None]
    if not np.isfinite(xy).all() or not cv2.isContourConvex(xy.astype(np.float32)):
        raise ValueError('Invalid opening polygon')
    area=float(abs(cv2.contourArea(xy.astype(np.float32))))
    if not np.isfinite(area) or area<=0: raise ValueError('Invalid opening area')
    return area


def groups(candidates):
    walls={c[0]: (c,[]) for c in candidates if c[1]=='wall'}
    for c in candidates:
        if c[1]=='wall': continue
        frame,label=c[0].split(':',1)
        parent=frame+':'+label.rsplit('_',1)[-1]
        if parent in walls: walls[parent][1].append(c)
    return [(w,o) for w,o in walls.values() if o]


def run(grouped, sigmas, trials, seed=42):
    rng=np.random.default_rng(seed)
    for wall, openings in grouped:
        case,_,uv,K,shape,width,gt_wall=wall
        for sigma in sigmas:
            for trial in range(1 if sigma==0 else trials):
                wp=uv+rng.normal(0,sigma,uv.shape)
                op=[c[2]+rng.normal(0,sigma,c[2].shape) for c in openings]
                for mode in ('auto','known','optimized'):
                    error=''; H=None; gross=None
                    try: H,gross=wall_transform(wp,K,shape,width,mode)
                    except (ValueError,np.linalg.LinAlgError,cv2.error,OverflowError) as exc: error=str(exc)
                    for c,p in zip(openings,op):
                        name,kind,_,_,_,_,gt=c
                        row=dict(wall=case,opening=name,kind=kind,sigma_px=sigma,trial=trial,mode=mode,reference_wall_width_m=width,true_wall_area_m2=gt_wall,true_opening_area_m2=gt,pred_wall_area_m2='',wall_error_pct='',pred_opening_area_m2='',opening_error_pct='',both_pass=False,threshold_correct='',status='failed',note=error)
                        if H is not None:
                            try:
                                we=100*abs(gross-gt_wall)/gt_wall
                                row.update(pred_wall_area_m2=gross,wall_error_pct=we)
                                area=opening_area(H,p)
                                oe=100*abs(area-gt)/gt
                                row.update(pred_opening_area_m2=area,opening_error_pct=oe,both_pass=bool(we<=9 and oe<=9),status='ok')
                                if kind=='window': row['threshold_correct']=bool((round(area,5)>3)==(round(gt,5)>3))
                            except (ValueError,np.linalg.LinAlgError,cv2.error,OverflowError) as exc: row['note']=str(exc)
                        yield row


def summarize(rows,sigmas):
    for sigma in sigmas:
        print(f'\nNoise sigma = {sigma:g} px')
        for mode in ('auto','known','optimized'):
            sub=[r for r in rows if r['sigma_px']==sigma and r['mode']==mode]
            ok=[r for r in sub if r['status']=='ok']; n=len(sub)
            passed=sum(r['both_pass'] for r in sub)
            wins=[r for r in sub if r['kind']=='window']
            correct=sum(r['threshold_correct'] is True for r in wins)
            mape=f'{np.mean([r["opening_error_pct"] for r in ok]):.2f}%' if ok else 'N/A'
            print(f'{mode:10s} success {len(ok)}/{n} | BOTH wall+opening <=9%: {passed}/{n} ({100*passed/n:.1f}%) | opening MAPE successful: {mape} | window threshold correct: {correct}/{len(wins)}')


def self_test():
    K=np.array([[900.,0,639.5],[0,900.,359.5],[0,0,1.]])
    R=cv2.Rodrigues(np.array([.2,-.35,.04]))[0]
    def proj(p):
        xyz=np.c_[p,np.zeros(len(p))]@R.T+[-2.,-1.,8.]
        q=xyz@K.T; return q[:,:2]/q[:,2,None]
    wall=('f:W1','wall',proj([[0,0],[5,0],[5,3],[0,3]]),K,(720,1280),5.,15.)
    win=('f:W2_W1','window',proj([[1,.5],[3,.5],[3,2.5],[1,2.5]]),K,(720,1280),999.,4.) # deliberately unusable opening width
    rows=list(run(groups([wall,win]),[0],1))
    for r in rows:
        assert r['both_pass'] and r['threshold_correct'] and abs(r['pred_opening_area_m2']-4)<1e-3,r
    summarize(rows,[0]); print('SELF TEST OK: opening width deliberately not used.')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',type=Path,default=Path('algorithm_tests/data/structured3d/downloads/scene_00000/scene_00000'))
    ap.add_argument('--output',type=Path,default=Path('algorithm_tests/results/svm_wall_reference'))
    ap.add_argument('--trials',type=int,default=10)
    ap.add_argument('--sigmas',type=float,nargs='+',default=[0,2,5])
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test(); return
    if a.trials<1 or any(not np.isfinite(x) or x<0 for x in a.sigmas): ap.error('Invalid trials/sigmas')
    sigmas=list(dict.fromkeys(a.sigmas)); grouped=groups(list(cases(a.scene)))
    if not grouped: raise SystemExit('No in-frame wall/opening pairs')
    print(f'Wall views: {len(grouped)} | wall-opening pairs: {sum(len(o) for _,o in grouped)}',flush=True)
    rows=list(run(grouped,sigmas,a.trials)); a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'wall_reference_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summarize(rows,sigmas)
    print('Output:',a.output.resolve())
    print('Projected corners may be occluded; no visual detection. Each opening uses ONLY parent wall width. No full-wall net area: other openings may be outside frame. No clipping of noisy openings; diagnostics only. Known/optimized use intrinsics. Failed fits count against pass rate.')

if __name__=='__main__': main()

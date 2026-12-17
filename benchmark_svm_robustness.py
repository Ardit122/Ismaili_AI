"""Ismaili AI: paired robustness test on projected Structured3D corners.
No image detection, no actual user-click accuracy claim. Existing files unchanged.
Requires benchmark_svm.py, svm_one_reference.py, svm_geometric_test.py and scipy.
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from benchmark_svm import plane_ids, rectangle, project
from svm_one_reference import measure
from svm_geometric_test import fit_rectangle


def objects_from_annotation(data):
    X = np.array([j['coordinate'] for j in data['junctions']], dtype=float)/1000
    room_planes = sorted({i for s in data['semantics'] if s['type'] not in ('window','door','outwall') for i in s['planeID'] if data['planes'][i]['type']=='wall'})
    openings = [(s['ID'],s['type'],np.unique(np.concatenate([plane_ids(data,i) for i in s['planeID']]))) for s in data['semantics'] if s['type'] in ('window','door')]
    for i in room_planes:
        try:
            wall = rectangle(X[plane_ids(data,i)])
        except (ValueError,IndexError):
            continue
        yield f'W{i}', 'wall', wall
        normal = np.array(data['planes'][i]['normal'],float)
        normal /= np.linalg.norm(normal)
        axis = wall[1]-wall[0]; width = np.linalg.norm(axis); axis /= width
        for sid,kind,js in openings:
            face = X[js]; face = face[np.abs((face-wall[0])@normal)<.005]
            if len(face)!=4: continue
            try: opening = rectangle(face)
            except (ValueError,IndexError): continue
            pos = (opening-wall[0])@axis
            if pos.min() < -.005 or pos.max()>width+.005 or opening[:,2].min()<wall[:,2].min()-.005 or opening[:,2].max()>wall[:,2].max()+.005: continue
            yield f'{kind[0].upper()}{sid}_W{i}',kind,opening


def cases(scene):
    data = json.loads((scene/'annotation_3d.json').read_text(encoding='utf-8'))
    meta = json.loads((scene/'meta.json').read_text(encoding='utf-8'))
    Ks = np.load(scene/'intrinsics.npy'); Es = np.load(scene/'extrinsics.npy')
    ids = meta['frame_ids']; h,w = meta['image_size']
    if len(ids)!=len(Ks) or len(ids)!=len(Es): raise ValueError('Camera count mismatch')
    objs = list(objects_from_annotation(data))
    for frame,K,E in zip(ids,Ks,Es):
        if abs(K[0,0]-K[1,1])/K[0,0]>.01 or abs(K[0,2]-(w-1)/2)>1 or abs(K[1,2]-(h-1)/2)>1 or abs(K[0,1])>1e-3: raise ValueError('Camera incompatible with baseline assumptions')
        for label,kind,points in objs:
            uv=project(points,K,E)
            if uv is None or np.any(uv<2) or np.any(uv[:,0]>w-3) or np.any(uv[:,1]>h-3): continue
            if uv[0,0]>uv[1,0]: uv=uv[[1,0,3,2]]
            if not cv2.isContourConvex(uv.astype(np.float32)) or abs(cv2.contourArea(uv.astype(np.float32)))<100: continue
            width=float(np.linalg.norm(points[1]-points[0])); height=float(np.ptp(points[:,2]))
            yield frame+':'+label,kind,uv,K,(h,w),width,width*height


def run(candidates, sigmas, trials, seed=42):
    rng=np.random.default_rng(seed)
    for case,kind,uv,K,shape,width,gt in candidates:
        for sigma in sigmas:
            for trial in range(1 if sigma==0 else trials):
                p=uv+rng.normal(0,sigma,uv.shape)
                for mode in ('auto','known','optimized'):
                    row=dict(case=case,kind=kind,sigma_px=sigma,trial=trial,mode=mode,reference_width_m=width,true_area_m2=gt,pred_area_m2='',area_error_pct='',pass_9pct=False,status='failed',note='')
                    try:
                        if mode=='optimized':
                            height,rms,_=fit_rectangle(p,K,width)
                            area=height*width
                        else:
                            area=measure(p,shape,width,mode=mode,focal_px=float((K[0,0]+K[1,1])/2) if mode=='known' else None)['gross']
                        if not np.isfinite(area) or area<=0: raise ValueError('Invalid area')
                        err=abs(area-gt)/gt*100
                        row.update(pred_area_m2=area,area_error_pct=err,pass_9pct=bool(err<=9),status='ok')
                    except (ValueError,np.linalg.LinAlgError,cv2.error,OverflowError) as exc:
                        row['note']=str(exc)
                    yield row


def summarize(rows, sigmas):
    for sigma in sigmas:
        print(f'\nNoise sigma = {sigma:g} px')
        for mode in ('auto','known','optimized'):
            sub=[r for r in rows if r['sigma_px']==sigma and r['mode']==mode]
            ok=[r for r in sub if r['status']=='ok']; passed=sum(r['pass_9pct'] for r in sub)
            errors=[r['area_error_pct'] for r in ok]
            mape=f'{np.mean(errors):.2f}%' if errors else 'N/A'
            p90=f'{np.percentile(errors,90):.2f}%' if errors else 'N/A'
            print(f'{mode:10s} success {len(ok)}/{len(sub)} | error <=9%: {passed}/{len(sub)} ({100*passed/len(sub):.1f}%) | MAPE successful: {mape} | P90 error: {p90}')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',type=Path,default=Path('algorithm_tests/data/structured3d/downloads/scene_00000/scene_00000'))
    ap.add_argument('--output',type=Path,default=Path('algorithm_tests/results/svm_robustness'))
    ap.add_argument('--trials',type=int,default=10)
    ap.add_argument('--sigmas',type=float,nargs='+',default=[0,2,5])
    a=ap.parse_args()
    if a.trials<1 or any(not np.isfinite(x) or x<0 for x in a.sigmas): ap.error('Use positive trials and nonnegative finite sigmas')
    sigmas=list(dict.fromkeys(a.sigmas)); candidates=list(cases(a.scene))
    if not candidates: raise SystemExit('No projected candidates')
    print(f'Cases: {len(candidates)} | trials per nonzero sigma: {a.trials}',flush=True)
    rows=list(run(candidates,sigmas,a.trials))
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'robustness_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summarize(rows,sigmas)
    print('\nOutput:',a.output.resolve())
    print('Synthetic noise on projected GT corners; each object uses its own known width. No actual image detection or real-photo accuracy demonstrated. Failed fits count against pass rate. Known and optimized use camera intrinsics; auto does not.')

if __name__=='__main__': main()

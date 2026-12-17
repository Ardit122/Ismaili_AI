"""Structured3D geometry benchmark for Ismaili AI.
Projected corners are ground-truth assistance, NOT automatic image detection.
Usage: python benchmark_svm.py [--scene PATH] [--manual FRAME:ID]
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from svm_one_reference import measure, click_quad


def plane_ids(data, plane):
    rows = np.flatnonzero(np.asarray(data['planeLineMatrix'][plane], dtype=bool))
    return np.flatnonzero(np.asarray(data['lineJunctionMatrix'], dtype=bool)[rows].any(axis=0))


def rectangle(points):
    # Vertical rectangular plane: derive opposite top/bottom endpoints.
    lo, hi = points[:, 2].min(), points[:, 2].max()
    if hi-lo < .05:
        raise ValueError('Not vertical')
    top = points[np.isclose(points[:, 2], hi, atol=.001)]
    bottom = points[np.isclose(points[:, 2], lo, atol=.001)]
    d = np.linalg.norm(top[:, None, :2]-top[None, :, :2], axis=2)
    i,j = np.unravel_index(d.argmax(), d.shape)
    a,b = top[i],top[j]
    c = bottom[np.argmin(np.linalg.norm(bottom[:, :2]-b[:2],axis=1))]
    e = bottom[np.argmin(np.linalg.norm(bottom[:, :2]-a[:2],axis=1))]
    if d[i,j] < .05 or max(np.linalg.norm(c[:2]-b[:2]), np.linalg.norm(e[:2]-a[:2])) > .005:
        raise ValueError('Not rectangular')
    return np.array([a,b,c,e])


def project(points,K,E):
    camera = points @ E[:3,:3].T + E[:3,3]
    if np.any(camera[:,2] <= .05):
        return None
    q = camera @ K.T
    return q[:,:2]/q[:,2,None]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene', type=Path, default=Path('algorithm_tests/data/structured3d/downloads/scene_00000/scene_00000'))
    ap.add_argument('--output', type=Path, default=Path('algorithm_tests/results/svm_diagnostic'))
    ap.add_argument('--manual', help='Example frame_000005:W10; choose a verified overlay candidate')
    ap.add_argument('--convention', choices=['w2c','c2w'], default='w2c')
    a=ap.parse_args();
    if not a.manual: ap.error('Diagnostic mode requires --manual FRAME:ID')
    p=a.scene; a.output.mkdir(parents=True,exist_ok=True)
    data=json.loads((p/'annotation_3d.json').read_text(encoding='utf-8'))
    meta=json.loads((p/'meta.json').read_text(encoding='utf-8'))
    Ks=np.load(p/'intrinsics.npy'); Es=np.load(p/'extrinsics.npy')
    ids=meta['frame_ids']; assert len(ids)==len(Ks)==len(Es)
    X=np.array([j['coordinate'] for j in data['junctions']],dtype=float)/1000
    # Opening volumes include two faces; find the face on each room wall.
    room_planes=sorted({i for s in data['semantics'] if s['type'] not in ('window','door','outwall') for i in s['planeID'] if data['planes'][i]['type']=='wall'})
    openings=[(s['ID'],s['type'],np.unique(np.concatenate([plane_ids(data,i) for i in s['planeID']]))) for s in data['semantics'] if s['type'] in ('window','door')]
    objects=[]
    for i in room_planes:
        pts=X[plane_ids(data,i)]
        try: wall=rectangle(pts)
        except (ValueError,IndexError): continue
        objects.append((f'W{i}','wall',wall))
        normal=np.array(data['planes'][i]['normal'],float); normal/=np.linalg.norm(normal)
        for sid,kind,js in openings:
            face=X[js]; face=face[np.abs((face-wall[0])@normal)<.005]
            if len(face)!=4: continue
            try: opening=rectangle(face)
            except (ValueError,IndexError): continue
            axis=wall[1]-wall[0]; width=np.linalg.norm(axis); axis/=width
            pos=(opening-wall[0])@axis
            if pos.min() < -.005 or pos.max()>width+.005 or opening[:,2].min()<wall[:,2].min()-.005 or opening[:,2].max()>wall[:,2].max()+.005: continue
            objects.append((f'{kind[0].upper()}{sid}_W{i}',kind,opening))
    rows=[]; count=0; manual_found=False
    for frame,K,E in zip(ids,Ks,Es):
        if a.convention=='c2w': E=np.linalg.inv(E)
        image=cv2.imread(str(p/'images'/f'{frame}.jpg'))
        if image is None: raise FileNotFoundError(frame)
        h,w=image.shape[:2]
        if list(meta['image_size']) != [h,w]: raise ValueError('Image size mismatch')
        # Existing SVM assumes centered principal point, nearly square pixels.
        if abs(K[0,0]-K[1,1])/K[0,0]>.01 or abs(K[0,2]-(w-1)/2)>1 or abs(K[1,2]-(h-1)/2)>1 or abs(K[0,1])>1e-3:
            raise ValueError('Camera does not match current SVM assumptions')
        overlay=image.copy()
        for label,kind,points in objects:
            uv=project(points,K,E)
            if uv is None or np.any(uv<2) or np.any(uv[:,0]>w-3) or np.any(uv[:,1]>h-3): continue
            if uv[0,0]>uv[1,0]: uv=uv[[1,0,3,2]]
            if not cv2.isContourConvex(uv.astype(np.float32)) or abs(cv2.contourArea(uv.astype(np.float32)))<100: continue
            width=float(np.linalg.norm(points[1]-points[0])); height=float(points[:,2].max()-points[:,2].min())
            gt=width*height; case=f'{frame}:{label}'; count+=1
            color={'wall':(60,210,60),'window':(255,180,0),'door':(0,180,255)}[kind]
            q=np.rint(uv).astype(np.int32)
            cv2.polylines(overlay,[q],True,color,2,cv2.LINE_AA)
            x,y=q[0]; cv2.putText(overlay,label,(int(x),max(14,int(y)-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2,cv2.LINE_AA)
            if a.manual and a.manual!=case: continue
            if a.manual:
                manual_found=True
                print(f'{case}: known width {width:.4f} m. Select actual visible corners only; ESC if not visible.')
                gt_uv=uv.copy()
                uv=click_quad(image,'Select '+label)
                distances=np.linalg.norm(uv-gt_uv,axis=1)
                diagnostic=image.copy()
                for points,color,tag in [(gt_uv,(0,255,255),'GT'),(uv,(0,0,255),'CLICK')]:
                    ip=np.rint(points).astype(np.int32)
                    cv2.polylines(diagnostic,[ip],True,color,2,cv2.LINE_AA)
                    for n,(x,y) in enumerate(ip,1):
                        cv2.circle(diagnostic,(x,y),4,color,-1)
                        cv2.putText(diagnostic,f'{tag}{n}',(x+6,max(15,y+(15 if tag=='CLICK' else -8))),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
                debug_file=a.output/f'{frame}_{label}_diagnostic.jpg'
                cv2.imwrite(str(debug_file),diagnostic)
                print('GT corners (px):',np.round(gt_uv,2).tolist())
                print('Clicked corners (px):',np.round(uv,2).tolist())
                print('Corner distances (px):',np.round(distances,2).tolist())
                print('Diagnostic image:',debug_file.resolve())
            for mode in ('auto','known'):
                row=dict(case=case,kind=kind,mode=mode,source='manual' if a.manual else 'projected_GT',reference_width_m=width,true_height_m=height,true_area_m2=gt,pred_height_m='',pred_area_m2='',area_error_pct='',status='',note='')
                try:
                    r=measure(uv,image.shape,width,mode=mode,focal_px=float((K[0,0]+K[1,1])/2) if mode=='known' else None)
                    row.update(pred_height_m=r['height'],pred_area_m2=r['gross'],area_error_pct=abs(r['gross']-gt)/gt*100,status='ok')
                except (ValueError,np.linalg.LinAlgError) as exc:
                    row.update(status='failed',note=str(exc))
                if a.manual:
                    row.update(gt_corners_px=json.dumps(gt_uv.tolist()),clicked_corners_px=json.dumps(uv.tolist()),corner_errors_px=json.dumps(distances.tolist()),camera_focal_px=float((K[0,0]+K[1,1])/2))
                    if row['status']=='ok':
                        row['estimated_focal_px']=r['focal_px']
                    else:
                        row['estimated_focal_px']=''
                    print(f"{mode}: true area={gt:.4f} m2 | predicted area={row['pred_area_m2']} | error={row['area_error_pct']} | status={row['status']}")
                rows.append(row)
        cv2.imwrite(str(a.output/f'{frame}_overlay.jpg'),overlay)
    if a.manual and not manual_found: raise SystemExit('Case not found. Check overlay and CSV.')
    if not rows: raise SystemExit('No in-frame projected candidates. Check camera convention.')
    name='manual_results.csv' if a.manual else 'projected_results.csv'
    with (a.output/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(f'Frames: {len(ids)} | in-frame candidates: {count}')
    for mode in ('auto','known'):
        sub=[r for r in rows if r['mode']==mode]; ok=[r for r in sub if r['status']=='ok']; passed=sum(r['area_error_pct']<=9 for r in ok)
        print(f'{mode}: success {len(ok)}/{len(sub)} | error <=9%: {passed}/{len(sub)} | MAPE successful: '+(f"{np.mean([r['area_error_pct'] for r in ok]):.3f}%" if ok else 'N/A'))
    print('Output:',a.output.resolve())
    print('Projected GT corners may be occluded. Inspect overlays; no image detection or real-photo accuracy demonstrated.')

if __name__=='__main__': main()

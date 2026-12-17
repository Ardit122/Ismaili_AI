"""Ismaili AI: independent diagnostic of calibrated rectangle fitting.
Run from the project root. Does not modify existing algorithms or database.
Requires numpy, opencv-python, scipy. Ground truth is used only for evaluation.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares

CLICKS = np.array([[293.33,384.0],[352.0,396.8],[341.33,636.8],[279.47,666.67]])
WIDTH = 0.5788109
TRUE_HEIGHT = 1.2
FRAME = 'frame_000005'


def fit_rectangle(p, K, width):
    p = np.asarray(p, dtype=float)
    K = np.asarray(K, dtype=float)
    if p.shape != (4,2) or not np.isfinite(p).all() or not cv2.isContourConvex(p.astype('float32')) or abs(cv2.contourArea(p.astype('float32'))) < 25:
        raise ValueError('Select four distinct corners in TL, TR, BR, BL order.')
    if K.shape != (3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1],width)<=0:
        raise ValueError('Invalid calibration or reference width.')
    norm = cv2.undistortPoints(p.reshape(-1,1,2), K, None).reshape(-1,2)
    H = cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),norm.astype('float32'))
    a,b,c = H.T
    na,nb = np.linalg.norm(a),np.linalg.norm(b)
    if min(na,nb)<1e-10: raise ValueError('Degenerate homography')
    R = np.column_stack([a/na,b/nb,np.cross(a/na,b/nb)])
    U,_,Vt = np.linalg.svd(R)
    R=U@np.diag([1.,1.,np.linalg.det(U@Vt)])@Vt
    r=cv2.Rodrigues(R)[0].ravel(); t=c*width/na
    h0=width*nb/na
    def points(h): return np.array([[0.,0.,0.],[width,0.,0.],[width,h,0.],[0.,h,0.]])
    def repro(q):
        return cv2.projectPoints(points(np.exp(q[6])),q[:3],q[3:6],K,None)[0].reshape(-1,2)
    def residual(q): return (repro(q)-p).ravel()
    # Bounds only avoid numerical overflow, not a dataset-specific height prior.
    lo=np.r_[np.full(6,-np.inf),np.log(width*1e-4)]
    hi=np.r_[np.full(6,np.inf),np.log(width*1e4)]
    q0=np.r_[r,t,np.clip(np.log(h0),lo[6]+1e-6,hi[6]-1e-6)]
    result=least_squares(residual,q0,bounds=(lo,hi),max_nfev=300)
    q=result.x; h=float(np.exp(q[6])); R=cv2.Rodrigues(q[:3])[0]
    z=(points(h)@R.T+q[3:6])[:,2]
    if not result.success or np.min(z)<=0 or not np.isfinite(h):
        raise ValueError('No valid positive-depth rectangle fit')
    fitted=repro(q); rms=float(np.sqrt(np.mean(np.sum((fitted-p)**2,axis=1))))
    return h,rms,fitted


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene',type=Path,default=Path('algorithm_tests/data/structured3d/downloads/scene_00000/scene_00000'))
    ap.add_argument('--demo',action='store_true',help='Approximate camera from frame 0, not the actual frame 5 calibration')
    ap.add_argument('--samples',type=int,default=100)
    ap.add_argument('--sigma',type=float,default=2.,help='Assumed pixel noise standard deviation for sensitivity analysis')
    a=ap.parse_args()
    if a.samples<0 or a.sigma<0: ap.error('Nonnegative samples and sigma required')
    if a.demo:
        K=np.array([[762.72,0,639.5],[0,762.72,359.5],[0,0,1.]])
        print('DEMO: approximate frame 0 camera; not verified frame 5 intrinsics.')
    else:
        meta=json.loads((a.scene/'meta.json').read_text(encoding='utf-8'))
        idx=meta['frame_ids'].index(FRAME)
        K=np.load(a.scene/'intrinsics.npy')[idx].astype(float)
        if list(meta['image_size'])!=[720,1280]: raise ValueError('Stored clicks require original 1280x720 image')
    print('Frame:',FRAME,'| opening: W7_W11')
    print('Camera K:\n',K)
    print('Reference width:',WIDTH,'m | original user clicks:',CLICKS.tolist())
    h,rms,fit=fit_rectangle(CLICKS,K,WIDTH)
    gt=WIDTH*TRUE_HEIGHT; area=WIDTH*h; err=abs(area-gt)/gt*100
    print(f'Estimated height: {h:.6f} m')
    print(f'Estimated area: {area:.6f} m2 | GT: {gt:.6f} m2')
    print(f'Area error: {err:.3f}% | 100-error: {100-err:.3f}%')
    print(f'Reprojection RMS: {rms:.3f} px (not real-world accuracy)')
    rng=np.random.default_rng(42); areas=[]; failed=0
    for _ in range(a.samples):
        try:
            hh,_,_=fit_rectangle(CLICKS+rng.normal(0,a.sigma,CLICKS.shape),K,WIDTH)
            areas.append(WIDTH*hh)
        except (ValueError, np.linalg.LinAlgError,cv2.error): failed+=1
    if areas:
        low,high=np.percentile(areas,[5,95]); print(f'Pixel-noise sensitivity (sigma={a.sigma:g}px, {len(areas)}/{a.samples} fits): P5-P95 {low:.6f} to {high:.6f} m2')
        print('This is a simulated sensitivity range, not a validated confidence interval.')
    if failed: print('Failed sensitivity fits:',failed)
    print('One assisted window test on a synthetic rendered image; reference is its own width. No general or real-photo accuracy proven.')

if __name__=='__main__': main()

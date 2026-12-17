"""Ismaili AI - one-reference planar measurement, prototype.
Requires numpy and opencv-python (desktop GUI for photo mode).
The known reference is the full horizontal width of a rectangular wall.
No target height is used in measurement. Camera: square pixels, zero skew,
principal point at image centre; image must be undistorted and uncropped.
"""
import argparse
import math
from pathlib import Path
import cv2
import numpy as np

UNIT = np.array([[0,0],[1,0],[1,1],[0,1]], dtype=np.float32)


def quad(points):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4,2) or not np.isfinite(p).all():
        raise ValueError('Duhen kater pika te vlefshme.')
    if not cv2.isContourConvex(p.astype(np.float32)) or abs(cv2.contourArea(p.astype(np.float32))) < 25:
        raise ValueError('Cepat nuk formojne nje katerkendesh te vlefshem.')
    return p


def project(H, p):
    p = np.asarray(p, dtype=float)
    q = np.c_[p, np.ones(len(p))] @ H.T
    if np.any(np.abs(q[:,2]) < 1e-10):
        raise ValueError('Transformim i paqendrueshem.')
    return q[:,:2] / q[:,2,None]


def calibrate(corners, shape, width_m, mode='auto', focal_px=None):
    p = quad(corners)
    if not np.isfinite(width_m) or width_m <= 0:
        raise ValueError('Gjeresia referente duhet te jete pozitive.')
    ih, iw = shape[:2]
    scale = max(iw, ih)
    cx, cy = (iw-1)/2, (ih-1)/2
    N = np.array([[1/scale,0,-cx/scale],[0,1/scale,-cy/scale],[0,0,1.]])
    H = cv2.getPerspectiveTransform(UNIT, project(N,p).astype(np.float32))
    a, b = H[:,0], H[:,1]
    if mode == 'frontal':
        # Approximation only: front-facing, equal pixel scale in both axes.
        sides = np.roll(p,-1,axis=0)-p
        lengths = np.linalg.norm(sides,axis=1)
        parallel = max(abs(lengths[0]-lengths[2])/max(lengths[0],lengths[2]),
                       abs(lengths[1]-lengths[3])/max(lengths[1],lengths[3]))
        cosine = max(abs(np.dot(sides[i],sides[(i+1)%4]))/(lengths[i]*lengths[(i+1)%4]) for i in range(4))
        if parallel > .04 or cosine > .08:
            raise ValueError('Fotoja nuk duket mjaftueshem frontale. Perdorni auto ose kalibrimin e kameres.')
        ratio = (lengths[1]+lengths[3])/(lengths[0]+lengths[2])
        f = None
    else:
        if mode == 'auto':
            denom = a[2]*b[2]
            if abs(denom) < 1e-6:
                raise ValueError('Perspektiva nuk mjafton per te gjetur fokusin. Perdorni fokus te kalibruar ose foto vertet frontale.')
            f2 = -np.dot(a[:2],b[:2])/denom
            if not np.isfinite(f2) or f2 <= 0:
                raise ValueError('Kalibrimi automatik deshtoi. Kontrolloni cepat ose jepni fokusin e kameres.')
            f = math.sqrt(f2)
            if not .2 <= f <= 5:
                raise ValueError('Fokusi i vleresuar nuk eshte bindes. Duhet kalibrim shtese.')
        elif mode == 'known':
            if focal_px is None or not np.isfinite(focal_px) or focal_px <= 0:
                raise ValueError('Vendos fokusin e kalibruar ne piksele.')
            f = focal_px/scale
        else:
            raise ValueError('Mode i panjohur.')
        Kinv = np.diag([1/f,1/f,1.])
        u,v = Kinv@a,Kinv@b
        nu,nv = np.linalg.norm(u),np.linalg.norm(v)
        cosine = abs(np.dot(u,v))/(nu*nv)
        if cosine > .08:
            raise ValueError('Gjeometria nuk perputhet me murin drejtkendor dhe kalibrimin.')
        ratio = nv/nu
    height = width_m*ratio
    if not np.isfinite(height) or height <= 0:
        raise ValueError('Lartesia e vleresuar nuk eshte e vlefshme.')
    metric = np.diag([width_m,height,1.]) @ np.linalg.inv(H) @ N
    return metric, height, None if f is None else f*scale


def measure(corners, shape, width_m, openings=(), mode='auto', focal_px=None):
    H, height, focus = calibrate(corners, shape, width_m, mode, focal_px)
    gross = width_m*height
    results=[]
    polygons=[]
    for kind, points in openings:
        if kind not in ('window','door'):
            raise ValueError('Lloji duhet te jete window ose door.')
        q=project(H,quad(points))
        if np.any(q < -.02) or np.any(q[:,0] > width_m+.02) or np.any(q[:,1] > height+.02):
            raise ValueError('Hapja del jashte murit. Zgjidhni cepat ne te njejtin plan.')
        q[:,0]=np.clip(q[:,0],0,width_m)
        q[:,1]=np.clip(q[:,1],0,height)
        q32=q.astype(np.float32)
        if not cv2.isContourConvex(q32):
            raise ValueError('Hapja nuk eshte e vlefshme.')
        for other in polygons:
            overlap,_=cv2.intersectConvexConvex(q32,other)
            if overlap > .0001:
                raise ValueError('Hapjet mbivendosen.')
        polygons.append(q32)
        sides=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
        area=float(abs(cv2.contourArea(q32)))
        if area <= 0:
            raise ValueError('Siperfaqja e hapjes nuk eshte pozitive.')
        # Round only to suppress floating point error at the strict 3 m2 boundary.
        area=round(area,5)
        results.append(dict(kind=kind,width=(sides[0]+sides[2])/2,height=(sides[1]+sides[3])/2,area=area,
                            deduct=kind=='window' and area>3,review=kind=='window' and 2.73<=area<=3.27))
    actual=gross-sum(r['area'] for r in results)
    billing=gross-sum(r['area'] for r in results if r['deduct'])
    if actual < -1e-4:
        raise ValueError('Hapjet tejkalojne murin.')
    return dict(width=width_m,height=height,gross=gross,actual=max(0,actual),billing=billing,openings=results,focal_px=focus)


def click_quad(image, title):
    ih,iw=image.shape[:2]
    s=min(1.,1200/iw,760/ih)
    dw,dh=max(1,round(iw*s)),max(1,round(ih*s))
    preview=cv2.resize(image,(dw,dh))
    pts=[]
    def on_click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and len(pts)<4:
            pts.append((x,y))
    cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title,on_click)
    print(title,': lart majtas, lart djathtas, poshte djathtas, poshte majtas. ENTER / R / ESC')
    try:
        while True:
            frame=preview.copy()
            for i,(x,y) in enumerate(pts):
                cv2.circle(frame,(x,y),5,(0,0,255),-1)
                cv2.putText(frame,str(i+1),(x+8,y-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
            if len(pts)>1:
                cv2.polylines(frame,[np.array(pts,dtype=np.int32)],len(pts)==4,(0,255,255),2)
            cv2.imshow(title,frame)
            key=cv2.waitKey(30)&255
            if key in (ord('r'),ord('R')): pts.clear()
            if key==27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                raise SystemExit('Testi u anulua.')
            if key in (10,13) and len(pts)==4:
                return np.array(pts,dtype=float)*[iw/dw,ih/dh]
    finally:
        cv2.destroyAllWindows()


def self_test():
    shape=(1000,1500)
    f=1100.
    K=np.array([[f,0,749.5],[0,f,499.5],[0,0,1.]])
    W,h=5.2,2.95
    wall=np.array([[0,0],[W,0],[W,h],[0,h]])
    win=np.array([[.5,.3],[2.5,.3],[2.5,2.3],[.5,2.3]])
    door=np.array([[3.7,.8],[4.6,.8],[4.6,2.9],[3.7,2.9]])
    exact3=np.array([[.5,.5],[2,.5],[2,2.5],[.5,2.5]])
    for angle in [(0.18,-.28,.03),(.3,.35,-.08),(-.2,.4,.1)]:
        R,_=cv2.Rodrigues(np.array(angle))
        P=K@np.column_stack((R[:,0],R[:,1],np.array([-2.5,-1.4,8.])))
        corners=project(P,wall)
        r=measure(corners,shape,W,[('window',project(P,win)),('door',project(P,door))])
        assert abs(r['height']-h)<.0001 and abs(r['gross']-15.34)<.001
        assert abs(r['actual']-9.45)<.001 and abs(r['billing']-11.34)<.001
        print(f"AUTO {angle}: height={r['height']:.4f} m, gross={r['gross']:.4f}, window={r['openings'][0]['area']:.4f}, billing={r['billing']:.4f} m2")
    r=measure(corners,shape,W,[('window',project(P,exact3))],mode='known',focal_px=f)
    assert not r['openings'][0]['deduct']
    front=wall*150+[250,150]
    r=measure(front,shape,W,mode='frontal')
    assert abs(r['height']-h)<.0001
    print('TESTS OK: 3 perspective views, known focal / 3 m2 threshold, frontal approximation.')
    print('Synthetic exact points only; NOT a real-photo accuracy result.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',nargs='?')
    parser.add_argument('--width',type=float)
    parser.add_argument('--windows',type=int,default=0)
    parser.add_argument('--doors',type=int,default=0)
    parser.add_argument('--mode',choices=['auto','known','frontal'],default='auto')
    parser.add_argument('--focal-px',type=float)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test();return
    if not args.image or args.width is None or min(args.windows,args.doors)<0:
        parser.error('Provide image, --width and nonnegative opening counts; or --self-test.')
    image=cv2.imread(str(Path(args.image)))
    if image is None: raise SystemExit('Fotografia nuk u gjet ose nuk u lexua.')
    try:
        wall=click_quad(image,'Muri')
        # Check before selecting openings.
        calibrate(wall,image.shape,args.width,args.mode,args.focal_px)
        openings=[]
        for kind,count,label in [('window',args.windows,'Dritarja'),('door',args.doors,'Dera')]:
            for i in range(count): openings.append((kind,click_quad(image,f'{label} {i+1}')))
        r=measure(wall,image.shape,args.width,openings,args.mode,args.focal_px)
    except ValueError as e:
        raise SystemExit(f'Matja nuk u krye: {e}')
    print('\nISMAILI AI - SVM (vleresim, jo matje e garantuar)')
    print('Mode:',args.mode,'| Fokusi px:',r['focal_px'])
    for key,label in [('width','Gjeresia referente'),('height','Lartesia e vleresuar'),('gross','Siperfaqja bruto'),('actual','Siperfaqja per materiale'),('billing','Siperfaqja per faturim')]:
        print(f'{label}: {r[key]:.3f} '+('m' if key in ('width','height') else 'm2'))
    for i,o in enumerate(r['openings'],1):
        print(f"{i}. {o['kind']}: {o['width']:.3f} x {o['height']:.3f} m | {o['area']:.3f} m2 | zbritje faturimi: {o['deduct']}")
        if o['review']: print('  Afer 3 m2: verifikoni me meter para faturimit.')
    print('Supozime: mur drejtkendor, foto pa deformime, hapje ne te njejtin plan. Kontrolloni matjet reale.')

if __name__=='__main__': main()

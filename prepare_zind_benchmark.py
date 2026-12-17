"""Prepare perspective views and separate reference labels for academic ZInD evaluation.
Run from Ismaili_AI or pass --tour path. No changes to existing algorithms.
Projection convention: Zillow/zind code/transformations.py, render.py.
"""
import argparse, csv, json, math
from pathlib import Path
import cv2
import numpy as np

W,H=1280,960

def quad(a,b,lo,hi):
    return np.array([[*a,hi],[*b,hi],[*b,lo],[*a,lo]],float)

def camera(yaw,pitch,fov):
    forward=np.array([-math.sin(yaw)*math.cos(pitch),math.cos(yaw)*math.cos(pitch),math.sin(pitch)])
    right=np.array([-math.cos(yaw),-math.sin(yaw),0.])
    down=np.cross(forward,right)*-1  # right x forward = down (world z up)
    R=np.stack([right,down,forward])
    f=W/2/math.tan(math.radians(fov)/2)
    K=np.array([[f,0,(W-1)/2],[0,f,(H-1)/2],[0,0,1.]])
    return R,K

def project(q,R,K):
    c=q@R.T
    if np.any(c[:,2]<=1e-6): return None
    uv=c@K.T; uv=uv[:,:2]/uv[:,2:]
    return uv if np.isfinite(uv).all() else None

def ordered(q):
    # first two are top corners; last two bottom corners, opposite order.
    return q if q[0,0]<q[1,0] else q[[1,0,3,2]]

def inside(q,margin=30):
    return q is not None and np.all(q[:,0]>=margin) and np.all(q[:,0]<W-margin) and np.all(q[:,1]>=margin) and np.all(q[:,1]<H-margin)

def render(img,R,K):
    h,w=img.shape[:2]
    yy,xx=np.mgrid[:H,:W].astype(np.float32)
    rays=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],axis=-1)@R
    theta=np.arctan2(-rays[:,:,0],rays[:,:,1]); phi=np.arctan2(rays[:,:,2],np.hypot(rays[:,:,0],rays[:,:,1]))
    mx=((theta+np.pi)/(2*np.pi)*(w-1)).astype(np.float32)
    my=((.5-phi/np.pi)*(h-1)).astype(np.float32)
    return cv2.remap(img,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)

def openings_for_wall(layout,a,b,floor,ceil):
    v=b-a; length=np.linalg.norm(v); out=[]
    for kind in ('windows','doors','openings'):
        entries=layout.get(kind,[])
        if len(entries)%3: raise ValueError('Malformed opening triples')
        for i in range(0,len(entries),3):
            p,q=np.array(entries[i:i+2],float); lo,hi=entries[i+2]
            t=np.array([(p-a)@v,(q-a)@v])/length**2
            distance=np.linalg.norm(np.array([p,q])-(a+t[:,None]*v),axis=1)
            if max(distance)>0.035 or min(t)<-0.025 or max(t)>1.025: continue
            if kind=='openings': return None # artificial divisions not treated as doors
            if not (floor-.04<=lo<hi<=ceil+.04): return None
            out.append((kind,i//3,quad(p,q,lo,hi),float(np.linalg.norm(q-p)),float(hi-lo)))
    return out

def annotate(img,q,ops,case):
    im=img.copy()
    def draw(points,color,label):
        p=np.rint(points).astype(np.int32)
        cv2.polylines(im,[p],True,color,3,cv2.LINE_AA)
        cv2.putText(im,label,tuple(p[0]+[5,-8]),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
        for i,(x,y) in enumerate(p):
            cv2.circle(im,(x,y),5,color,-1); cv2.putText(im,str(i+1),(x+8,y+20),0,.6,color,2)
    draw(q,(0,220,0),'WALL')
    for op in ops: draw(np.array(op['corners_px']),(255,200,0) if op['kind']=='windows' else (0,165,255),op['kind']+' '+str(op['index']))
    cv2.putText(im,case+' | GT overlay: identification only',(15,28),0,.7,(255,255,255),2)
    return im

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--tour',type=Path,default=Path('algorithm_tests/data/zind/sample_tour/000')); ap.add_argument('--out',type=Path,default=Path('algorithm_tests/results/zind_prepared')); ap.add_argument('--max-views',type=int,default=40); args=ap.parse_args()
    d=json.loads((args.tour/'zind_data.json').read_text(encoding='utf-8')); out=args.out
    for sub in ('images','overlays'): (out/sub).mkdir(parents=True,exist_ok=True)
    labels=[]; rejected=[]; thumbnails=[]; considered=0
    for fid,rooms in d['merger'].items():
      fs=d['scale_meters_per_coordinate'].get(fid)
      for rid,parts in rooms.items():
       for pid,panos in parts.items():
        for pano_id,p in panos.items():
         if len(labels)>=args.max_views: break
         if not fs or not all(p.get(k) for k in ('is_primary','is_inside','is_ceiling_flat')): continue
         trans=p.get('floor_plan_transformation',{}); scale=float(fs)*float(trans.get('scale',0))
         if scale<=0: continue
         layout=p.get('layout_raw',{}); verts=np.asarray(layout.get('vertices',[]),float)
         if verts.ndim!=2 or len(verts)<3: continue
         floor=-float(p['camera_height']); ceil=float(p['ceiling_height'])+floor
         if ceil<=floor: continue
         img=cv2.imread(str(args.tour/p['image_path']))
         if img is None or abs(img.shape[1]/img.shape[0]-2)>0.01: continue
         for j,(a,b) in enumerate(zip(verts,np.roll(verts,-1,axis=0))):
          if len(labels)>=args.max_views: break
          width=np.linalg.norm(b-a)
          if width<.1: continue
          considered+=1; name=f'{fid}_{rid}_{pid}_{pano_id}_w{j:02d}'
          ops=openings_for_wall(layout,a,b,floor,ceil)
          if not ops: rejected.append((name,'no annotated door/window or artificial/invalid opening')); continue
          q=quad(a,b,floor,ceil); mid=(a+b)/2; yaw=math.atan2(-mid[0],mid[1]); pitch=math.atan2((floor+ceil)/2,np.linalg.norm(mid))
          chosen=None
          for fov in (75,90,105):
           R,K=camera(yaw,pitch,fov); uv=project(q,R,K)
           opuv=[project(op[2],R,K) for op in ops]
           if inside(uv) and all(inside(u) for u in opuv) and cv2.contourArea(uv.astype(np.float32))>10000:
            chosen=(R,K,ordered(uv),[ordered(u) for u in opuv],fov); break
          if chosen is None: rejected.append((name,'wall/openings do not fit within <=105 deg HFOV')); continue
          R,K,uv,opuv,fov=chosen
          image=render(img,R,K); case=f'case_{len(labels)+1:03d}'
          wall_area=float(width*(ceil-floor)*scale**2)
          olist=[]
          for (kind,idx,_,ow,oh),corners in zip(ops,opuv):
           olist.append(dict(kind=kind,index=idx,width_m=ow*scale,height_m=oh*scale,area_m2=ow*oh*scale**2,corners_px=corners.tolist()))
          record=dict(case=case,source=name,room=p.get('label',''),panorama=p['image_path'],hfov_deg=fov,camera_matrix=K.tolist(),reference_width_m=float(width*scale),wall_height_m=(ceil-floor)*scale,wall_area_m2=wall_area,wall_corners_px=uv.tolist(),openings=olist,visibility='UNVERIFIED',net_area_status='not verified complete')
          overlay=annotate(image,uv,olist,case)
          for sub,im in [('images',image),('overlays',overlay)]:
           if not cv2.imwrite(str(out/sub/(case+'.jpg')),im): raise IOError('Cannot write image')
          labels.append(record); thumbnails.append(cv2.resize(overlay,(320,240)))
    (out/'reference_labels.json').write_text(json.dumps(labels,indent=2),encoding='utf-8')
    with (out/'cases.csv').open('w',newline='',encoding='utf-8') as f:
        fields=['case','room','panorama','reference_width_m','wall_height_m','wall_area_m2','visibility']; wr=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); wr.writeheader(); wr.writerows(labels)
    with (out/'rejected.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.writer(f); wr.writerow(['source','reason']); wr.writerows(rejected)
    for start in range(0,len(thumbnails),12):
        page=thumbnails[start:start+12]; canvas=np.zeros((math.ceil(len(page)/3)*240,960,3),np.uint8)
        for i,img in enumerate(page): canvas[i//3*240:(i//3+1)*240,i%3*320:(i%3+1)*320]=img
        cv2.imwrite(str(out/f'contact_{start//12+1:02d}.jpg'),canvas)
    print(f'Wall candidates considered: {considered} | prepared: {len(labels)} | rejected: {len(rejected)}')
    print('Windows:',sum(o['kind']=='windows' for r in labels for o in r['openings']),'Doors:',sum(o['kind']=='doors' for r in labels for o in r['openings']))
    print('Output:',out.resolve()); print('Candidate views only: visual alignment and visibility NOT verified. Reference dimensions from annotations, not independent tape measurements.')

if __name__=='__main__': main()

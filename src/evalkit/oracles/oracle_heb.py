# EVALUATION ONLY: independent oracle on Test sources (plain sqlite3/json/rasterio; shares no code with qaloop/citytools). Never train or tune a model on it.
# independent oracle: plain rasterio + shapely, no qaloop/citytools
import json, numpy as np, rasterio, laspy, csv
from shapely.geometry import shape, Point
from shapely import contains_xy, prepared
R='data/raw/sources/'
areas={f['properties']['name']:shape(f['geometry']) for f in json.load(open(R+'SRC_157f7bbe36d1__StudyAreas.geojson'))['features']}
dsm=rasterio.open(R+'SRC_6341327af7f5__surface.tif'); dtm=rasterio.open(R+'SRC_d6fbb6c886a0__terrain.tif')
a=dsm.read(1).astype('float64'); b=dtm.read(1).astype('float64')
va=np.ones(a.shape,bool) if dsm.nodata is None else a!=dsm.nodata
vb=np.ones(b.shape,bool) if dtm.nodata is None else b!=dtm.nodata
va&=np.isfinite(a); vb&=np.isfinite(b)
valid=va&vb; diff=a-b
T=dsm.transform; H,W=a.shape
px=abs(T.a)*abs(T.e)
cols=np.arange(W); rows=np.arange(H)
def mask(poly):
    x0,y0,x1,y1=poly.bounds
    c0=max(int((x0-T.c)//T.a)-1,0); c1=min(int((x1-T.c)//T.a)+2,W)
    r0=max(int((T.f-y1)//abs(T.e))-1,0); r1=min(int((T.f-y0)//abs(T.e))+2,H)
    xs=T.c+(np.arange(c0,c1)+.5)*T.a; ys=T.f-(np.arange(r0,r1)+.5)*abs(T.e)
    X,Y=np.meshgrid(xs,ys)
    sub=contains_xy(poly,X,Y)|poly.boundary.buffer(0).intersects(__import__('shapely').points(X,Y)) if False else contains_xy(poly,X,Y)
    m=np.zeros(a.shape,bool); m[r0:r1,c0:c1]=sub; return m
out={}
masks={n:mask(p) for n,p in areas.items()}
for n,m in masks.items():
    sel=m&valid; d=diff[sel]; adm=d[(d>=0)&(d<=30)]
    out[n]=dict(pixels=int(m.sum()),valid=int(sel.sum()),support_m2=float(m.sum()*px),poly_area=areas[n].area,
      ge6=int((d>=6).sum()),ge6_m2=float((d>=6).sum()*px),ge6_pct=float((d>=6).sum()/max(sel.sum(),1)*100),
      sel_pct_ge6_support=float((d>=6).sum()/m.sum()*100),
      raw_mean=float(d.mean()),adm_mean=float(adm.mean()),raw_max=float(d.max()),raw_min=float(d.min()),
      fail=int(len(d)-len(adm)),adm_p95=float(np.percentile(adm,95)),adm_n=int(len(adm)),
      hole_area=float(sum(__import__('shapely').geometry.Polygon(r).area for r in areas[n].interiors)) if areas[n].geom_type=='Polygon' else 0.0)
tv=valid; dv=diff[tv]
out['TILE']=dict(valid_pairs=int(tv.sum()),neg=int((dv<0).sum()),neg_pct=float((dv<0).mean()*100),pixel_m2=px)
costs={r['study_name']:float(r['hypothetical_audit_cost_units']) for r in csv.DictReader(open(R+'SRC_f717c60ec3d8__AuditCosts.csv'))}
out['COST']=costs
las=laspy.read(R+'SRC_f0fbee606ae6__survey.laz')
cl=np.asarray(las.classification); out['LAZ']=dict(n=int(len(cl)),hdr=int(las.header.point_count),c2=int((cl==2).sum()),c9=int((cl==9).sum()),c21=int((cl==21).sum()),
  zmax=float(las.z.max()),zmin=float(las.z.min()),created=str(las.header.creation_date),mins=las.header.mins.tolist(),maxs=las.header.maxs.tolist())
x=np.asarray(las.x); y=np.asarray(las.y); z=np.asarray(las.z)
for n,p in areas.items():
    m=contains_xy(p,x,y)|__import__('shapely').intersects_xy(p.boundary,x,y)
    out[n]['pts']=int(m.sum()); out[n]['pts_c2']=int((m&(cl==2)).sum()); out[n]['pts_c9']=int((m&(cl==9)).sum())
    zz=z[m&(cl==2)]; out[n]['c2_p95']=float(np.percentile(zz,95)) if len(zz) else None
# pairs
import itertools
names=list(areas); pr={}
for u,v in itertools.combinations(names,2):
    s=masks[u]|masks[v]; sel=s&valid; pr[f'{u}|{v}']=dict(union_ge6_m2=float((diff[sel]>=6).sum()*px),cost=costs[u]+costs[v],
        sum_ge6_m2=out[u]['ge6_m2']+out[v]['ge6_m2'])
out['PAIRS']=pr
json.dump(out,open('/tmp/x','w')) if False else None
json.dump(out,open(__import__('sys').argv[1],'w'),indent=1)
print('ok')

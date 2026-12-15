"""Render two aligned SAR predictions and an observation on the project export scale.
Requires numpy, rasterio and matplotlib. Inputs are never overwritten.
"""
from pathlib import Path
import argparse, json, os
import numpy as np
import rasterio
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

fonts = {s.name for s in fm.fontManager.ttflist}
for name in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','PingFang SC','SimHei','WenQuanYi Zen Hei'):
    if name in fonts:
        mpl.rcParams['font.family']=[name,'DejaVu Sans']
        break
else:
    raise SystemExit('Please install Noto Sans CJK SC or Microsoft YaHei for Chinese labels.')
mpl.rcParams['axes.unicode_minus']=False
ink='#162633'; slate='#455D69'; teal='#007B6C'; blue='#315EBD'; paper='#F5F8FA'
molten=LinearSegmentedColormap.from_list('delta',['#0B1830','#19346A','#335FAA','#339BBB','#5BD0BD','#F9E485','#FF993E','#CF4835'])
def canvas(w,h):
    f=plt.figure(figsize=(w/100,h/100),dpi=100,facecolor=paper)
    def box(x,y,dx,dy):
        ax=f.add_axes([x/w,1-(y+dy)/h,dx/w,dy/h])
        ax.set_axis_off()
        return ax
    def add(x,y,s,size=24,color=ink,heavy=False,align='left',**kw):
        f.text(x/w,1-y/h,s,fontsize=size*.72,fontweight='bold' if heavy else 'normal',
               color=color,va='center',ha=align,**kw)
    return f,box,add
def write(f,file):
    f.savefig(file,facecolor=f.get_facecolor(),dpi=100)
    plt.close(f)
def fit(ax,a,**kw):
    ax.imshow(a,interpolation='nearest' if a.shape[1]<450 else 'antialiased',aspect='auto',**kw)
def triptych(data,dest,region,day,band,ref_name,edge_name,rect,obs_day=None):
    w=1656; ww=516; x0,y0,sx,sy=rect; h0=round(ww*data[0].shape[1]/data[0].shape[2])
    hz=round(ww*sy/sx); hy=142; zoom_y=hy+h0+24; h=zoom_y+hz+90
    f,box,t=canvas(w,h)
    t(34,42,region+'    /    '+day+' 起的 6 天窗口    /    '+('VV','VH')[band-1],28,ink,True)
    t(w-34,42,'同一范围  ·  同一显示区间  ·  '+str(data[0].shape[2])+' × '+str(data[0].shape[1])+' px',23,slate,False,'right')
    first='原始 SAR  ·  '+obs_day if obs_day else 'SAR 观测参考（项目尺度）'
    for i,(ar,name,label,clr) in enumerate(zip(data,[first,ref_name,edge_name],['A','B','C'],[slate,blue,teal])):
        a=ar[band-1];x=34+i*536
        t(x,101,label,26,clr,True);t(x+43,101,name,28,clr,True)
        ax=box(x,hy,ww,h0);fit(ax,a,cmap='gray',vmin=-25,vmax=0)
        for width,color in [(4.0,'#071623'),(2.3,'#FFDA56')]:
            ax.add_patch(Rectangle((x0-.5,y0-.5),sx,sy,fill=False,ec=color,lw=width))
        az=box(x,zoom_y,ww,hz)
        fit(az,a[y0:y0+sy,x0:x0+sx],cmap='gray',vmin=-25,vmax=0)
    t(34,h-45,f'下排为黄框放大    ·    {sx} × {sy} 像素',23,slate)
    t(1024,h-45,'−25 dB',22,ink,False,'right')
    box(1045,h-54,494,18).imshow(np.linspace(0,1,512)[None,:],cmap='gray',aspect='auto')
    t(1556,h-45,'0 dB',22,ink)
    write(f,dest)
def maps(data,dest,region,day,ref_name,edge_name):
    a,b,c=data;f,box,t=canvas(1656,932)
    t(34,46,region+'    /    '+day+'    /    两种推理结果的绝对差',32,ink,True)
    t(1622,46,edge_name+'   与   '+ref_name,24,slate,False,'right')
    for i in range(2):
        x=34+i*805
        z=np.abs(b[i].astype(float)-c[i].astype(float))
        t(x,110,('VV','VH')[i],28,ink,True)
        t(x+779,110,f'MAE   {z.mean():.4f} dB     ·     P99   {np.percentile(z,99):.4f} dB',23,slate,False,'right')
        axis=box(x,150,779,692)
        axis.imshow(z,cmap=molten,vmin=0,vmax=.30,aspect='equal',interpolation='nearest')
    t(34,885,'像素绝对差  /  dB',24,ink,True)
    for i,n in enumerate(['0','0.10','0.20','≥ 0.30']):
        t(391+224*i,896,n,21,slate,False,'center')
    box(391,861,672,13).imshow(np.linspace(0,1,512)[None,:],aspect='auto',cmap=molten)
    t(1620,885,'超过上限的像素以同一颜色显示',22,slate,False,'right')
    write(f,dest)
def paired(paths):
    arrays=[]; keys=[]
    for p in paths:
        with rasterio.open(p) as s:
            if s.count!=2 or s.crs is None: raise ValueError(f'Expected 2 georeferenced bands: {p}')
            a=s.read().astype('float64')
            if not np.isfinite(a).all() or not (s.read_masks()>0).all():
                raise ValueError('This template assumes fully valid rasters. Define a common valid mask before comparison.')
            if a.min() < -25.0001 or a.max() > .0001:
                raise ValueError('Use the same project export scale [-25, 0] for all rasters.')
            keys.append((s.crs,s.transform,s.shape))
            arrays.append(a)
    if not keys[0]==keys[1]==keys[2]:raise ValueError('Different CRS, transforms or image sizes')
    return arrays
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ['sar','torch','trt','out']:ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--date',required=True)
    ap.add_argument('--original',type=Path,help='Daily Sentinel-1 GeoTIFF, bands 1/2 must be VV/VH')
    ap.add_argument('--observed-date',help='Acquisition date of the original daily SAR, YYYY-MM-DD')
    ap.add_argument('--region',default='海南')
    ap.add_argument('--torch-location',required=True,choices=['jetson','cloud'])
    ap.add_argument('--torch-precision',choices=['FP32','FP16'],required=True)
    ap.add_argument('--roi',type=int,nargs=4,default=[104,102,272,146],metavar=('X','Y','W','H'))
    args=ap.parse_args()
    ar=paired([args.sar,args.torch,args.trt])
    x,y,w,h=args.roi
    if min(x,y)<0 or min(w,h)<1 or y+h>ar[0].shape[1] or x+w>ar[0].shape[2]:raise ValueError('ROI out of bounds')
    label=('Jetson' if args.torch_location=='jetson' else '云端')+' · PyTorch '+args.torch_precision
    edge='Jetson · TensorRT FP16'
    args.out.mkdir(parents=True,exist_ok=True)
    if args.original:
        from datetime import date
        if not args.observed_date or not 0 <= (date.fromisoformat(args.observed_date)-date.fromisoformat(args.date)).days < 6:
            raise ValueError('Supply the daily acquisition date inside the 6-day interval')
        with rasterio.open(args.original) as ds, rasterio.open(args.sar) as ref:
            if (ds.crs,ds.transform,ds.shape)!=(ref.crs,ref.transform,ref.shape): raise ValueError('Daily raster does not match the grid')
            if ds.descriptions[:2]!=('VV','VH'):raise ValueError('Expected VV then VH in daily file')
            original=ds.read([1,2])
            if not np.isfinite(original).all() or not (ds.read_masks([1,2])>0).all():raise ValueError('Check daily image mask')
    for n in (1,2):
        triptych(ar,args.out/f'comparison-b{n}.png',args.region,args.date,n,label,edge,args.roi)
        if args.original:
            triptych([original,*ar[1:]],args.out/f'original-b{n}.png',args.region,args.date,n,label,edge,args.roi,args.observed_date)
    maps(ar,args.out/'difference.png',args.region,args.date,label,edge)
    z=abs(ar[2]-ar[1])
    report={'reference':label,'candidate':edge,'date':args.date,'roi_xywh':args.roi,'bands':[{'band':n+1,'mae_db':float(d.mean()),'p99_db':float(np.percentile(d,99)),'max_abs_db':float(d.max()),'pixels':d.size} for n,d in enumerate(z)]}
    (args.out/'comparison.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
if __name__=='__main__':main()


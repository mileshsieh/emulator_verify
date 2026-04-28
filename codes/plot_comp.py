import numpy as np
from matplotlib import pyplot as plt
import pickle
import vvmDataUtil as vvm
import pandas as pd
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import matplotlib.colors as mc
import matplotlib
from mpl_toolkits.axes_grid1 import AxesGrid
matplotlib.rc('xtick',labelsize=10)
matplotlib.rc('ytick',labelsize=10)

with open('PrecipitationColorTable.pickle', 'rb') as fc:
  rain_levels, rain_colors = pickle.load(fc)

pltCfg={'pAbd':['Pseudo Albedo[case=%s Local Time=%s]','Pseudo Albedo',np.linspace(0.0,1.0,51,endpoint=True),'max'],
        'PBLH':['PBL Height Above Ground','PBL Height(m)',np.linspace(0.0,2500.0,101,endpoint=True),'max'],
        'sprec':['Precipitation','Precipitation(mm/hr)',rain_levels,'max'],
        }

def plotSfcWind(ax,lon,lat,topo,uvData,step,scale,title,rtitle,ltitle):
    #ny,nx=topo.shape
    #xx,yy=np.meshgrid(lon,lat)
    #ws=np.sqrt(varData[1,:,:]**2+varData[2,:,:]**2)
    cstopo=ax.contourf(lon,lat,np.where(topo>0,topo,np.nan),levels=np.linspace(0,3,13),cmap='Greens',extend='max')
    #cs=ax.contourf(lon,lat,varData[0],levels=rain_levels,colors=rain_colors,alpha=0.6)
    q1=ax.quiver(lon[::step],lat[::step],uvData[0,::step,::step],uvData[1,::step,::step],\
                 scale=scale,scale_units='width',angles='xy',zorder=4,color='k')
    ax.contour(lon,lat,topo,levels=[0.05,],colors=['k',],zorder=6)
    ax.set_xlim(lon[0],lon[-1])
    ax.set_ylim(lat[0],lat[-1])
    #ax.xaxis.set_major_locator(ticker.NullLocator())
    #ax.yaxis.set_major_locator(ticker.NullLocator())
    ax.set_title(rtitle,fontsize=10,loc='right')
    ax.set_title(ltitle,fontsize=10,loc='left')
    ax.set_title(title,fontsize=18,loc='center')
    #ax.grid()
    return ax,cstopo,q1

def load_topo_2km():
    ys=150
    ye=438
    xs=33
    xe=321
    topo=np.load('../data/topodata.npy')[ys:ye,xs:xe]
    lon=np.load('../data/tw_s_lon.npy')[xs:xe]
    lat=np.load('../data/tw_s_lat.npy')[ys:ye]
    return lon,lat,topo

def load_topo_p5km():
    topo=np.load('../data/tw.topo.npy')
    lon=np.load('../data/tw.lon.npy')
    lat=np.load('../data/tw.lat.npy')
    zc=np.load('../data/tw.zc.npy')
    topo=zc[topo.astype(np.int32)]/1000.0

    return lon,lat,topo

lonlatDict={  'whole':[119.0,122.1,22.4,25.5],
        'sw':[120.0,120.8,22.7,23.5],
        'valley':[120.6,120.9,23.0,23.3],
        }

def getXY(lonlatDict,lon,lat):
    xyDict={}
    for area in lonlatDict.keys():
        xyDict[area]=[np.argmin(np.abs(lon-lonlatDict[area][0]))-1, 
                      np.argmin(np.abs(lon-lonlatDict[area][1]))+1,
                      np.argmin(np.abs(lat-lonlatDict[area][2]))-1,
                      np.argmin(np.abs(lat-lonlatDict[area][3]))+1]
    return xyDict

if __name__ == "__main__":
    dd='20201123'
    emu=np.load(f'../data/maskgit/pred.{dd}.Trans_reset_l2x01_00640_clean.npy')
    nt2km,nvar,ny2km,nx2km=emu.shape
    stime=np.datetime64('%s-%s-%s 08:00:00'%(dd[:4],dd[4:6],dd[-2:]))
    tmList=[stime+np.timedelta64(20*tt,'m') for tt in range(nt2km)]
    lon2km,lat2km,topo2km=load_topo_2km()
    xy2km=getXY(lonlatDict,lon2km,lat2km)
    print(emu.shape,topo2km.shape,lon2km.shape,lat2km.shape,topo2km.max())

    sim=np.load(f'../data/TaiwanVVM/ne_{dd}.sfc.npy')
    nt,nvar,ny,nx=sim.shape
    lon,lat,topo=load_topo_p5km()
    xyp5km=getXY(lonlatDict,lon,lat)
    print(sim.shape,topo.shape,lon.shape,lat.shape,topo.max())

    #for tt in [12,]:
    for tt in range(nt2km):
      plt.close()
      fig=plt.figure(figsize=(12,8))
      #grid=AxesGrid(fig,111,nrows_ncols=(1,3),axes_pad=(0.1,0.3),share_all=True)

      #for irow,c in enumerate(caseList):
      #irow=0
      qList=[]
      for icol,area,step,scale in zip(range(3),['whole','sw','valley'],[10,3,1],[180,90,45]):
          print(icol,area)
          ax=plt.subplot(2,3,icol+1)
          ax,cstopo,q1=plotSfcWind(ax,lon2km[xy2km[area][0]:xy2km[area][1]],lat2km[xy2km[area][2]:xy2km[area][3]],\
                               topo2km[xy2km[area][2]:xy2km[area][3],xy2km[area][0]:xy2km[area][1]],\
                               emu[tt,:,xy2km[area][2]:xy2km[area][3],xy2km[area][0]:xy2km[area][1]],\
                               step,scale,'',area,'MaskGIT')
          ax=plt.subplot(2,3,icol+4)
          ax,cstopo,q1=plotSfcWind(ax,lon[xyp5km[area][0]:xyp5km[area][1]],lat[xyp5km[area][2]:xyp5km[area][3]],\
                               topo[xyp5km[area][2]:xyp5km[area][3],xyp5km[area][0]:xyp5km[area][1]],\
                               sim[24+tt,1:,xyp5km[area][2]:xyp5km[area][3],xyp5km[area][0]:xyp5km[area][1]],\
                               step*4,scale,'',area,'TaiwanVVM')

      plt.suptitle(f'ne_{dd} ['+pd.to_datetime(tmList[tt]).strftime('%H:%M')+']',fontsize=20)
      plt.savefig(f'../figures/comp.{dd}.{tt:03}.png',dpi=200)




import os,sys,glob
import time
import numpy as np
import multiprocessing
import xarray as xr
import vvmDataUtil as vvm
from matplotlib import pyplot as plt

def get_SFC_Field(tt,case,dataDir,topo,utopo,vtopo):
  #print("\tCalculating timestep %03d"%tt)
  fname=f'{dataDir}/archive/{case}.C.Surface-{tt:06}.nc'
  sprec=xr.open_dataset(fname).sprec.values[0,:1024,:1024]*3600 # unit: mm/hr
  usfc,vsfc=vvm.getSfcWind_intp(dataDir,case,topo,utopo,vtopo,tt,is2048=True)
  return tt,sprec,usfc,vsfc

if __name__ == "__main__":
  nProc=32
  case='ne_20201123'
  dataDir='/data/huanghuai/taiwanvvm_large/'+case
  print('caseName=%s'%case)

  nt=vvm.getNT(dataDir)
  (nz,ny,nx),zc=vvm.getDimension(case,dataDir)
  topo,utopo,vtopo,lon,lat,lon_edge,lat_edge=vvm.getTOPO(dataDir)
  topo=topo[:1024,:1024]
  utopo=utopo[:1024,:1024]
  vtopo=vtopo[:1024,:1024]
  
  np.save('../data/TaiwanVVM/zc.npy',zc.filled(0.0))
  np.save('../data/tw.lon.npy',lon.filled(0.0)[:1024])
  np.save('../data/tw.lat.npy',lat.filled(0.0)[:1024])
  np.save('../data/tw.topo.npy',topo.filled(0.0)[:1024,:1024])

  pool=multiprocessing.Pool(nProc)
  nt=vvm.getNT(dataDir)
  print(case,nt)
  
  tStart=time.time()
  print('Calculating %d timesteps using %d processes...'%(nt,nProc))

  #put the arguments into tasks list
  tasks=[]
  #for tt in tmList:
  for tt in range(nt):
      tasks.append((tt,case,dataDir,topo,utopo,vtopo))
  results=[pool.apply_async(get_SFC_Field,t) for t in tasks]

  final=np.zeros((nt,3,1024,1024))
  for result in results:
      rt,sprec,usfc,vsfc=result.get()
      final[rt]=np.stack([sprec,usfc,vsfc])
      #print("Result: got timestep %03d "%rt)
  np.save(f'../data/TaiwanVVM/{case}.sfc.npy',final)

  tEnd=time.time()
  print('Calculating %d timesteps using %d processes...It costed %f sec'%(nt,nProc,tEnd-tStart))
  
 

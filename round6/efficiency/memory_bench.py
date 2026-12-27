import json,resource,sys,time
import numpy as np
from fast_directional import weighted_directional_fast
N=int(sys.argv[1]);M=np.array([N,N+7,N+19,N+29]);m=np.floor(.2*M).astype(int);x=np.rint(m*np.array([.2,.4,.6,.8])).astype(int);q=np.array([.25,.35,.65,.75]);ns=[M[:2].sum(),M[2:].sum()];pc=[0]*4
s=time.perf_counter();st={};b=weighted_directional_fast(M,m,x,ns,pc,q,stats=st)
print(json.dumps(dict(total_N=int(sum(M)),elapsed_sec=time.perf_counter()-s,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,bounds=b,stats=st)))

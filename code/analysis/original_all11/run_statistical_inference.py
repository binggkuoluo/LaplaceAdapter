from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,subprocess,sys,time
O=Path(__file__).resolve().parent;M=O/'main_classification';L=O/'analysis_runs';L.mkdir(exist_ok=True)
jobs=[(script,c)for script in['compute_statistics.py','compute_secondary_statistics.py']for c in['T1','P2','P3']]
def one(job):
 script,c=job;key=script.replace('.py','')+'_'+c;argv=[sys.executable,'-B',str(M/script),'--condition',c];start=time.time()
 with(L/(key+'.stdout')).open('wb')as out,(L/(key+'.stderr')).open('wb')as err:
  p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err);code=p.wait(timeout=1800)
 r=dict(script=script,condition=c,original_Popen_returncode=code,elapsed_s=time.time()-start)
 (L/(key+'_exit.json')).write_text(json.dumps(r,indent=2));assert code==0,(key,(L/(key+'.stderr')).read_text()[-2000:])
 print(json.dumps(r),flush=True);return r
with ThreadPoolExecutor(max_workers=6)as pool:r=list(pool.map(one,jobs))
(L/'all_inference_complete.json').write_text(json.dumps(r,indent=2))

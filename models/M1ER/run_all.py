"""Verified node2-only six-hour pipeline: calibration, pilots, frozen PMMH, diagnostics."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,socket,subprocess,sys,time
from model_comparison.pmmh_core import atomic_json
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results/M1ER'

def stamp(t):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hours',type=float,default=6);args=ap.parse_args()
    if socket.gethostname()!='4c2c72938bdf' or len(os.sched_getaffinity(0))!=32:raise RuntimeError('Expected node2, host 4c2c72938bdf, 32 CPUs')
    if args.hours<=0:raise ValueError('Positive hours required')
    lock=(OUT/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'run_manifest.json').exists():raise RuntimeError('Existing launch: use a fresh directory; individual chains can resume with run_chain.py')
    begin=time.time();end=begin+args.hours*3600;deadline=end-120
    manifest={'host':socket.gethostname(),'launcher_pid':os.getpid(),'start':stamp(begin),'budget_end':stamp(end),'chain_deadline_epoch':deadline,
        'budget_hours':args.hours,'model':'M1ER','stage':'initial calibration','processes':[]}
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='32',OMP_NUM_THREADS='32')
    children=[]
    def update(stage):
        manifest['stage']=stage;manifest['updated']=stamp(time.time());atomic_json(OUT/'run_manifest.json',manifest)
        lines=['# M1ER — node2',f'更新：{manifest["updated"]}',f'阶段：{stage}',f'预算结束：{stamp(end)}',f'主进程：{os.getpid()}；主机：{socket.gethostname()}','',
            '|阶段|链|PID|线程|步数|接受率|状态|','|---|---|---|---|---|---|---|']
        for entry in manifest['processes']:
            prefix='pilot_' if entry['stage']=='pilot' else '';p=OUT/f'{prefix}chain_{entry["chain"]}.status.json';s=json.loads(p.read_text()) if p.exists() else {}
            lines.append(f'|{entry["stage"]}|{entry["chain"]}|{entry["pid"]}|{entry["threads"]}|{s.get("iterations",0)}|{s.get("acceptance","pending")}|{s.get("state","initializing")}|')
        temp=ROOT/'LIVE_STATUS.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(ROOT/'LIVE_STATUS.md')
    def run_stage(cmd,logname,stage):
        update(stage)
        with (ROOT/'logs'/logname).open('w') as f:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=max(1,deadline-time.time()))
    def chains(pilot):
        nonlocal children
        prefix='pilot_' if pilot else '';stage='pilot' if pilot else 'formal';children=[]
        for i in range(3):
            c=json.loads((OUT/f'{prefix}settings_{i}.json').read_text());threads=c['threads'];childenv=dict(env,NUMBA_NUM_THREADS=str(threads),OMP_NUM_THREADS=str(threads))
            cmd=[sys.executable,'-u',str(ROOT/'run_chain.py'),'--chain',str(i),'--deadline',str(deadline)]+(['--pilot'] if pilot else [])
            with (ROOT/'logs'/f'{prefix}chain_{i}.log').open('a') as f:p=subprocess.Popen(cmd,cwd=ROOT,env=childenv,stdout=f,stderr=subprocess.STDOUT)
            children.append(p);manifest['processes'].append({'stage':stage,'chain':i,'pid':p.pid,'threads':threads,'cpu_affinity':c['cpu_affinity']})
        last=0
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children):raise RuntimeError('Chain failed; see individual logs')
            if time.time()>end-95:raise TimeoutError('A chain did not stop at its deadline')
            if time.time()-last>=20:update(stage);last=time.time()
            time.sleep(2)
        if any(p.returncode!=0 for p in children):raise RuntimeError('Chain failed')
        if (OUT/'PAUSE').exists():raise RuntimeError('Run paused by PAUSE file')
        update(stage+' completed')
    update('initial calibration')
    try:
        run_stage([sys.executable,'-u','prepare.py','initial'],'prepare_initial.log','initial calibration')
        chains(True)
        run_stage([sys.executable,'-u','prepare.py','formal'],'prepare_formal.log','freeze proposal and calibrate formal PF')
        chains(False)
        update('diagnostics')
        with (ROOT/'logs/diagnostics.log').open('w') as f:subprocess.run([sys.executable,'-u','diagnose.py'],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=max(1,end-time.time()))
        atomic_json(OUT/'completion.json',{'finished':stamp(time.time()),'state':'completed'});update('completed')
    except BaseException as exc:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill()
        atomic_json(OUT/'completion.json',{'finished':stamp(time.time()),'state':'failed_or_paused','error':repr(exc)});update('failed_or_paused: '+str(exc));raise

if __name__=='__main__':main()

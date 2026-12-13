"""Node2-only, bounded 26-hour G0Bdom calibration, three-chain PMMH and reporting."""
from pathlib import Path
import argparse,datetime,fcntl,json,os,signal,socket,subprocess,sys,time
from model_comparison.pmmh_core import atomic_json
ROOT=Path(__file__).resolve().parent

def stamp(t):
    return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--hours',type=float,default=26)
    a=ap.parse_args()
    if not 0<a.hours<=26:raise ValueError('Authorized budget: at most 26 hours')
    if socket.gethostname()!='4c2c72938bdf' or set(os.sched_getaffinity(0))!=set(range(32)):
        raise RuntimeError('Requires node2 4c2c72938bdf with CPUs 0..31')
    lock=(ROOT/'launcher.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'run_manifest.json').exists():raise RuntimeError('Existing run: refuse to reset budget or duplicate supervisor')
    if (ROOT/'PAUSE').exists():raise RuntimeError('PAUSE present')
    start=time.time();end=start+3600*a.hours;deadline=end-1200
    manifest=dict(model='G0Bdom',host=socket.gethostname(),pid=os.getpid(),state='running',
        started=stamp(start),start_epoch=start,budget_end=stamp(end),budget_end_epoch=end,
        sampling_deadline_epoch=deadline,sampling_end=stamp(deadline),hours=a.hours,
        postprocessing_reserve_seconds=1200,processes=[],particle_cap_per_panel=8192,particle_cap_total=24576)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        NUMBA_NUM_THREADS='32',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
    children=[]
    def update(stage):
        manifest['stage']=stage;manifest['updated']=stamp(time.time())
        atomic_json(ROOT/'run_manifest.json',manifest)
        lines=['# G0Bdom：完全显性背景效应，node2 26小时','',
            '背景适合度 bb=1、Bb=BB=s；增加共享 G0 释放倍数；三链；两个 embryo resistance 均估计。',
            f'更新时间：{manifest["updated"]}',f'主机：{manifest["host"]}；监督进程：{os.getpid()}',
            f'阶段：{stage}',f'预算截止：{stamp(end)}；正式采样截止：{stamp(deadline)}','',
            '|链|PID|线程|阶段|总步数|burn-in后保留|接受率|每步秒数|',
            '|---|---:|---:|---|---:|---:|---:|---:|']
        for entry in manifest['processes']:
            i=entry['chain'];prefix='pilot_' if entry['pilot'] else ''
            path=ROOT/f'results/G0Bdom/{prefix}chain_{i}.status.json'
            s=json.loads(path.read_text()) if path.exists() else {}
            rate=s.get('acceptance');seconds=s.get('mean_step_seconds')
            rs=f'{rate:.3f}' if rate is not None else '—';ss=f'{seconds:.3f}' if seconds is not None else '—'
            lines.append(f'|{i+1}|{entry["pid"]}|{entry["threads"]}|{s.get("state","initializing")}|{s.get("iterations","—")}|{s.get("retained","—")}|{rs}|{ss}|')
        for stagekey in ['initial','formal']:
            audit=ROOT/f'results/G0Bdom/{stagekey}_noise_audit.json'
            if audit.exists():
                q=json.loads(audit.read_text());lines+=['',f'{stagekey} PF校准：粒子数 {q["selected_counts"]}；噪声目标通过：{q["passed"]}。']
        if manifest.get('error'):lines+=['',str(manifest['error'])]
        lines+=['','[模型和运行说明](README.md) · [结果报告](REPORT.md) · [主日志](logs/launcher.log)']
        tmp=ROOT/'LIVE_STATUS.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(ROOT/'LIVE_STATUS.md')
    def stop(p):
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    def run_command(args,stage,limit):
        with (ROOT/'logs'/f'{stage}.log').open('a') as stream:
            p=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        manifest['active_command']=dict(pid=p.pid,args=args);update(stage);last=time.time()
        try:
            while p.poll() is None:
                if (ROOT/'PAUSE').exists():raise RuntimeError('User PAUSE')
                if time.time()>limit:raise TimeoutError(stage+' exceeded deadline')
                if time.time()-last>=20:update(stage);last=time.time()
                time.sleep(2)
            if p.returncode:raise RuntimeError(stage+' failed; see logs/'+stage+'.log')
        finally:stop(p);manifest.pop('active_command',None)
    def run_chains(pilot,limit):
        children.clear();manifest['processes']=[]
        for i in range(3):
            prefix='pilot_' if pilot else ''
            cfg=json.loads((ROOT/f'results/G0Bdom/{prefix}settings_{i}.json').read_text())
            ce=dict(env,NUMBA_NUM_THREADS=str(cfg['threads']))
            args=[sys.executable,'-u','run_chain.py','--model','G0Bdom','--chain',str(i),'--deadline',str(limit)]
            if pilot:args.append('--pilot')
            with (ROOT/'logs'/f'{prefix}chain_{i}.log').open('a') as stream:
                p=subprocess.Popen(args,cwd=ROOT,env=ce,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            children.append(p);manifest['processes'].append(dict(chain=i,pid=p.pid,threads=cfg['threads'],cpu_affinity=cfg['cpu_affinity'],pilot=pilot))
        stage='pilot proposal training' if pilot else 'formal PMMH sampling'
        update(stage);last=time.time()
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children):raise RuntimeError('A chain failed; inspect chain logs')
            if (ROOT/'PAUSE').exists():(ROOT/'results/G0Bdom/PAUSE').touch()
            if time.time()>limit+90:raise TimeoutError('Chain exceeded sampling deadline')
            if time.time()-last>=20:update(stage);last=time.time()
            time.sleep(2)
        if any(p.returncode!=0 for p in children):raise RuntimeError('A chain exited unsuccessfully')
        if (ROOT/'PAUSE').exists() or (ROOT/'results/G0Bdom/PAUSE').exists():raise RuntimeError('User PAUSE; checkpoints retained')
    update('validation')
    try:
        run_command(['tests/validate.py'],'validation',min(start+1800,deadline))
        limit=min(time.time()+2700,start+3600,deadline)
        run_command(['prepare.py','initial','--deadline',str(limit-30)],'initial_calibration',limit)
        run_chains(True,min(time.time()+7200,start+10800,deadline))
        limit=min(time.time()+3600,start+14400,deadline)
        run_command(['prepare.py','formal','--deadline',str(limit-30)],'formal_calibration',limit)
        manifest['formal_started']=stamp(time.time());manifest['formal_start_epoch']=time.time()
        run_chains(False,deadline)
        run_command(['diagnose.py','--model','G0Bdom'],'diagnostics',end-600)
        q=json.loads((ROOT/'results/G0Bdom/diagnostics/diagnostics.json').read_text())
        manifest['diagnostics_passed']=q['formal_rule_passed']
        if q.get('used_per_chain',0)>=100:
            run_command(['predictive.py','--model','G0Bdom','--number','200'],'median_simulations',end-120)
        run_command(['analysis/report.py'],'report',end-5)
        manifest['state']='completed';manifest['finished']=stamp(time.time());update('completed; diagnostics '+str(q['formal_rule_passed']))
    except BaseException as exc:
        for p in children:stop(p)
        manifest['state']='failed_or_paused';manifest['error']=repr(exc);manifest['finished']=stamp(time.time());update(manifest['state']);raise

if __name__=='__main__':main()

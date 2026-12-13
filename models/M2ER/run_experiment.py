"""Node1 paired proposal-kernel benchmark, six-hour total wall-clock budget."""
import argparse,fcntl,hashlib,json,os,signal,socket,subprocess,sys,time
from pathlib import Path
import numpy as np
from model_comparison.pmmh_core import Chain,atomic_json,atomic_npz,now
from gaussian_kernel import GaussianChain
ROOT=Path(__file__).resolve().parent
AFF=[list(range(15))+list(range(44,59)),list(range(15,30))+list(range(59,74)),list(range(30,44))+list(range(74,88))]
KEYS=['z','panels','pf_seeds','accepted','kind','pf_called','zero_likelihood','step_seconds']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fp(c):return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
def worker(arm,index):
 from model_comparison.model_specs import MODELS
 from model_comparison.inference import configure_threads,Evaluator,source_hashes
 out=ROOT/'results'/arm;cfg=json.loads((out/f'settings_chain_{index}.json').read_text());assert source_hashes()==cfg['source_hashes']
 for rel,digest in cfg['experiment_source_hashes'].items():assert sha(ROOT/rel)==digest,rel
 configure_threads(cfg);plan=json.loads((ROOT/'run.json').read_text());deadline=plan['arms'][arm]['sampling_deadline_epoch'];spec=MODELS['M2ER']
 constructor=Chain if arm=='mixture' else GaussianChain
 chain=constructor(np.asarray(cfg['proposal_mean']),np.asarray(cfg['proposal_covariance']),cfg['seed'],Evaluator(spec,cfg),spec.affected_panels,spec.log_prior_z)
 initial=ROOT/'input'/f'chain_{index}.npz';output=out/f'chain_{index}.npz';source=output if output.exists() else initial
 with np.load(source) as d:
  assert str(d['config_sha256'])==(fp(cfg) if source==output else cfg['continuation']['original_config_sha256'])
  old={k:d[k].copy() for k in KEYS};old_seconds=float(d['seconds'])
  chain.restore(d['z'][-1],d['panels'][-1],d['pf_seeds'][-1],json.loads(str(d['rng_state'])))
 extra={k:[] for k in KEYS};started=time.monotonic();last=started;stop=False
 def stopping(*args):
  nonlocal stop
  stop=True
 signal.signal(signal.SIGTERM,stopping)
 def save(state):
  arrays={k:np.concatenate([old[k],np.asarray(extra[k],dtype=old[k].dtype).reshape((-1,)+old[k].shape[1:])]) for k in KEYS}
  n=len(arrays['z']);n0=cfg['continuation']['original_iterations']
  atomic_npz(output,**arrays,rng_state=np.array(json.dumps(chain.rng.bit_generator.state)),warmup=np.array(cfg['warmup']),seconds=np.array(old_seconds+time.monotonic()-started),config_sha256=np.array(fp(cfg)),kernel=np.array(arm),benchmark_start_iteration=np.array(n0))
  status=dict(updated=now(),host=socket.gethostname(),pid=os.getpid(),arm=arm,chain=index,state=state,iterations=n,added_iterations=n-n0,extension_acceptance=float(arrays['accepted'][n0:].mean()) if n>n0 else None,threads=cfg['threads'],cpu_affinity=sorted(os.sched_getaffinity(0)),elapsed_seconds=time.monotonic()-started,remaining_seconds=max(0,deadline-time.time()))
  atomic_json(output.with_suffix('.status.json'),status);print(json.dumps(status),flush=True)
 save('validating_checkpoint')
 recomputed=chain.evaluator(chain.z,chain.seeds,range(6),np.zeros(6));np.testing.assert_allclose(recomputed,chain.panels,rtol=0,atol=1e-10)
 atomic_json(out/f'restore_validation_{index}.json',dict(checked=now(),passed=True,max_absolute_difference=float(np.max(np.abs(recomputed-chain.panels)))))
 save('running')
 while time.time()<deadline and not stop and not (ROOT/'PAUSE').exists():
  tick=time.monotonic();kind,accepted,called,zero=chain.step()
  vals=dict(z=chain.z.copy(),panels=chain.panels.copy(),pf_seeds=chain.seeds.copy(),kind=kind,accepted=accepted,pf_called=called,zero_likelihood=zero,step_seconds=time.monotonic()-tick)
  for key,value in vals.items():extra[key].append(value)
  if time.monotonic()-last>=30:save('running');last=time.monotonic()
 save('paused' if stop or (ROOT/'PAUSE').exists() else 'stopped_at_budget')
def supervise(hours):
 if socket.gethostname()!='c62e9283ab07' or len(os.sched_getaffinity(0))!=88:raise RuntimeError('Expected node1 with 88 CPUs')
 lock=(ROOT/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (ROOT/'run.json').exists():raise RuntimeError('Existing experiment; inspect before restarting')
 assert json.loads((ROOT/'validation.json').read_text())['passed']
 started=time.time();budget=hours*3600;reserve=min(180,budget*.1);seconds=(budget-reserve)/2
 plan=dict(started=now(),host=socket.gethostname(),pid=os.getpid(),budget_seconds=budget,hard_deadline_epoch=started+budget,diagnostic_reserve_seconds=reserve,arm_order=['gaussian','mixture'],arm_budget_seconds=seconds,arms={arm:dict(sampling_deadline_epoch=started+(i+1)*seconds) for i,arm in enumerate(['gaussian','mixture'])})
 atomic_json(ROOT/'run.json',plan)
 source_files=['gaussian_kernel.py','run_experiment.py','compare.py','tests/test_gaussian.py'];sources={p:sha(ROOT/p) for p in source_files}
 for arm in plan['arm_order']:
  out=ROOT/'results'/arm;out.mkdir(exist_ok=True,parents=True)
  for i in range(3):
   original=json.loads((ROOT/'input'/f'settings_chain_{i}.json').read_text())
   with np.load(ROOT/'input'/f'chain_{i}.npz') as d:assert str(d['config_sha256'])==fp(original);length=len(d['z'])
   cfg=dict(original,threads=len(AFF[i]),cpu_affinity=AFF[i],stage='paired_proposal_benchmark',kernel=arm,proposal=(original['proposal'] if arm=='mixture' else '100% joint Gaussian random walk in log/logit coordinates; same frozen covariance and 2.38/sqrt(7) scale'),
    experiment_source_hashes=sources,stop_rule='equal predeclared wall-clock budgets, no ESS-driven early stopping',continuation=dict(original_iterations=length,original_checkpoint_sha256=sha(ROOT/'input'/f'chain_{i}.npz'),original_config_sha256=fp(original)))
   atomic_json(out/f'settings_chain_{i}.json',cfg)
 state=dict(state='running',updated=now(),host=socket.gethostname(),supervisor_pid=os.getpid(),runs=[])
 def update(stage):
  state['stage']=stage;state['updated']=now();atomic_json(ROOT/'status.json',state)
  lines=['# M2ER 提议核对照：node1',f'更新：{state["updated"]}；阶段：{stage}。',f'总预算：{hours:g} 小时；两核等分采样预算，预留 {reserve:g} 秒诊断。','', '|提议核|链|PID|线程|新增步数|新增段接受率|状态|','|---|---:|---:|---:|---:|---:|---|']
  for run in state['runs']:
   for entry in run['processes']:
    p=ROOT/f'results/{run["arm"]}/chain_{entry["chain"]}.status.json';s=json.loads(p.read_text()) if p.exists() else {}
    rate=s.get('extension_acceptance');lines.append(f'|{run["arm"]}|{entry["chain"]+1}|{entry["pid"]}|{entry["threads"]}|{s.get("added_iterations",0)}|{rate if rate is not None else "—"}|{s.get("state","initializing")}|')
  lines+=['','[模型和方法](README.md) · [比较报告](REPORT.md)'];temp=ROOT/'LIVE_STATUS.tmp';temp.write_text('\n'.join(lines)+'\n');temp.replace(ROOT/'LIVE_STATUS.md')
 processes=[]
 try:
  for arm in plan['arm_order']:
   deadline=plan['arms'][arm]['sampling_deadline_epoch'];run=dict(arm=arm,started=now(),processes=[]);state['runs'].append(run);processes=[]
   for i in range(3):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS=str(len(AFF[i])),OMP_NUM_THREADS=str(len(AFF[i])),MPLBACKEND='Agg')
    with (ROOT/'logs'/f'{arm}_chain_{i}.log').open('a') as stream:
     p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--arm',arm,'--chain',str(i)],stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    processes.append(p);run['processes'].append(dict(chain=i,pid=p.pid,threads=len(AFF[i])))
   update(arm);last=time.time()
   while any(p.poll() is None for p in processes):
    if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('A chain failed; see logs')
    if time.time()>deadline+45:
     for p in processes:
      if p.poll() is None:p.terminate()
    if time.time()>deadline+75:
     for p in processes:
      if p.poll() is None:p.kill()
    if time.time()-last>=20:update(arm);last=time.time()
    time.sleep(2)
   run['exit_codes']=[p.wait() for p in processes];run['finished']=now()
   if run['exit_codes']!=[0,0,0]:raise RuntimeError('Nonzero worker exit')
   if (ROOT/'PAUSE').exists():raise RuntimeError('Paused by user')
  update('comparison')
  env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
  with (ROOT/'logs/comparison.log').open('w') as stream:
   subprocess.run([sys.executable,str(ROOT/'compare.py')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env,check=True,timeout=max(1,plan['hard_deadline_epoch']-time.time()))
  state['state']='completed';state['finished']=now();state['elapsed_seconds']=time.time()-started;update('completed')
 except BaseException as exc:
  for p in processes:
   if p.poll() is None:p.terminate()
  for p in processes:
   try:p.wait(timeout=10)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  state['state']='failed_or_paused';state['error']=repr(exc);update(state['state']);raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--hours',type=float,default=6);p.add_argument('--arm',choices=['mixture','gaussian']);p.add_argument('--chain',type=int);a=p.parse_args()
 if a.arm is not None:worker(a.arm,a.chain)
 else:supervise(a.hours)

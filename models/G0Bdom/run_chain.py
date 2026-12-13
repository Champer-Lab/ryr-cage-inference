"""Checkpointed, resumable fixed-proposal PMMH; rejected PF states are retained."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,socket,time,signal
import numpy as np
from model import SPECS,Evaluator
from model_comparison.inference import configure_threads
from model_comparison.pmmh_core import Chain,atomic_json,atomic_npz,now
ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=SPECS,required=True);ap.add_argument('--chain',type=int,required=True);ap.add_argument('--deadline',type=float,required=True);ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    SPEC=SPECS[args.model];OUT=ROOT/'results'/args.model
    i=args.chain;prefix='pilot_' if args.pilot else '';name=f'{prefix}chain_{i}'
    lock=(OUT/f'{name}.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=OUT/f'{prefix}settings_{i}.json';config=json.loads(path.read_text());digest=hashlib.sha256(path.read_bytes()).hexdigest()
    configure_threads(config)
    chain=Chain(np.asarray(config['mean']),np.asarray(config['covariance']),config['seed'],Evaluator(SPEC,config),SPEC.affected_panels,SPEC.log_prior_z)
    keys=['z','panels','pf_seeds','accepted','kind','pf_called','zero_likelihood','step_seconds'];history={k:[] for k in keys}
    checkpoint=OUT/f'{name}.npz';previous=0.;started=time.monotonic()
    if checkpoint.exists():
        with np.load(checkpoint) as d:
            if str(d['config_sha256'])!=digest:raise RuntimeError('Settings changed since checkpoint')
            for k in keys:history[k]=list(d[k])
            chain.restore(d['z'][-1],d['panels'][-1],d['pf_seeds'][-1],json.loads(str(d['rng_state'])))
            previous=float(d['seconds'])
    else:chain.initialize(np.asarray(config['initial_z']))
    def save(state):
        n=len(history['z']);seconds=previous+time.monotonic()-started
        if n:atomic_npz(checkpoint,**{k:np.asarray(v) for k,v in history.items()},warmup=np.array(config['warmup']),seconds=np.array(seconds),rng_state=np.array(json.dumps(chain.rng.bit_generator.state)),config_sha256=np.array(digest))
        status={'model':args.model,'updated':now(),'host':socket.gethostname(),'pid':os.getpid(),'state':state,'stage':'pilot' if args.pilot else 'formal','chain':i,
            'iterations':n,'warmup':config['warmup'],'retained':max(0,n-config['warmup']),
            'acceptance':float(np.mean(history['accepted'])) if n else None,'mean_step_seconds':float(np.mean(history['step_seconds'])) if n else None,
            'seconds':seconds,'threads':config['threads'],'cpu_affinity':sorted(os.sched_getaffinity(0)),
            'zero_likelihood':int(np.sum(history['zero_likelihood'])),'remaining_seconds':max(0,args.deadline-time.time())}
        atomic_json(OUT/f'{name}.status.json',status);print(json.dumps(status),flush=True)
    stop=False
    def stopping(*unused):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,stopping);signal.signal(signal.SIGINT,stopping)
    save('initialized');last=time.monotonic()
    while time.time()<args.deadline and not stop and not (OUT/'PAUSE').exists():
        if config['max_steps'] is not None and len(history['z'])>=config['max_steps']:break
        tick=time.monotonic();kind,accepted,called,zero=chain.step()
        for k,v in [('z',chain.z.copy()),('panels',chain.panels.copy()),('pf_seeds',chain.seeds.copy()),('accepted',accepted),('kind',kind),('pf_called',called),('zero_likelihood',zero),('step_seconds',time.monotonic()-tick)]:history[k].append(v)
        if len(history['z'])%100==0 or time.monotonic()-last>=30:save('running');last=time.monotonic()
    save('paused' if stop or (OUT/'PAUSE').exists() else 'completed')

if __name__=='__main__':main()

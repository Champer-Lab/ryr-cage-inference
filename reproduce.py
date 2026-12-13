#!/usr/bin/env python3
"""Stages of the four-model cage analysis.

This repository ships the analysis code, not the data: the observation arrays,
the posterior chains and the cached auxiliary draws are not redistributed.
The pipeline therefore expects those inputs at the paths recorded in
``model_registry.json``; ``docs/inputs.md`` describes the layout and the array
contents.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys

ROOT=Path(__file__).resolve().parent

MODES={
 'saved':'posterior summaries, diagnostics, tables, figures and the report from the archived chains',
 'assemble':'only the table, figure and report assembly step',
 'predictions':'draw new forward simulations with new seeds, then rebuild figures',
 'evidence':'recompute marginal likelihoods from the archived chains',
 'validate':'recompute one saved particle-filter state from its recorded parameters and seeds',
}


def frozen_entries():
    return [row for row in json.loads((ROOT/'model_registry.json').read_text()) if row['status']=='frozen']


def expected_inputs(entries):
    paths=[]
    for row in entries:
        paths.append(ROOT/row['model_dir']/'data'/'observations.npz')
        folder=ROOT/row['chain_dir']
        paths.extend(folder/f'chain_{i}.npz' for i in range(3))
    return paths


def report_missing(paths):
    print('Cannot run: this repository ships the code but not the analysis inputs.',file=sys.stderr)
    for path in paths[:6]:
        print(f'  missing {path.relative_to(ROOT)}',file=sys.stderr)
    if len(paths)>6:
        print(f'  ... and {len(paths)-6} more',file=sys.stderr)
    print('\nSee docs/inputs.md for the expected files and their array layout.',file=sys.stderr)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='modes:\n'+'\n'.join(f'  {k:<12} {v}' for k,v in MODES.items()))
    parser.add_argument('--mode',choices=list(MODES),default='saved',help='stage to run (default: saved)')
    parser.add_argument('--models',nargs='+',help='subset of the four frozen model ids')
    parser.add_argument('--update-original-workbook',action='store_true',
        help='also write into the workbook named by validation/workbook_input.json')
    args=parser.parse_args()

    entries=frozen_entries()
    available=[row['id'] for row in entries]
    if args.models:
        unknown=[m for m in args.models if m not in available]
        if unknown:
            parser.error('unknown model id(s): '+', '.join(unknown)+'; available: '+', '.join(available))
    selected=[row for row in entries if not args.models or row['id'] in args.models]

    missing=[path for path in expected_inputs(selected) if not path.is_file()]
    if missing:
        report_missing(missing)
        return 3

    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MPLBACKEND='Agg')
    env.setdefault('MPLCONFIGDIR',str(Path(os.environ.get('TMPDIR','/tmp'))/'matplotlib-cache'))

    def run(script,*extra):
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*extra],cwd=ROOT,env=env,check=True)

    for row in selected:
        model=row['id']
        if args.mode in ['saved','predictions']:
            run('analyze_model.py','--model',model,*(['--force-simulations'] if args.mode=='predictions' else []))
        if args.mode in ['saved','evidence']:
            run('evidence_cached.py','--model',model)
        if args.mode=='validate':
            run('validate_checkpoint.py','--model',model)
    if args.mode in ['saved','predictions','evidence','assemble']:
        run('assemble.py',*(['--update-original-workbook'] if args.update_original_workbook else []))
    print('Completed',args.mode,flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())

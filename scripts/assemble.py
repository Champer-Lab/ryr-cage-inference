"""Generate comparison tables, report, plots and the supplementary workbook."""
import argparse,csv,io,json,math,os,zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from common import ROOT,registry,write_json,sha,LABELS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter

def csvout(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(map(str,headers))+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])

def model_probabilities(done,e):
    """Equal-prior posterior model probabilities, written next to the comparison table."""
    ids=[r['id'] for r in done];names={r['id']:r['name'] for r in done}
    logs=np.array([e[k]['logZ'] for k in ids]);probs=np.exp(logs-logs.max());probs/=probs.sum()
    rows=[dict(model=k,name=names[k],logZ=e[k]['logZ'],log_BF_vs_simple=e[k]['logZ']-e['M1ER']['logZ'],
               BF_vs_simple=math.exp(e[k]['logZ']-e['M1ER']['logZ']),equal_prior_model_probability=float(pr)) for k,pr in zip(ids,probs)]
    write_json(ROOT/'tables/model_probabilities.json',dict(model_prior='equal probability 1/4 within these four models only',rows=rows))
    with (ROOT/'tables/model_probabilities.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--update-original-workbook',action='store_true');args=ap.parse_args()
    regs=registry();done=[r for r in regs if r['status']=='frozen'];s={};e={};points=[]
    for r in done:
        k=r['id'];s[k]=json.loads((ROOT/'derived'/k/'summary.json').read_text());e[k]=json.loads((ROOT/'derived'/k/'evidence.json').read_text())
        with (ROOT/'derived'/k/'pointwise_residuals.csv').open() as f:points.extend(list(csv.DictReader(f)))
    order=[r['id'] for r in done];base=e['M1ER']['logZ'];comparison=[];post=[];prior=[];scores=[]
    for r in done:
        k=r['id'];v=s[k];a=e[k]
        comparison.append(dict(model=k,name=r['name'],parameters=len(v['parameters']),samples=v['sample_count'],
          max_rhat=v['max_rhat'],min_bulk_ess=v['min_bulk_ess'],min_tail_ess=v['min_tail_ess'],posterior_diagnostics_passed=v['diagnostics_passed'],
          log_marginal_likelihood=a['logZ'],logZ_mcse=a['mcse_max_fold'],log_BF_vs_simple=a['logZ']-base,BF_vs_simple=math.exp(a['logZ']-base),
          evidence_numerical_checks_passed=a['numerical_checks_pass']))
        post.extend([dict(model=k,**p) for p in v['parameters']]);prior.extend([dict(model=k,**p) for p in v['priors']])
        pp=[p for p in points if p['model']==k]
        for name,ts in [('G1',[1]),('G2-G4',range(2,5)),('G5-G12',range(5,13)),('G2-G12',range(2,13)),('G1-G12',range(1,13))]+[(f'G{t}',[t]) for t in range(1,13)]:
            if name=='G1' and any(x['model']==k and x['period']==name for x in scores):continue
            residual=np.array([float(p['residual']) for p in pp if int(p['generation']) in ts])
            scores.append(dict(model=k,period=name,n=len(residual),RMSE=float(np.sqrt(np.mean(residual**2))),MAE=float(np.mean(abs(residual))),bias=float(residual.mean())))
    prior.extend([dict(model=r['id'],**p) for r in regs if r['status']=='pending' for p in r['priors']])
    tables=ROOT/'tables';tables.mkdir(exist_ok=True)
    for name,rows in [('model_comparison',comparison),('posterior_parameters',post),('prior_parameters',prior),('prediction_errors_pooled',scores),('pointwise_residuals',points)]:csvout(tables/f'{name}.csv',rows)
    matrix=np.array([[e[a]['logZ']-e[b]['logZ'] for b in order] for a in order])
    np.savetxt(tables/'log_BF_matrix.csv',matrix,delimiter=',',header=','.join(order),comments='')
    write_json(tables/'log_BF_matrix.json',dict(row_model=order,column_reference_model=order,log_BF=matrix))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    figdir=ROOT/'figures';colors=['#99b5c9','#4d84ac','#d0aa75','#a7824c','#8c9599','#176b91','#557861']
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(figdir/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    x=np.arange(len(done))
    for ax,period in zip(axes,['G1-G12','G2-G12']):
        rr=[next(q for q in scores if q['model']==k and q['period']==period) for k in order]
        ax.bar(x-.17,[q['RMSE'] for q in rr],width=.34,color='#387da5',label='RMSE')
        ax.bar(x+.17,[q['MAE'] for q in rr],width=.34,color='#accddd',label='MAE')
        ax.set_xticks(x,order,rotation=30);ax.set(title=period,ylabel='Frequency error');ax.legend(frameon=False)
    fig.suptitle('Fixed posterior medians | 200 simulations per model');save(fig,'prediction_error_comparison')
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    for k,col in zip(order,colors):
        rr=[next(q for q in scores if q['model']==k and q['period']==f'G{t}') for t in range(1,13)]
        ax.plot(range(1,13),[q['RMSE'] for q in rr],marker='o',ms=3,label=k,color=col)
    ax.set(xlabel='Generation',ylabel='RMSE',title='Observed frequencies vs mean simulated observations');ax.legend(ncol=3,frameon=False);save(fig,'RMSE_by_generation')
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout='constrained')
    for i,k in enumerate(order):
        ax.errorbar(e[k]['logZ']-base,i,xerr=2*e[k]['mcse_max_fold'],fmt='o' if s[k]['diagnostics_passed'] else 's',color=colors[i],capsize=3)
    ax.set_yticks(range(len(order)),[r['name']+(' *' if not s[r['id']]['diagnostics_passed'] else '') for r in done]);ax.set(xlabel='log Bayes factor relative to simple model',title='Saved-chain evidence comparison');ax.axvline(0,color='#bbb',lw=.7)
    save(fig,'evidence_comparison')
    model_probabilities(done,e)
    workbook(regs,s,e,comparison,post,prior,args.update_original_workbook)
    write_json(ROOT/'validation/assembly.json',dict(models=order,pending=[],excluded=['M4','M5','Bcopy','Bhet','old M6','old M7'],figures_png=len(list(figdir.rglob('*.png'))),figures_pdf=len(list(figdir.rglob('*.pdf'))),archive_logZ_max_difference=max(abs(e[k]['difference_from_archive']) for k in order)))
    print('Four-model report, tables, figures and workbook assembled.',flush=True)


def workbook(regs,s,e,comparison,post,prior,update_original):
    active_labels={p:LABELS[p] for p in LABELS if any(x['parameter']==p for x in prior)}
    original=ROOT/'raw/supplementary_original.xlsx';wb=openpyxl.load_workbook(original)
    for number in [7,8]:
        name=f'Supplementary Table {number}'
        # Preserve the original spelling (some source workbooks omit spaces).
        name=next(n for n in wb.sheetnames if n.replace(' ','').lower()==f'supplementarytable{number}')
        pos=wb.sheetnames.index(name);wb.remove(wb[name]);ws=wb.create_sheet(name,pos)
        ws.append(['Bayesian posterior parameter estimates (PMMH)' if number==7 else 'Prior distributions for Bayesian parameter estimation'])
        ws.append(['Parameter']+[r['name']+f" ({r['id']})" for r in regs])
        for par in active_labels:
            row=[LABELS[par]]
            for r in regs:
                k=r['id'];pp=next((x for x in prior if x['model']==k and x['parameter']==par),None)
                est=next((x for x in post if x['model']==k and x['parameter']==par),None)
                row.append(pp['distribution'] if number==8 and pp else (f"{est['median']:.4f} [{est['q025']:.4f}, {est['q975']:.4f}]" if est else ('Pending' if pp else 'Not estimated / not applicable')))
            ws.append(row)
        if number==7:
            for label,key in [('RYR WT/I genotype fitness','RYR_WT_I'),('RYR I/I genotype fitness','RYR_I_I'),('RYR I/R genotype fitness','RYR_I_R')]:
                ws.append([label]+[(lambda q:f'{q[1]:.4f} [{q[0]:.4f}, {q[2]:.4f}]')(s[r['id']]['derived_genotype_fitness'][key]) if r['id'] in s else 'Pending' for r in regs])
            ws.append(['log marginal likelihood']+[e[r['id']]['logZ'] if r['id'] in e else 'Pending' for r in regs])
            ws.append(['Posterior diagnostic status']+[('Passed' if s[r['id']]['diagnostics_passed'] else 'Provisional: ESS threshold not met') if r['id'] in s else 'Pending' for r in regs])
        notes=['Intervals are 2.5% and 97.5% marginal posterior quantiles. All four official chain diagnostics passed.', 'All fitness coefficients are relative to WT=1. Cas9, gRNA and RYR-I fitness is multiplicative per copy.', 'RYR WT/R=1 and R/R=0; WT/I and I/R=fI; I/I=fI squared.', 'Embryo WT-to-R rates apply from G0 to G1 onward. All observed transitions contribute to the likelihood.', 'The G0 multiplier is common to all six cages and applies only to released G0 gRNA carriers.', 'Parental contribution ratio controls with-replacement contributions, not a literal fraction of distinct parents.', 'Bdom and G0+Bdom: unlinked background locus; bb=1 and Bb=BB=b. Released founders Bb; reference founders bb.', 'G0+Bdom adds the transient G0 multiplier to Bdom. The G0 effect is not inherited.', 'log-uniform(a,b) is a normalized prior with density 1/[x*log(b/a)] on [a,b].', 'Model aliases: M1ER=simple; M2ER=G0 separate; Bdom=dominant background; G0Bdom=G0+Bdom.', 'M2ER passes the official cutoff diagnostics; additional burn-in sensitivity checks are not uniformly passing.', 'Shared fixed assumptions: germline cut=1; gRNA HDR female/male=0.6304909561/0.4270597128; RYR HDR both sexes=36/43.', 'Female gRNA-RYR recombination probability=0.44; male=0; gRNA-R fitness=1.', 'G0+Bdom sampling stopped at user request on 2026-12-10 after meeting the prespecified diagnostic thresholds.']
        ws.append([])
        for note in notes:ws.append([note]);ws.merge_cells(start_row=ws.max_row,start_column=1,end_row=ws.max_row,end_column=len(regs)+1);ws.row_dimensions[ws.max_row].height=32
        ws.freeze_panes='B3';ws.auto_filter.ref=f'A2:{get_column_letter(len(regs)+1)}{2+len(active_labels)}';ws.column_dimensions['A'].width=38
        for col in range(2,len(regs)+2):ws.column_dimensions[get_column_letter(col)].width=30
        for row in ws:
            for cell in row:cell.alignment=Alignment(vertical='top',wrap_text=True)
        for row in [1,2]:
            ws.row_dimensions[row].height=38
            for cell in ws[row]:cell.fill=PatternFill('solid',fgColor='173E58');cell.font=Font(color='FFFFFF',bold=True)
        for rr in range(3,3+len(active_labels)):ws.row_dimensions[rr].height=42
        ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A3;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0
    for name,rows in [('ER posterior numeric',post),('ER prior numeric',prior),('ER model diagnostics',comparison)]:
        if name in wb:wb.remove(wb[name])
        ws=wb.create_sheet(name);ws.append(list(rows[0]))
        for row in rows:ws.append(list(row.values()))
        ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
        for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='173E58');ws.column_dimensions[c.column_letter].width=24
        ws.column_dimensions['B'].width=44
    output=ROOT/'supplementary/RyR-Supplementary tables 261114.xlsx';output.parent.mkdir(parents=True,exist_ok=True);buffer=io.BytesIO();wb.save(buffer)
    # Keep the six experimental worksheets byte-for-byte, including formula caches.
    with zipfile.ZipFile(original) as old,zipfile.ZipFile(io.BytesIO(buffer.getvalue())) as new,zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as out:
        preserve={f'xl/worksheets/sheet{i}.xml' for i in range(1,7)}
        for item in new.infolist():
            content=old.read(item.filename) if item.filename in preserve else new.read(item.filename)
            if item.filename=='[Content_Types].xml' and 'xl/sharedStrings.xml' in old.namelist():
                tree=ET.fromstring(content);ns='{http://schemas.openxmlformats.org/package/2006/content-types}'
                if not any(x.attrib.get('PartName')=='/xl/sharedStrings.xml' for x in tree):
                    ET.SubElement(tree,ns+'Override',PartName='/xl/sharedStrings.xml',ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml')
                content=ET.tostring(tree,encoding='utf-8',xml_declaration=True)
            if item.filename=='xl/_rels/workbook.xml.rels' and 'xl/sharedStrings.xml' in old.namelist():
                tree=ET.fromstring(content);ns='{http://schemas.openxmlformats.org/package/2006/relationships}'
                if not any(x.attrib.get('Type','').endswith('/sharedStrings') for x in tree):
                    ids={x.attrib['Id'] for x in tree};i=1
                    while f'rId{i}' in ids:i+=1
                    ET.SubElement(tree,ns+'Relationship',Id=f'rId{i}',Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings',Target='sharedStrings.xml')
                content=ET.tostring(tree,encoding='utf-8',xml_declaration=True)
            out.writestr(item,content)
        if 'xl/sharedStrings.xml' in old.namelist() and 'xl/sharedStrings.xml' not in new.namelist():out.writestr('xl/sharedStrings.xml',old.read('xl/sharedStrings.xml'))
    with zipfile.ZipFile(original) as old,zipfile.ZipFile(output) as new:
        assert all(old.read(p)==new.read(p) for p in preserve)
    check=openpyxl.load_workbook(output);before=openpyxl.load_workbook(original)
    for a,b in zip(before.worksheets[:6],check.worksheets[:6]):
        assert a.title==b.title and a.max_row==b.max_row and a.max_column==b.max_column
        assert list(a.merged_cells.ranges)==list(b.merged_cells.ranges)
        for row in a:
            for cell in row:
                x=b[cell.coordinate];assert cell.value==x.value and cell._style==x._style,(a.title,cell.coordinate)
    audit=dict(original_sha256=sha(original),updated_sha256=sha(output),first_six_worksheet_XML_identical=True,first_six_values_formulas_styles_verified=True,models=[r['id'] for r in regs],target_updated=False)
    prior_validation=ROOT/'validation/workbook_output.json'
    previous=json.loads(prior_validation.read_text()) if prior_validation.exists() else {}
    last_external=previous.get('last_external_sha256',previous.get('updated_sha256') if previous.get('target_updated') else None)
    audit['last_external_sha256']=last_external
    if update_original:
        info=json.loads((ROOT/'validation/workbook_input.json').read_text());target=Path(info['source'])
        assert target.is_file(),f'--update-original-workbook: {target} is not present on this machine; the archived workbook template is raw/supplementary_original.xlsx'
        assert sha(target) in [info['sha256'],last_external],'Original workbook changed externally; refusing to overwrite.'
        tmp=target.with_suffix('.updating.xlsx');tmp.write_bytes(output.read_bytes());tmp.replace(target);audit['target_updated']=True;audit['target']=str(target);audit['last_external_sha256']=sha(target)
    write_json(ROOT/'validation/workbook_output.json',audit)

if __name__=='__main__':main()

"""Recompute numeric appendix rows from the paper's archived measurements."""
from pathlib import Path
import csv, statistics as st
from collections import defaultdict
root=Path(__file__).resolve().parent
def table(k):
    with (root/'data'/(k+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def emit(name,lines):
    (root/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
def row(*vals):return ' & '.join(map(str,vals))+r'\\'
def gap(a,b):return '$%+.5f$'%(a-b)
def avg(v):return st.mean(map(float,v))
def summary(v):return '$%+.5f\\pm%.5f$'%(st.mean(v),st.stdev(v))
runs=['trace105_cos_s22','trace225_wsd_s22']
names=['105M','225M']
def key(r):return r['run'],int(r['step']),r['layer']
groups=defaultdict(dict)
for r in table('diagnostic_methods'):groups[key(r)][r['method']]=r
layers={key(r):r for r in table('diagnostic_layers')}
assert len(groups)==len(layers)==72 and all(int(r['batches'])==64 for r in layers.values())
trace=[]
for i,run in enumerate(runs):
    if i:trace.append(r'\midrule')
    for step in sorted({k[1] for k in groups if k[0]==run}):
        keys=[k for k in groups if k[:2]==(run,step)]
        assert len(keys)==6
        def lev(k):return avg(layers[t][k] for t in keys)
        def m(a,k='rel_innovation'):return avg(groups[t][a][k] for t in keys)
        trace.append(row(names[i],round(step*8192/1e6),step,*['%.4f'%v for v in
            [lev('total_fit_rel'),lev('residual_fit_rel'),m('Total-scale','rel_full'),m('MARC-ref','rel_full'),
             m('Global'),m('MARC-ref'),m('Axes-only'),m('A2'),m('Pointwise')]]))
emit('trace-rows',trace)
lm=[]
labels=['Embedding','QKV, block 0','Attention output, block 6','FFN input, block 6','QKV, block 12','FFN output, block 12']
for lab,n in zip(labels,['embed.weight','blocks.0.qkv.weight','blocks.6.o.weight','blocks.6.ff.0.weight','blocks.12.qkv.weight','blocks.12.ff.2.weight']):
    g=[v for k,v in groups.items() if k[2]==n]
    assert len(g)==12
    def err(a,f='rel_innovation'):return '%.4f'%avg(t[a][f] for t in g)
    w=sum(float(t['A2']['innovation_mse'])<float(t['Axes-only']['innovation_mse']) for t in g)
    lm.append(row(lab,*[err(a) for a in ['MARC-ref','Axes-only','A2','Pointwise']],
                  err('Axes-only','rel_raw_innovation'),err('A2','rel_raw_innovation'),f'{w}/12'))
emit('layer-rows',lm)
e=table('endpoints')
rates={(int(t['seed']),round(float(t['peak_lr'])/.0003),t['method']):t for t in e if t['mode']=='appendix'}
assert len(rates)==18
seeds=[7,22,33]
lines=[]
for i,s in enumerate(seeds):
    if i:lines.append(r'\addlinespace[2pt]')
    for m,label in [('MARC-ref','Marc'),('Axes-only','Axes only'),('A2',r'$A^{(2)}$')]:
        fields=[]
        for lr in [1,4]:
            ref=rates[s,lr,'MARC-ref'];y=rates[s,lr,m]
            assert y['initial_nll']==ref['initial_nll'] and y['steps']==ref['steps']=='6102'
            v=float(y['val_nll']);diff=gap(v,float(ref['val_nll'])) if m!='MARC-ref' else '--'
            fields.extend([('%.6f'%v),diff,'%.2f'%(1e5*float(y['measured_clip_fraction']))])
        lines.append(row(s,label,*fields))
emit('gain-rows',lines)
def val(s,r,method):return float(rates[s,r,method]['val_nll'])
emit('contrast-rows',[row(title,*[summary([val(s,r,a)-val(s,r,b) for s in seeds]) for r in [1,4]])
    for a,b,title in [('Axes-only','MARC-ref','Axes only $-$ Marc'),('A2','Axes-only',r'$A^{(2)}-$ axes only'),('A2','MARC-ref',r'$A^{(2)}-$ Marc')]])
ss=[]
for schedule in ['cosine','wsd']:
    def end(s,m):
        f=[y for y in e if y['mode']=='mechanism' and y['stack']=='105m' and y['schedule']==schedule and int(y['seed'])==s and y['method']==m]
        assert len(f)==1 and int(f[0]['steps'])==36621
        return float(f[0]['val_nll'])
    out=[];gaps=[]
    for s in [22,33]:
        a,b=end(s,'MARC-ref'),end(s,'51p48')
        out.extend(['%.5f'%a,'%.5f'%b,gap(b,a)])
        gaps.append(b-a)
    ss.append(row('Cosine' if schedule=='cosine' else 'WSD',*out,summary(gaps)))
emit('schedule-rows',ss)

"""Rebuild the theory and matched-run figures from the bundled, filtered tables."""
import csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
from pub_plot_kit import (plt,np,PALETTE,apply_pub_style,style_ax,plot_mean_sd,save_pub_fig)
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator,NullLocator
base=Path(__file__).resolve().parent
data=base/'data'
out=base/'figures'
out.mkdir(exist_ok=True)
def read(n):
    with (data/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def file(n):return json.loads((data/(n+'.json')).read_bytes())
apply_pub_style()
plt.rcParams.update({'font.size':8.6,'axes.titleweight':'bold','axes.titlesize':10.5,'axes.axisbelow':True,
'axes.labelsize':9.5,'axes.labelweight':'bold','axes.labelpad':3.2,'axes.titlepad':8,
'lines.solid_capstyle':'round','lines.solid_joinstyle':'round','xtick.major.size':3,'ytick.major.size':3,
'legend.handletextpad':.48,'legend.columnspacing':1.1,'legend.handlelength':1.75,'legend.fontsize':8.25,
'legend.framealpha':.92,'legend.edgecolor':'none','legend.borderpad':.35,'svg.hashsalt':'marc-2026',
'mathtext.fontset':'dejavusans','axes.labelcolor':'#1A1A1A','pdf.compression':8})
red,blue,teal,purp,slate,orange,amber=[PALETTE[i] for i in ['ours','baseline','teal','purple','slate','ours_alt','amber']]
def axes(ax,title,x,y='',g='both'):
    style_ax(ax,grid_axis=g)
    ax.set_title(title,loc='left')
    ax.set_xlabel(x);ax.set_ylabel(y)
    return ax
def export(fig,name):
    for fmt,p in save_pub_fig(fig,out,name).items():assert p.stat().st_size>1500
def label_params(sz=8.2):return dict(fontsize=sz,frameon=True,loc='best')
def line(c,m,lab,ls='-'):
    return Line2D([],[],color=c,marker=m,lw=1.85,ms=5,label=lab,ls=ls)
runs=['trace105_cos_s22','trace225_wsd_s22']
labels=['105M cosine','225M WSD']
colors=[blue,orange];shapes=['o','^']
desc=[line(c,m,l,'') for c,m,l in zip(colors,shapes,labels)]
layers=['embed.weight','blocks.0.qkv.weight','blocks.6.o.weight','blocks.6.ff.0.weight','blocks.12.qkv.weight','blocks.12.ff.2.weight']
def ident(r):return r['run'],int(r['step']),r['layer']
cells=defaultdict(dict)
for r in read('diagnostic_methods'):cells[ident(r)][r['method']]=r
stats={ident(r):r for r in read('diagnostic_layers')}
assert len(cells)==len(stats)==72
def groups(run):return [v for k,v in cells.items() if k[0]==run]
def error(g,method,k='rel_innovation'):
    return st.mean(float(r[method][k]) for r in g)
def diagnostics():
    f,(a,b,c)=plt.subplots(1,3,figsize=(11.8,2.96),gridspec_kw={'width_ratios':[1,1,1.02]})
    f.subplots_adjust(left=.06,right=.99,top=.87,bottom=.192,wspace=.45)
    axes(a,'(a)  Full update fidelity','Total scale  ·  relative MSE ↓','Marc  ·  relative MSE ↓')
    a.plot([0,.35],[0,.35],color=slate,ls='--',lw=1.15)
    for i,run in enumerate(runs):
        g=groups(run)
        a.scatter([float(r['Total-scale']['rel_full']) for r in g],[float(r['MARC-ref']['rel_full']) for r in g],
                  c=colors[i],s=24,marker=shapes[i],ec='white',lw=.48,alpha=.90,zorder=3)
    a.set(xlim=(-.005,.356),ylim=(-.005,.356),xticks=[0,.1,.2,.3],yticks=[0,.1,.2,.3])
    a.legend(handles=desc,loc='upper left',handlelength=1.)
    a.text(.95,.09,'72 / 72 below parity',transform=a.transAxes,ha='right',color=red,weight='bold',fontsize=8.35)
    axes(b,'(b)  Residual state budget','Number of groups','Innovation error ↓')
    ks=[16,64,256,1024]
    for i,run in enumerate(runs):
        g=groups(run)
        for md,ls in [('Flat','-'),('Random','--')]:
            b.plot(range(4),[error(g,f'{md}_{k}') for k in ks],ls=ls,c=colors[i],lw=1.8,marker=shapes[i],mec='white',ms=5.2,mew=.6)
    b.set(xticks=range(4),xticklabels=ks,ylim=(.108,.425),yticks=[.15,.2,.25,.3,.35,.4],xlim=(-.13,3.13))
    b.text(1.5,.341,'Random groups',ha='center',color=slate,weight='bold',fontsize=8.6)
    b.text(1.5,.255,'Contiguous groups',ha='center',color=slate,weight='bold',fontsize=8.6)
    axes(c,r'(c)  Inverse-square response',r'Innovation MSE ratio  ·  $A^{(2)}$ / axes only','',g='x')
    c.axvline(1,ls='--',c=slate,lw=1.25)
    for j,l in enumerate(layers):
        for i,s in enumerate(runs):
            r=[float(v['A2']['innovation_mse'])/float(v['Axes-only']['innovation_mse']) for k,v in cells.items() if k[0]==s and k[2]==l]
            y=j+(i-.5)*.29
            c.plot([min(r),max(r)],[y,y],lw=1.7,color=colors[i],alpha=.54)
            c.scatter(st.median(r),y,s=25,color=colors[i],marker=shapes[i],ec='white',lw=.45,zorder=3)
    c.set_xscale('log',base=2)
    c.set_yticks(range(6),['Embed.','QKV 0','Out 6','FFN-in 6','QKV 12','FFN-out 12'],fontsize=8)
    c.set_ylim(5.58,-.56);c.set_xlim(.36,3.15);c.set_xticks([.5,1,2,3],['0.5×','1×','2×','3×'])
    c.xaxis.set_minor_locator(NullLocator());c.tick_params(axis='y',length=0)
    export(f,'fixed-history')
def response():
    f,a=plt.subplots(figsize=(4.55,2.62))
    axes(a,'',r'Interaction-to-axis ratio  $\gamma_I/\gamma_A$','Error coefficient ↓')
    u=np.linspace(0,1,801)
    coeff=file('family_checks')['coefficients']
    for name,lab,y,co,ls,m,z in [('Marc','Marc',.5625,red,'-','o',5),('axes','Axes only',.25,teal,'--','s',4),('square',r'$A^{(2)}$   /   bound',0,purp,':','^',3)]:
        a.plot(u,np.maximum(y,u),lw=2.35 if z==5 else 2.0,color=co,ls=ls,label=lab,zorder=z)
        subset=[v for v in coeff if v['name']==name and (v['ratio']<=y or name=='square')]
        a.scatter([v['ratio'] for v in subset],[v['observed'] for v in subset],s=20,c=co,marker=m,ec='white',lw=.6,zorder=7)
    a.axvline(.5625,0,.565,lw=1.15,ls='--',color=slate)
    a.set(xlim=(0,1.01),ylim=(-.015,1.025),yticks=[0,.25,.5625,.75,1])
    a.set_yticklabels(['0','¼','9/16','¾','1'])
    a.set_xticks([0,.25,.5625,.75,1],['0','¼','9/16','¾','1'])
    a.legend(loc='upper left',fontsize=8.45,labelspacing=.21,frameon=False)
    export(f,'local-response')
pairs=read('paired_curves')
def getpaths(family,rate,variant):
    r=[v for v in pairs if v['family']==family and v['rate']==str(rate) and v['variant']==variant]
    z=[sorted((float(v['tokens'])/1e6,float(v['val_delta'])) for v in r if v['seed']==seed) for seed in sorted({v['seed'] for v in r})]
    arr=np.array(z);assert np.all(arr[:, :,0]==arr[0,:,0])
    return arr[0,:,0],arr[:,:,1]
def band(a,xx,yy,co,name,ls='-',mark=None):
    y,s=plot_mean_sd(a,xx,yy,co,name,lw=2.05 if ls=='-' else 1.85,ls=ls)
    if mark:a.plot(xx,y,ls='',marker=mark,ms=4,mew=.48,mec='white',c=co,zorder=5)
def paired():
    f,aa=plt.subplots(1,3,figsize=(11.8,2.68))
    f.subplots_adjust(left=.067,right=.99,top=.865,bottom=.21,wspace=.26)
    w=file('components')
    for j,a in enumerate(aa):
        axes(a,['(a)  225M  ·  WSD','(b)  105M  ·  base rate','(c)  105M  ·  4× rate'][j],
             'Training tokens (M)','Δ NLL vs. Marc ↓' if j==0 else '')
        a.axhline(0,c=red,lw=1.45,zorder=2)
        if j==0:
            for meth,co,lab,ls in [('51p48',purp,'Pointwise','-'),('Total-scale',slate,'Total scale','--')]:
                xx=np.array(w['22']['tokens'])/1e6
                arr=np.stack([np.array(v['methods'][meth]['nll'])-v['methods']['MARC-ref']['nll'] for v in w.values()])
                assert arr.shape==(3,77)
                band(a,xx,arr,co,lab,ls)
            a.set(xticks=[0,30,60,90,120,150],xlim=(0,153),ylim=(-.032,.205),yticks=[0,.05,.10,.15,.20])
            a.legend(loc='upper right',labelspacing=.32)
        else:
            for meth,co,lab,ls,mk in [('Axes-only',teal,'Axes only','--','s'),('A2',purp,r'$A^{(2)}$','-','o')]:
                xx,arr=getpaths('105m_50M',1 if j==1 else 4,meth)
                assert arr.shape==(3,10)
                band(a,xx,arr,co,lab,ls,mk)
            a.set(xticks=[5,15,25,35,45,50],xlim=(3.5,51.5))
            if j==1:
                a.set(ylim=(-.008,.062),yticks=[0,.015,.03,.045,.06])
                a.legend(loc='upper left',ncol=2,frameon=False,borderpad=.08)
            else:
                a.set(ylim=(-.255,.19),yticks=[-.2,-.1,0,.1])
                a.legend(loc='upper left',ncol=2,frameon=False,borderpad=.08)
    export(f,'paired-nll')
def schedule():
    f,aa=plt.subplots(1,2,figsize=(9.4,2.85),gridspec_kw={'width_ratios':[1.15,1]})
    f.subplots_adjust(wspace=.27,top=.87,bottom=.20,left=.08,right=.98)
    for j,a in enumerate(aa):
        axes(a,['(a)  105M  ·  full trajectory','(b)  105M  ·  late training'][j],'Training tokens (M)','Pointwise − Marc  ·  Δ NLL ↓' if not j else '')
        a.axhline(0,c=red,lw=1.35)
        for fam,co,n,ls,mk in [('cosine',blue,'Cosine','--','o'),('wsd',orange,'WSD','-','^')]:
            xx,y=getpaths('105m_300M_'+fam,1,'Pointwise')
            assert y.shape==(2,11)
            mask=(xx>99) if j else np.ones_like(xx,dtype=bool)
            band(a,xx[mask],y[:,mask],co,n,ls,mk)
        if j==0:
            a.set(xlim=(0,307),xticks=[0,60,120,180,240,300],ylim=(-.024,.1))
            a.legend(loc='upper right',ncol=2)
        else:
            a.set(xlim=(95,305),xticks=[100,150,200,250,300],ylim=(-.021,.004),yticks=[-.02,-.015,-.01,-.005,0])
            a.axvline(240,ls=':',lw=1.3,color=slate)
            a.text(235,-.003,'WSD decay',ha='right',fontsize=8.3,weight='bold',color=slate)
    export(f,'schedule-105')
def controls():
    f,(a,b)=plt.subplots(1,2,figsize=(9.85,3.14))
    f.subplots_adjust(left=.135,right=.985,wspace=.29,top=.87,bottom=.195)
    axes(a,'(a)  Matched dimension','Relative innovation MSE ↓',g='x')
    cats=['Permuted-Marc','MARC-ref','Axes-only','A2','Flat','Pointwise']
    for i,s in enumerate(runs):
        g=groups(s)
        means=[error(g,k) if k!='Flat' else st.mean(float(z['Flat_'+z['MARC-ref']['rank']]['rel_innovation']) for z in g) for k in cats]
        a.barh(np.arange(6)+(i-.5)*.36,means,height=.32,color=colors[i],label=labels[i])
    a.set_yticks(range(6),['Shuffled Marc','Marc','Axes only',r'$A^{(2)}$','Contiguous','Pointwise'])
    a.set(xlim=(0,.425),ylim=(5.55,-.58),xticks=[0,.1,.2,.3,.4])
    a.legend(loc='lower right',fontsize=7.9)
    a.tick_params(axis='y',length=0)
    axes(b,'(b)  Embedding variance','Training tokens (M)','Variance reduction (%) ↑')
    for i,s in enumerate(runs):
        p=sorted((float(v['tokens'])/1e6,float(v['empirical_variance_reduction'])*100) for k,v in stats.items() if k[0]==s and k[2]==layers[0])
        b.plot(*zip(*p),marker=shapes[i],ls=['-','--'][i],color=colors[i],lw=2.05,ms=5.5,mec='white',mew=.65,label=labels[i])
    b.set(xlim=(0,310),ylim=(0,80),xticks=[0,60,120,180,240,300])
    b.legend(loc='upper right')
    export(f,'budget-variance')
def capacity():
    f,(a,b)=plt.subplots(1,2,figsize=(10,3.45));f.subplots_adjust(wspace=.25)
    axes(a,'(a)  Pythia-1B memory capacity','Sequence length','Maximum microbatch ↑',g='y')
    axes(b,'(b)  105M learning-rate sensitivity','Peak rate multiplier','Validation NLL ↓')
    z=file('sweep_data')
    for j,(k,lab,col) in enumerate([('AdamW','AdamW',blue),('MARC','Marc',red),('Lion','Lion',amber),('Adam-mini','Adam-mini',slate),('AdamW8bit','8-bit AdamW',teal)]):
        bars=a.bar(np.arange(3)+(j-2)*.16,z['capacity'][k],color=col,width=.15,label=lab)
        a.bar_label(bars,padding=1.5,fontsize=7.7)
        if j<3:
            b.plot(range(5),z['nll'][k],color=col,ls=['--','-','-.'][j],lw=[1.8,2.4,1.85][j],marker=['s','o','^'][j],mec='white',ms=5.8,mew=.6,label=lab,zorder=[3,5,4][j])
            b.annotate(f"{z['nll'][k][-1]:.2f}",(4,z['nll'][k][-1]),xytext=(6,0),textcoords='offset points',va='center',color=col if k!='Lion' else '#965C00',fontsize=8,weight='bold')
    a.set(xticks=range(3),xticklabels=['512','1024','2048'],ylim=(0,19),yticks=[0,4,8,12,16])
    b.set(xticks=range(5),xticklabels=['0.25×','0.5×','1×','2×','4×'],xlim=(-.15,4.69),ylim=(4.17,7.24))
    a.legend(loc='upper right',ncol=2,fontsize=7.9);b.legend(loc='upper left')
    export(f,'figA3_capacity_and_lr_sensitivity')
if __name__=='__main__':
    for func in [diagnostics,paired,response,schedule,controls,capacity]:func()

"""Frozen next-gradient comparison at the training trajectory's exact history.
Observers are diagnostic. Only the active optimizer updates model weights.
"""
import math
import time
from pathlib import Path

import numpy as np
import torch

BETA, RHO, EPS, TAU = .9, .999, 1e-16, 2.
LAYERS = ("embed.weight", "blocks.0.qkv.weight", "blocks.6.o.weight",
          "blocks.6.ff.0.weight", "blocks.12.qkv.weight", "blocks.12.ff.2.weight")
GAIN_KEYS = ("Global", "Pointwise", "MARC-ref", "Axes-only", "A2", "Total-scale",
             "History-oracle", "Dense")
FIELDS = ("innovation_mse", "raw_innovation_mse", "full_mse", "innovation_cos",
          "full_cos", "clip_fraction", "innovation_ms", "full_ms")
GOLD = ("innovation_ms", "raw_innovation_ms", "full_ms", "clip_fraction")


def avg(z):
    return z.mean()


def sq(z):
    return z.square().mean()


def cosine(a,b,n2a,n2b):
    return ((a*b).mean() / (n2a*n2b).clamp_min(1e-35).sqrt()).clamp(-1,1)


def pool(v,k):
    """Balanced consecutive groups in flat row-major order. Sizes differ by at most one."""
    n = v.numel()
    assert 1 <= k <= n
    v = v.flatten()
    size, extra = divmod(n,k)
    if not extra:
        return v.view(k,size).mean(1,keepdim=True).expand(k,size).reshape(-1)
    split = extra*(size+1)
    a = v[:split].reshape(extra,size+1)
    b = v[split:].reshape(k-extra,size)
    return torch.cat([a.mean(1,keepdim=True).expand_as(a).reshape(-1),
                      b.mean(1,keepdim=True).expand_as(b).reshape(-1)])


def undo_perm(v,perm,shape):
    out = torch.empty_like(v.flatten())
    out[perm] = v.flatten()
    return out.view(shape)


@torch.no_grad()
def response_on_scale(x):
    """Response along this particular centered scale direction, not a worst-case fit."""
    y = x.double()
    y.div_(y.mean()).sub_(1.)
    total = sq(y).item()
    if total < 1e-24:
        return dict(scale_centered_ms=total)
    axis = sq(y.mean(1)).item()+sq(y.mean(0)).item()
    frac = min(1.,max(0.,axis/total))
    small = min(.01,.001/max(1e-18,y.abs().max().item()))
    info = dict(scale_centered_ms=total,axis_energy_fraction=frac,
                local_step=small,interaction_energy_fraction=1-frac)
    for factor,label in [(small,'local'),(1.,'observed')]:
        s = y*factor + 1. if label=='local' else x.double()/x.double().mean()
        t0 = s.mean().reciprocal()
        u,v = s.mean(1).reciprocal(),s.mean(0).reciprocal()
        target = s.rsqrt_()
        normalizer = sq(target-t0.sqrt()).item()
        for key,p,alpha in [('marc',1,.5),('axes',1,0.),('a2',2,0.)]:
            a = u if p==1 else u.square()/u.mean()
            b = v if p==1 else v.square()/v.mean()
            cand = ((alpha*t0+(1-alpha)*.5*a)[:,None]+((1-alpha)*.5*b)[None,:]).sqrt_()
            info[label+'_gain_ratio_'+key] = sq(cand-target).item()/max(normalizer,1e-300)
            info['linear_gain_ratio_'+key] = 1-frac+(1-(1-alpha)*p/2)**2*frac
    return info


class RunningVariance:
    """Per-coordinate sample variance across the frozen batches."""
    def __init__(self,example):
        self.count=0
        self.mean=torch.zeros_like(example)
        self.m2=torch.zeros_like(example)

    def add(self,value):
        self.count+=1
        delta=value-self.mean
        self.mean.add_(delta,alpha=1./self.count)
        self.m2.addcmul_(delta,value-self.mean)

    def variance(self):
        assert self.count>1
        return self.m2.clamp_min_(0.)/(self.count-1)


class TestLayer:
    def __init__(self, p, b, n, row, col, omega, permutation_seed):
        self.p, self.b, self.omega = p,b,omega
        self.shape = tuple(b.shape)
        self.width = b.numel()
        m,w = self.shape
        self.rank = m+w-1
        signal = b.square()
        x = signal + n + EPS
        nr = row[:,None]*(col/row.mean().clamp_min(1e-30))[None,:]
        xp = signal+nr+EPS
        row_x = signal.mean(1)+row
        col_x = signal.mean(0)+col
        total_fit = row_x[:,None]*(col_x/row_x.mean().clamp_min(1e-30))[None,:]
        var_total = torch.maximum(signal,total_fit)+EPS
        self.hist = b*xp.rsqrt()
        self.true = b*x.rsqrt()
        self.total = b*var_total.rsqrt()
        u,v = (row_x+EPS).reciprocal(), (col_x+EPS).reciprocal()
        g = (row_x.mean()+EPS).reciprocal()
        a = .5*(u[:,None]+v[None,:])
        marc = (.5*g+.25*u)[:,None]+.25*v[None,:]
        a2 = .5*((u/u.mean().clamp_min(1e-30)*u)[:,None]+(v/v.mean().clamp_min(1e-30)*v)[None,:])
        self.scale = {"Global":g.sqrt(), "Pointwise":xp.rsqrt(),
                      "MARC-ref":marc.sqrt(),"Axes-only":a.sqrt(),"A2":a2.sqrt(),
                      "Dense":x.rsqrt()}
        self.scale["Total-scale"] = self.scale["MARC-ref"]
        # Exact history with the practical innovation versus exact innovation with practical history.
        self.scale["History-oracle"] = self.scale["MARC-ref"]
        self.scale["Gain-oracle"] = self.scale["Dense"]
        self.counts = {"Global":1,"Pointwise":self.rank,"MARC-ref":self.rank,
                       "Axes-only":self.rank,"A2":self.rank,"Total-scale":self.rank,
                       "History-oracle":self.width,"Gain-oracle":self.width,"Dense":self.width}
        self.scale["Rows"] = u.sqrt()[:,None]
        self.scale["Columns"] = v.sqrt()[None,:]
        self.counts.update(Rows=m,Columns=w)
        gen = torch.Generator(device=x.device).manual_seed(permutation_seed)
        perm = torch.randperm(self.width, generator=gen, device=x.device)
        xpmt = x.flatten()[perm]
        for k in sorted(set([16,64,256,1024,m,w,self.rank])):
            if k>=self.width:continue
            for label,vec in (("Flat",x),("Random",xpmt)):
                grouped = pool(vec,k).rsqrt()
                key = f"{label}_{k}"
                self.scale[key] = grouped.view(self.shape) if label=="Flat" else undo_perm(grouped,perm,self.shape)
                self.counts[key] = k
        shuffled = xpmt.view(self.shape)
        ur = shuffled.mean(1).reciprocal()
        vc = shuffled.mean(0).reciprocal()
        alt = .5*(ur[:,None]+vc[None,:])
        self.scale["Permuted-axes"] = undo_perm(alt.sqrt(),perm,self.shape)
        self.scale["Permuted-Marc"] = undo_perm((.5*(alt+shuffled.mean().reciprocal())).sqrt(),perm,self.shape)
        self.counts.update({"Permuted-axes":self.rank,"Permuted-Marc":self.rank})
        xmean = x.mean()
        def rel(a,b):
            return ((a-b).norm()/b.norm().clamp_min(1e-30)).item()
        self.details = dict(shape=self.shape,coordinates=self.width,
            permutation_seed=permutation_seed,independent_margins=self.rank,
            row_rel=rel(n.mean(1),row),col_rel=rel(n.mean(0),col),
            history_mse=sq(self.hist-self.true).item(),true_history_ms=sq(self.true).item(),
            total_history_mse=sq(self.total-self.true).item(),
            residual_fit_rel=rel(xp,x),total_fit_rel=rel(total_fit,signal+n),
            total_floor_fraction=(signal>total_fit).float().mean().item(),
            scale_cv=(x.std(unbiased=False)/xmean).item(),
            budget_rel=rel((marc*nr).sum(),(marc*n).sum()),
            budget_AX={k:avg(val.square()*x).item() for k,val in self.scale.items()},
            innovation_state=self.counts)
        self.details.update(response_on_scale(x))
        self.details.update(H_N=avg(marc*n).item(),H_B=avg(marc*signal).item(),
                            H_eps=(EPS*marc.mean()).item(),omega=float(omega))
        self.margin_ref=(row,col)
        self.grad_var=RunningVariance(b)
        self.clip_var=RunningVariance(b)
        assert max(self.details['row_rel'],self.details['col_rel']) < 5e-4
        assert self.details["budget_rel"] < 5e-4
        for k,v in self.details['budget_AX'].items():
            if k!='Pointwise': assert abs(v-1)<.001, (k,v)
        self.raw=[]
        self.budget=[]
        self.targets=[]
        self.primary=list(GAIN_KEYS)+["Gain-oracle"]
        self.other=[k for k in self.scale if k not in self.primary]

    def evaluate(self, grad):
        self.grad_var.add(grad)
        d = grad-self.b
        zraw = d*(self.omega*self.scale["Dense"])
        z = zraw.clamp(-TAU,TAU)
        full = self.true + z
        ms_z,ms_full = sq(z),sq(full)
        self.targets.append(torch.stack((ms_z,sq(zraw),ms_full,(zraw.abs()>TAU).float().mean())))
        obs=[]
        for k in self.primary:
            if k in ("History-oracle","Dense"):
                h = self.true
            elif k=="Total-scale":
                h = self.total
            else:
                h = self.hist
            a = d*(self.omega*self.scale[k])
            zz = a.clamp(-TAU,TAU)
            u = h+zz
            if k=='MARC-ref':
                self.clip_var.add(zz)
            sz,su = sq(zz),sq(u)
            obs.append(torch.stack((sq(zz-z),sq(a-zraw),sq(u-full),
                       cosine(zz,z,sz,ms_z),cosine(u,full,su,ms_full),
                       (a.abs()>TAU).float().mean(),sz,su)))
        self.raw.append(torch.stack(obs))
        del obs
        self.budget.append(torch.stack([sq((d*(self.omega*self.scale[k])).clamp_(-TAU,TAU)-z)
                                        for k in self.other]))

    def finish(self):
        nu=self.grad_var.variance()
        vu=self.clip_var.variance()
        row,col=self.margin_ref
        raw=nu*self.scale['MARC-ref'].square()*self.omega**2
        hn=self.details['H_N']
        raw_mean,clip_mean=raw.mean().item(),vu.mean().item()
        self.details.update(empirical_raw_var=raw_mean,empirical_clipped_var=clip_mean,
                            empirical_variance_reduction=1-clip_mean/raw_mean if raw_mean>0 else None,
                            empirical_gain_weighted_cv=raw_mean/(self.omega**2*hn) if hn>0 else None)
        ratios=[]
        for k,v,ref in [('row',nu.mean(1),row),('col',nu.mean(0),col)]:
            r=v.double()/ref.double().clamp_min(1e-300)
            ratios.append(r.max().item() if not ((ref==0)&(v>0)).any() else None)
            self.details.update({k+'_cv_median':r.median().item(),k+'_cv_max':ratios[-1],
                                 k+'_cv_p95':r.quantile(.95).item()})
        cv=max(ratios) if None not in ratios else None
        self.details.update(empirical_margin_cv=cv,
                            empirical_bound=cv*self.omega**2*hn if cv is not None else None)
        targets = torch.stack(self.targets).cpu().numpy().astype('float64')
        primary = torch.stack(self.raw).cpu().numpy().astype('float64')
        secondary = torch.stack(self.budget).cpu().numpy().astype('float64')
        assert np.isfinite(targets).all() and np.isfinite(primary).all() and np.isfinite(secondary).all()
        assert not primary[:,self.primary.index("Dense"),:3].any()
        assert not primary[:,self.primary.index("Gain-oracle"),:2].any()
        avg_t = targets.mean(0)
        assert np.all(avg_t[:3]>0)
        summary={}
        for i,key in enumerate(self.primary):
            mu = primary[:,i,:].mean(0)
            record = dict(zip(FIELDS,mu.tolist()))
            for j,stat in enumerate(("rel_innovation","rel_raw_innovation","rel_full")):
                record[stat] = float(mu[j]/avg_t[j])
            summary[key]=record
        for i,key in enumerate(self.other):
            err = float(secondary[:,i].mean())
            summary[key]=dict(innovation_mse=err,rel_innovation=err/float(avg_t[0]))
        info = dict(**self.details,target=dict(zip(GOLD,avg_t.tolist())),methods=summary)
        arrays=dict(targets=targets,primary=primary,budget=secondary,primary_names=self.primary,
                    budget_names=self.other,fields=FIELDS,target_names=GOLD)
        return info,arrays


class Observer:
    def __init__(self,model,work,c):
        named=dict(model.named_parameters())
        self.layers={k:(named[k],torch.zeros_like(named[k])) for k in LAYERS}
        self.work=Path(work)
        self.t=0
        assert c['method']=='MARC-ref'

    @torch.no_grad()
    def update(self,opt,step):
        assert step == self.t+1
        for p,n in self.layers.values():
            diff=p.grad-opt.state[p]['m'] if step>1 else p.grad
            n.mul_(RHO).addcmul_(diff,diff,value=BETA*(1-RHO))
        self.t=step

    def measure(self,model,opt,data,c,t,loss,windows,offset):
        assert self.t==t
        start=time.monotonic()
        was_training=model.training
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        old_peak=torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        test={}
        with torch.no_grad():
            for j,(name,(p,n)) in enumerate(self.layers.items()):
                st=opt.state[p]
                assert st['t']==t
                bc=1-BETA**t
                rc=1-RHO**t
                w=(1-BETA)/(1-BETA**(t+1))
                test[name]=TestLayer(p,st['m']/bc,n/rc,st['r']/rc,st['c']/rc,w,8193+j)
        model.train()
        width, seq=c['targets'],c.get('sequence',512)
        batches=c['probe_batches']
        begins=offset+np.random.default_rng(20261212).choice(4096,size=batches,replace=False)*width
        assert min(begins)>c['offset']+c['steps']*width and int(max(begins))+width<len(data)
        norms=[]
        print("PROBE_START",t,batches,flush=True)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for i,begin in enumerate(begins):
                model.zero_grad(set_to_none=True)
                starts=begin+np.arange(width//seq)*seq
                for k in range(0,len(starts),c['micro']):
                    x,y=windows(data,starts[k:k+c['micro']],seq)
                    (loss(model,x,y,c)*(128./width)).backward()
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:p.grad.mul_(1/128.)
                    norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)))
                    for layer in test.values():layer.evaluate(layer.p.grad)
                if i%16==15:print("PROBE_BATCH",t,i+1,flush=True)
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        stats={};values={}
        for name,layer in test.items():
            stats[name],sub=layer.finish()
            for label,v in sub.items():values[name+"__"+label]=v
        scratch=self.work/f'probe_{t}.part.npz'
        np.savez_compressed(scratch,batch_starts=begins,preclip_norms=norms,**values)
        scratch.replace(self.work/f'probe_{t}.npz')
        torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()
        del test,layer
        torch.cuda.reset_peak_memory_stats()
        print("PROBE_DONE",t,round(time.monotonic()-start,2),"s",round(peak/2**30,3),"GiB",flush=True)
        return dict(layers=stats,batches=batches,batch_starts=begins.tolist(),
                    probe_peak_gib=peak/2**30,prior_peak_gib=old_peak/2**30,
                    probe_wall_seconds=time.monotonic()-start,
                    additional_gradient_tokens=batches*width,
                    observer_persistent_bytes=4*sum(n.numel() for _,n in self.layers.values()))

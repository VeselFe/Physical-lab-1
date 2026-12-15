"""Контроль точного фронта и независимая оценка порядка на гладком решении."""
import numpy as np
from system import parameters, speed, compute_perturbation_energy
from implementations.model import simulate
from implementations.solvers import solve_moc_composite,solve_lax_friedrichs,solve_maccormack

NAMES={'MOC':'Характеристики','LF':'Лакс–Фридрихс','MC':'Мак-Кормак'}


def verification():
    p=parameters(lam=0.,V0=.5,P0=9*101325.,Nx=100)
    c=speed(p)
    expected=p['rho']*c*p['V0']
    period=4*p['L']/c
    items=[]
    for method in NAMES:
        s=simulate(p,0.,method=method,duration=2.1*period)
        assert s['stopped_reason']=='completed'
        diff=s['P'][:,-1]-p['P0']
        rise=np.where((diff[:-1]<=expected*.5)&(diff[1:]>expected*.5))[0]+1
        ev=compute_perturbation_energy(s['x'],s['P'],s['V'],s['Vg'],p)[0]
        parts=np.diff(s['t'][rise])
        assert len(parts)>=2
        items.append(dict(method=method,jump=diff[1],error=abs(diff[1]/expected-1),
                          period=parts.mean(),period_error=max(abs(parts/period-1)),
                          energy0=ev[0],energy_error=max(abs(ev/ev[0]-1))))
    return items


def profiles(cu):
    p=parameters(lam=0.,V0=.50,P0=9*101325.,Nx=100)
    dur=.4*p['L']/speed(p)
    data={}
    for method in NAMES:
        s=simulate(p,0.,method=method,cu=cu,duration=dur)
        idx=np.argmin(abs(s['t']-dur))
        data[method]=(s['P'][idx]-p['P0'])/(speed(p)*p['rho']*p['V0'])
    return s['x'],data


def convergence(cu=.5, grids=(40,80,160,320)):
    """До отражения CP=P0+ρcV0. Решаем уравнение крана аналитически.
    Форма τ(t) специально гладкая на концах, тестирует порядок без разрыва.
    """
    rows=[]
    for cells in grids:
        p=parameters(Nx=cells,lam=0.,V0=.5,P0=9*101325.)
        c=speed(p)
        tmax=.75*p['L']/c
        p['T_sim']=tmax
        def fraction(t):
            x=np.clip(t/tmax,0.,1.)
            return 1.-x**3*(10.-15.*x+6.*x*x)
        for method,solve in [('MOC',solve_moc_composite),('LF',solve_lax_friedrichs),('MC',solve_maccormack)]:
            arg=dict(Cu_max=cu) if method=='MOC' else dict(Cu=cu)
            s=solve(p,fraction,lambda u:u,**arg)
            k=int(np.argmin(abs(s['t']-tmax)))
            delay=s['t'][k]-(p['L']-s['x'])/c
            ratio=fraction(delay)
            # z=√((P−Pout)/(P0−Pout)). z² + α τ z = 1 + α.
            a=p['rho']*c*p['V0']/(p['P0']-p['P_out'])
            z=2*(1+a)/(np.sqrt((a*ratio)**2+4*(1+a))+a*ratio)
            exact=p['P_out']+(p['P0']-p['P_out'])*z*z
            err=np.max(abs(s['P'][k]-exact))/(p['rho']*c*p['V0'])
            order=np.log2(rows[-3]['error']/err) if len(rows)>=3 else None
            rows.append(dict(method=method,cells=cells,dx=p['L']/cells,error=err,order=order))
    return rows


def budget():
    """Условная стоимость шага — число обновлений внутренних узлов по стадиям."""
    records=[]
    for n in (160,114):
        for r in convergence(grids=(n,)):
            stages=2 if r['method']=='MC' else 1
            if (n==160)==(stages==1):
                records.append(dict(method=r['method'],cells=n,steps=int(1.5*n),
                                    work=int(1.5*n)*(n-1)*stages,error=r['error']))
    return records


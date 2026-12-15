"""Полные серии расчётов. Запуск из корня через python -m research.experiments."""
from pathlib import Path
import csv
import json
import numpy as np
from system import parameters, speed, travel, horizon
from implementations.model import simulate, outcome, LINEAR, TWO_STAGE, STARTS
from implementations.valve_optimization import optimize_valve
from implementations.vessel_volume import find_vessel_volume
from research.scheme_comparison import verification,convergence,budget
from research.multimaterial import series
from research.newton_vs_iteration import iterations

OUT=Path(__file__).resolve().parents[1]/'results'


def resistance_map(p):
    p=dict(p,Nx=40,Vg0=0.)
    rows=[]
    for v in np.linspace(.5,4,15):
        for t in np.r_[.1,np.arange(1.,21.)]:
            pp=dict(p,V0=float(v))
            if pp['P0']-pp['lam']*pp['L']/pp['D']*.5*pp['rho']*v**2<=pp['P_out']:
                obs=dict(status='invalid_initial',peak=None,min_abs=None,at=None)
            else:
                obs=outcome(simulate(pp,float(t)),pp)
            rows.append(dict(v=float(v),t=float(t),**obs))
    return rows


def time_study(p):
    """Прямой/непрямой удар, закон угла и влияние трения."""
    p=dict(p,Vg0=0.,Nx=60)
    rows=[]
    for lam in (0.,p['lam']):
        pp=dict(p,lam=lam)
        for ratio in np.unique(np.r_[np.geomspace(.13,16.,30),.5,1.,2.,4.,8.,2/travel(pp)]):
            t=travel(pp)*ratio
            for name,law in [('linear',LINEAR),('two',TWO_STAGE)]:
                obs=outcome(simulate(pp,float(t),law),pp)
                rows.append(dict(lam=lam,law=name,t=t,ratio=ratio,
                   normalized=(obs['peak']-1.)*p['P0']/(p['rho']*speed(p)*p['V0']),**obs))
    return rows


def write_table(name,data):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),delimiter=';')
        w.writeheader()
        w.writerows(data)


def clean(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value))


def reference(name):
    return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))


def store(name,value):
    (OUT/(name+'.json')).write_text(json.dumps(value,default=clean,ensure_ascii=False,
                                   allow_nan=False,indent=1),encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    p=parameters()
    print('Проверки и стык',flush=True)
    write_table('verification',verification())
    write_table('convergence',convergence())
    write_table('budget',budget())
    mixed=series()
    write_table('composite',[{k:v for k,v in row.items() if not isinstance(v,np.ndarray)}
                             for row in mixed])
    for d in mixed:
        np.savetxt(OUT/f"junction_{d['n']}_{d['method']}.csv",
          np.column_stack((d['x'],d['exact'],d['value'])),delimiter=';',
          header='x_m;exact;calculated',comments='')
    store('newton',[dict(opening=v,**iterations(v)) for v in (.2,.4,.6,.8)])
    print('Оптимизация трёх стартов',flush=True)
    opt=[]
    for label,law in STARTS.items():
        test=optimize_valve(2.,law,params=p)
        test['name']=label
        # Контроль оптимума без повторного подбора на вдвое более мелкой сетке.
        test['fine']=outcome(simulate(dict(p,Nx=2*p['Nx']),2.,test['nodes']),p)['peak']
        test['long']=outcome(simulate(p,2.,test['nodes'],duration=2*test['duration']),p)['peak']
        print(test,flush=True)
        opt.append(test)
    store('starts',opt)
    print('Определение объёма колпака',flush=True)
    for nx in (40,80,160):
        v=find_vessel_volume(dict(p,Nx=nx),.4)
        print(nx,v['volume'],v.get('long'),flush=True)
        store('vessel'+str(nx),v)
        write_table('volumes'+str(nx),v['samples'])
    print('Серия по времени',flush=True)
    t=time_study(p)
    store('time',t)
    write_table('time',t)
    print('Карта',flush=True)
    m=resistance_map(p)
    store('map',m)
    write_table('map',m)
    for material in ('Сталь','ПНД'):
        pp=parameters(material)
        a=simulate(pp,.4,duration=16.0)
        print(material, speed(pp),outcome(a,pp),flush=True)
        np.savetxt(OUT/('steel.csv' if material=='Сталь' else 'pe.csv'),
                   np.column_stack((a['t'],a['P'][:,-1],a['V'][:,-1])),delimiter=';',
                   header='t_s;P_gauge_Pa;V_m_s',comments='')
    print('Серии завершены',flush=True)


if __name__=='__main__':
    main()


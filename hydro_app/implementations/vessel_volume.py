"""Минимальный объём в заданном диапазоне. Все объёмы интерфейса в литрах."""
from math import ceil
from system import parameters,horizon
from implementations.model import simulate,outcome,LINEAR


def find_vessel_volume(params=None, close=.4, limit=1.5, max_l=100., tol=.02,
                       nodes=LINEAR, factor=1.):
    """Проверяем монотонность булева условия на сетке до бисекции.
    Остановка симуляции не считается подтверждением выполнения условия.
    Для всех объёмов используем один и тот же горизонт наблюдения.
    """
    if min(close,limit,max_l,tol,factor)<=0: raise ValueError("Проверьте диапазон и точность")
    p=dict(parameters() if params is None else params,Vg0=0.)
    end=factor*horizon(p,close,max_l)
    cache={}
    def check(v,duration=end):
        k=(v,duration)
        if k not in cache:
            run=simulate(dict(p,Vg0=v*.001),close,nodes,duration=duration)
            obs=outcome(run,p)
            if 'not_converged' in obs['status']:
                raise ArithmeticError("Метод Ньютона не сошёлся, увеличьте число ячеек.")
            obs.update(litres=v,ok=(obs['status']=='completed' and obs['peak']<=limit))
            cache[k]=obs
        return cache[k]

    samples=[check(v) for v in sorted(set([0.,max_l]+[x for x in
             [.1,.25,.5,1.,2.,3.,4.]+[5.*j for j in range(1,21)] if x<max_l]))]
    feasible=[q['ok'] for q in samples]
    result=dict(samples=samples,limit=limit,end=end,volume=None,
                monotone=feasible==sorted(feasible),tol=tol,bracket=None)
    if not result['monotone']:
        return dict(result,message="На сетке условие немонотонно. Единая бисекция неприменима.")
    if not any(feasible):
        return dict(result,message="На проверенной сетке нет допустимого объёма. Верхняя граница не является ответом.")
    j=feasible.index(True)
    lo=samples[max(j-1,0)]['litres']
    hi=samples[j]['litres']
    while hi-lo>tol:
        mid=(lo+hi)/2
        if check(mid)['ok']: hi=mid
        else: lo=mid
    value=min(max_l,ceil(hi*100-1.e-10)/100.)
    short=check(value)
    long=check(value,end*2)
    result.update(bracket=(lo,hi),short=short,long=long)
    if not short['ok'] or not long['ok'] or abs(short['peak']-long['peak'])>1.e-3:
        return dict(result,message="Пик не подтверждён на двойном горизонте. Увеличьте интервал наблюдения.")
    return dict(result,volume=value,message=("Колпак не нужен для этого критерия." if value==0 else
        "Указана проверенная верхняя оценка минимума на данной сетке."))


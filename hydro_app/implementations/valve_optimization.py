"""Оптимизация трёх внутренних узлов угла. Давление считается общим МОХ."""
import math
import numpy as np
from system import parameters, horizon
from implementations.model import LINEAR, simulate, outcome


def golden_section(f,a,b,tol=1.e-4):
    """Обе границы проверяются. В новой скобке вычисляем только одну новую точку."""
    if b<a or tol<=0: raise ValueError("Некорректный отрезок или точность")
    q=(math.sqrt(5.)-1)/2
    left,right=a,b
    u,v=b-q*(b-a),a+q*(b-a)
    fu,fv=f(u),f(v)
    while b-a>tol:
        if fu<=fv:
            b,v,fv=v,u,fu
            u=b-q*(b-a)
            fu=f(u)
        else:
            a,u,fu=u,v,fv
            v=a+q*(b-a)
            fv=f(v)
    return min((left,right,a,b,u,v,(a+b)/2),key=f)


def optimize_valve(T_close=2., initial_tau=None, *, params=None, sweeps=5, tol=.0015):
    """initial_tau — для совместимости имя прежнее, теперь это доли угла.
    Возвращаются узлы, исходный и оптимизированный пики и ход спуска.
    Невалидные режимы не могут быть приняты как лучший результат.
    """
    p=dict(parameters() if params is None else params,Vg0=0.)
    if T_close<=0: raise ValueError("Время закрытия должно быть положительным")
    start=tuple(LINEAR if initial_tau is None else initial_tau)
    duration=horizon(p,T_close)
    seen={}
    def cost(nodes):
        key=tuple(float(v) for v in nodes)
        if key not in seen:
            s=outcome(simulate(p,T_close,key,duration=duration),p)
            seen[key]=s['peak'] if s['status']=='completed' else math.inf
        return seen[key]
    init=cost(start)
    nodes=list(start)
    history=[init]
    for _ in range(sweeps):
        old=nodes.copy()
        for i in (1,2,3):
            # При движении внутри [правый сосед, левый сосед] все угловые
            # приращения неотрицательны. Монотонность между узлами даёт Эрмит.
            lo,hi=nodes[i+1],nodes[i-1]
            if hi-lo<tol: continue
            def f(x):
                trial=nodes.copy()
                trial[i]=x
                return cost(trial)
            grid=sorted(set(np.linspace(lo,hi,9).tolist()+[nodes[i]]))
            values=list(map(f,grid))
            candidates=[nodes[i]]+grid
            for j in range(1,len(grid)-1):
                if (math.isfinite(values[j]) and
                    values[j]<=min(values[j-1],values[j+1]) and
                    values[j]<max(values[j-1],values[j+1])):
                    candidates.append(golden_section(f,grid[j-1],grid[j+1],tol))
            # Минимум может лежать и вплотную к границе области поиска.
            for a,b in [(0,1),(-1,-2)]:
                if values[a]<values[b]:
                    candidates.append(golden_section(f,min(grid[a],grid[b]),max(grid[a],grid[b]),tol))
            nodes[i]=min(candidates,key=f)
        history.append(cost(nodes))
        if max(abs(x-y) for x,y in zip(old,nodes))<tol: break
    if not math.isfinite(cost(nodes)):
        raise ValueError("Для этого старта не найден допустимый режим без кавитации и подсоса.")
    return dict(nodes=tuple(nodes),initial=init,peak=cost(nodes),history=history,
                start=start,calls=len(seen),duration=duration)


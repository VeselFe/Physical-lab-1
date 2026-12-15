"""Сопоставление методов на одной невязке и одном старте."""
from math import sqrt
from system import parameters,speed
from implementations.newton_method import solve_right_boundary_newton


def iterations(opening,guess=2.e5,CP=1.5e6,tolerance=1.e-8,max_iter=70):
    p=parameters(lam=0.,V0=1.,P0=2.*101325.)
    Z=p['rho']*speed(p)
    kv=opening*p['V0']/sqrt(p['P0'])
    def residual(x):
        return (CP-x)/Z-kv*sqrt(max(x,0.))
    histories={}
    for name in ('Ньютон','Простая итерация'):
        x=guess
        hist=[abs(residual(x))]
        status='лимит итераций'
        for _ in range(max_iter):
            if name=='Ньютон':
                # Один шаг той же формулы, что и в полном решателе.
                x=solve_right_boundary_newton(CP,x,opening,0.,0.,.001,p['P0'],
                  p['P0']+p['P_atm'],speed(p),p,max_iter=1)[0]
            else:
                x=CP-Z*kv*sqrt(x)
                if x<0:
                    status='вне области P ≥ 0'
                    break
            hist.append(abs(residual(x)))
            if hist[-1]<=tolerance:
                status='сошёлся'
                break
        histories[name]=dict(errors=hist,status=status,count=len(hist)-1+int(x<0),value=x)
    exact=(2*CP/(sqrt((Z*kv)**2+4*CP)+Z*kv))**2
    histories['slope']=Z*kv/(2*sqrt(exact))
    histories['exact']=exact
    return histories


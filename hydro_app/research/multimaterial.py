"""Волна пересекает стык ПНД и стали. Один диаметр, нулевое трение."""
import numpy as np
from system import parameters, speed
from implementations.solvers import solve_moc_composite


def composite(n=160,interp='linear'):
    a=parameters('Сталь',lam=0.,L=500.,V0=.5,Nx=n)
    b=parameters('ПНД',lam=0.,L=500.,V0=.5,Nx=n)
    L=a['L']
    ca,cb=speed(a),speed(b)
    arrival=L/cb
    # После стыка волна проходит половину стали, до отражения от резервуара.
    end=arrival+.5*L/ca
    result=solve_moc_composite(dict(a,L=2*L,T_sim=end),lambda t:0.,lambda x:0.,
                                segments=[a,b],interp=interp)
    if result['stopped_reason']!='completed':
        raise ArithmeticError(result['stopped_reason'])
    t=result['t'][-1]
    x=result['x']
    d0=a['rho']*cb*a['V0']
    transmitted=2*ca/(ca+cb)
    left=L-ca*(t-arrival)
    right=L+cb*(t-arrival)
    exact=np.where(x<left,0.,np.where(x<=right,transmitted,1.))
    val=(result['P'][-1]-a['P0'])/d0
    err=np.trapezoid(abs(val-exact),x)/(2*L)
    return dict(n=n,method=interp,time=t,arrival=arrival,ca=ca,cb=cb,err=err,
                x=x,exact=exact,value=val,dx=2*L/n,left=left,right=right)


def series():
    return [composite(n,method) for n in (80,160,320) for method in ('linear','cubic')]


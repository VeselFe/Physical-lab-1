"""Нелинейная граница. P и CP в Па, Vg в м³, Q в м³/с."""
from math import pi, sqrt, isfinite


def solve_right_boundary_newton(CP, P_guess, tau, Vg_prev, Q_vessel_prev, dt,
                                dP0, P_abs_0, c, params, tol_rel=1e-12,
                                tol_abs=1e-6, max_iter=50):
    """Ньютон с ограничением шага. Остаток нормирован на скорость потока."""
    Z = params['rho']*c
    p_out = params['P_out']
    atm = params.get('P_atm',101325.)
    v0 = params['V0']
    vg0 = params.get('Vg0',0.)
    gamma = params.get('gamma',1.4)
    A = pi*params['D']**2/4
    kv = tau*v0/sqrt(dP0)
    if not vg0 and not tau:
        return CP, 0., 0., 0., 0, 'ok'
    if vg0<=0 and CP<=p_out:
        return CP,0.,0.,0.,0,('air_ingestion' if CP<p_out else 'ok')
    # Невязка баланса узла в м/с. Трапеции для dVg/dt = -Qg.
    def evaluate(p):
        f = (CP-p)/Z
        df = -1/Z
        vg = flow = 0.
        if vg0>0:
            vg = vg0*(P_abs_0/(p+atm))**(1/gamma)
            flow = 2*(Vg_prev-vg)/dt-Q_vessel_prev
            f -= flow/A
            df -= 2*vg/(A*gamma*dt*(p+atm))
        if tau and p>p_out:
            s = sqrt(p-p_out)
            f -= kv*s
            df -= kv/(2*s)
        return f,df,vg,flow

    if vg0 and tau and evaluate(p_out)[0]<0:
        return p_out,(CP-p_out)/Z,Vg_prev,Q_vessel_prev,0,'air_ingestion'
    floor = p_out if tau else -atm+1.e-5
    p = max(P_guess,floor+1.e-6)
    for j in range(1,max_iter+1):
        f,df,vg,flow = evaluate(p)
        # Сумма обусловленных округлением ошибок объёма при малом dt.
        limit = tol_rel*max(v0,1.)+tol_abs/Z+2.e-15*vg/(A*dt)
        if abs(f)<=limit:
            return p,(CP-p)/Z,vg,flow,j,'ok'
        trial = p-f/df
        if not isfinite(trial):
            break
        if trial<=floor:
            trial = (floor+p)/2
        if trial==p:
            break
        p=trial
    f,df,vg,flow=evaluate(p)
    return p,(CP-p)/Z,vg,flow,max_iter,'not_converged'


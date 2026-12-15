"""Единая характеристика крана и запуск исходных расчётных схем."""
from functools import lru_cache
import numpy as np
from research.interpolation import NaturalCubicSpline,MonotonePCHIP
from implementations.solvers import (solve_moc,solve_moc_composite,
                                      solve_lax_friedrichs,solve_maccormack)
from system import horizon,travel

# Учебная монотонная таблица. Угол от закрытого положения в градусах.
ANGLES = (0.,10.,20.,30.,40.,50.,60.,70.,80.,90.)
OPENING = (0.,.23,.43,.60,.73,.83,.91,.96,.988,1.)
_spline = NaturalCubicSpline(ANGLES,OPENING)
LINEAR = (1.,.75,.5,.25,0.)
TWO_STAGE = (1.,.60,.38,.19,0.)
STARTS = {'Равномерный':LINEAR,'Двухступенчатый':TWO_STAGE,
          'Медленное начало':(1.,.95,.80,.45,0.)}


def opening(angle):
    if angle<=0: return 0.
    if angle>=90: return 1.
    return max(0.,min(1.,_spline(angle)))


def angle_law(close,nodes=LINEAR):
    if close<0: raise ValueError('Время закрытия не может быть отрицательным')
    if close==0: return lambda t:0.
    values=np.asarray(nodes,dtype=float)
    if (values.shape!=(5,) or not np.all(np.isfinite(values)) or values[0]!=1
        or values[-1]!=0 or np.any(np.diff(values)>0)):
        raise ValueError('Пять узлов должны монотонно убывать от 1 до 0')
    return MonotonePCHIP(np.linspace(0.,close,5),90*values)


def simulate(p, close, nodes=LINEAR, *, method='MOC', cu=1., duration=None, interp='linear'):
    """Все сравнения пользуются одинаковыми физическими и граничными условиями."""
    if duration is None: duration=horizon(p,close)
    p=dict(p,T_sim=duration)
    angle=angle_law(close,nodes)
    if method=='MOC':
        if cu==1.:
            return solve_moc(p,angle,opening)
        return solve_moc_composite(p,angle,opening,interp=interp,Cu_max=cu)
    s={'LF':solve_lax_friedrichs,'MC':solve_maccormack}[method]
    return s(p,angle,opening,Cu=cu)


def outcome(result,p):
    i=int(np.argmax(result['P'][:,-1]))
    return dict(peak=float(result['P'][i,-1]/p['P0']),at=float(result['t'][i]),
                min_abs=float(np.min(result['P'])+p.get('P_atm',101325.)),
                status=result['stopped_reason'])


def reason(status):
    if status=='completed':return 'Расчёт завершён'
    if 'cavitation' in status: return 'Кавитация'
    if 'air_ingestion' in status:return 'Подсос воздуха'
    if 'not_converged' in status:return 'Ньютон не сошёлся'
    return status


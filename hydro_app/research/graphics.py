"""Графики лабораторной работы для приложения и печати."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from system import parameters,speed,travel
from implementations.model import LINEAR,TWO_STAGE,angle_law,opening,simulate,reason
from research.scheme_comparison import profiles,convergence,NAMES
from research.multimaterial import composite
from research.newton_vs_iteration import iterations
from research.experiments import OUT,reference

ink='#17324B'
cool='#195CB0'
teal='#007469'
red='#C04E24'
gray='#718699'
palette=(ink,teal,red)


def fmt(x,n=2):
    return f'{x:.{n}f}'.replace('.',',').replace('-','−')


def canvas(n=1,height=3.75):
    f,axs=plt.subplots(1,n,figsize=(10,height),squeeze=False,layout='constrained')
    for a in axs[0]:
        a.spines[['right','top']].set_visible(False)
        a.spines[['bottom','left']].set_color('#BCCDD3')
        a.set_axisbelow(True)
        a.grid(axis='y',alpha=.32,lw=.75,color='#90A4B4')
        a.tick_params(colors=ink,labelsize=9)
        for axis in (a.xaxis,a.yaxis):
            axis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'.replace('.',',')))
    return f,axs[0]


def legend(a,**kw):
    a.legend(fontsize=8.6,framealpha=.9,edgecolor='none',**kw)


def trace(s,p):
    fig,(a,b)=canvas(2,3.45)
    a.plot(s['t'],s['P'][:,-1]*1e-6,c=cool,lw=1.8,label='У крана')
    a.axhline(p['P0']*1e-6,c=gray,ls='--',label='Давление в резервуаре')
    a.set(xlabel='Время, с',ylabel='Избыточное давление, МПа')
    legend(a)
    if p.get('Vg0',0)>0:
        b.plot(s['t'],s['Vg']*1000,c=teal,lw=1.8)
        b.set(xlabel='Время, с',ylabel='Объём воздуха в колпаке, л')
    else:
        b.plot(s['t'],s['V'][:,0],label='У резервуара',color=teal)
        b.plot(s['t'],s['V'][:,-1],label='У крана',color=red)
        b.set(xlabel='Время, с',ylabel='Скорость воды, м/с')
        legend(b)
    return fig


def profile(s,j):
    fig,(a,b)=canvas(2,3.2)
    for ax,k,m,col,y in [(a,'P',1e-6,cool,'Избыточное давление, МПа'),(b,'V',1.,teal,'Скорость, м/с')]:
        ax.plot(s['x'],s[k][j]*m,lw=2,c=col)
        vals=s[k]*m
        pad=.05*max(.01,np.ptp(vals))
        ax.set(xlabel='Координата, м',ylabel=y,ylim=(np.min(vals)-pad,np.max(vals)+pad))
    return fig


def characteristics():
    p=parameters(lam=0.,V0=.5,P0=9*101325.)
    T=travel(p)
    s=simulate(p,0,duration=2.25*T)
    fig,(a,b)=canvas(2,3.75)
    a.grid(False)
    f=a.pcolormesh(s['x'],s['t'],(s['P']-p['P0'])/1e6,cmap='RdBu_r',shading='auto',rasterized=True)
    fig.colorbar(f,ax=a,label='Изменение давления, МПа',shrink=.86)
    for j in range(5):
        a.plot([p['L'],0] if j%2==0 else [0,p['L']],[j*T/2,(j+1)*T/2],
               color='#272628',ls='--',lw=1.15)
    a.set(xlabel='Координата, м',ylabel='Время, с',ylim=(0,2.25*T),xlim=(0,p['L']))
    for name,col in [('Сталь',cool),('ПНД',teal)]:
        pp=parameters(name)
        d=simulate(pp,.4,duration=16.)
        b.plot(d['t'],d['P'][:,-1]/1.e6,lw=1.4,label=name,color=col)
    b.set(xlabel='Время, с',ylabel='Давление у крана, МПа',xlim=(0,16))
    legend(b,ncol=2,loc='upper right')
    return fig


def fronts():
    fig,axs=canvas(2,3.35)
    for a,cu in zip(axs,[1.,.5]):
        x,data=profiles(cu)
        for k,col,ls in zip(NAMES,palette,['-','--',':']):
            a.plot(x,data[k],color=col,label=NAMES[k],lw=2.,ls=ls)
        a.set(xlim=(205,395),ylim=(-.08,1.27),xlabel='Координата, м',ylabel='ΔP / (ρcV₀)',title='Cu = '+fmt(cu,1))
        legend(a,loc='upper left')
    return fig


def numerical():
    rows=convergence()
    fig,(a,b)=canvas(2,3.6)
    for k,col in zip(NAMES,palette):
        d=[r for r in rows if r['method']==k]
        a.loglog([r['dx'] for r in d],[r['error'] for r in d],'-o',color=col,ms=4,
                 label=NAMES[k]+'  p ≈ '+fmt(d[-1]['order']))
    a.set(xlabel='Шаг по длине, м',ylabel='Нормированная ошибка давления')
    a.set_ylim(3e-5,.15)
    a.set_xticks([1.5625,3.125,6.25,12.5],['1,56','3,13','6,25','12,50'])
    a.minorticks_off()
    a.plot([5,10,10,5],[.00012,.00012,.00048,.00012],color=gray,lw=1.)
    a.text(7.1,.00006,'×2',fontsize=8,ha='center')
    a.text(10.3,.00021,'×4',fontsize=8)
    legend(a,loc='upper left')
    # Размещаем легенду за пределами сетки, чтобы не закрывать данные.
    a.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=1,fontsize=8,frameon=False)
    for method,c,name in [('linear',red,'Линейная'),('cubic',teal,'Кубическая')]:
        s=composite(320,method)
        b.plot(s['x'],s['value'],color=c,lw=1.75,label=name)
    b.plot([0,s['left'],s['left'],s['right'],s['right'],1000],
           [0,0,2*s['ca']/(s['ca']+s['cb']),2*s['ca']/(s['ca']+s['cb']),1,1],
           color=ink,ls='--',label='Точный профиль')
    b.axvline(500,color=gray,ls=':',lw=1.)
    b.set(xlabel='Координата, м',ylabel='ΔP / (ρc ПНД V₀)',ylim=(-.2,2.05))
    legend(b,loc='lower right')
    return fig


def joint(n):
    fig,(a,)=canvas(1,3.65)
    for met,col,label in [('linear',red,'Линейная'),('cubic',teal,'Кубическая')]:
        s=composite(n,met)
        a.plot(s['x'],s['value'],c=col,label=label,lw=2)
    a.plot(s['x'],s['exact'],drawstyle='steps-mid',color=ink,ls='--',label='Точный профиль')
    a.axvline(500,ls=':',c=gray,label='Стык')
    a.set(xlabel='Координата, м',ylabel='Нормированный скачок давления')
    legend(a,loc='lower right')
    return fig


def residuals(v):
    q=iterations(v)
    fig,(a,)=canvas(1,3.35)
    for name,col in [('Ньютон',teal),('Простая итерация',red)]:
        a.semilogy(np.maximum(q[name]['errors'],1e-16),'-o',color=col,label=name,ms=4)
    a.axhline(1e-8,ls='--',c=gray,label='Допуск')
    a.set(xlabel='Номер итерации',ylabel='Модуль невязки, м/с')
    legend(a)
    return fig


def valves(p,t,opt):
    fig,(a,b)=canvas(2,3.5)
    tt=np.linspace(0,t,321)
    for law,name,c in [(LINEAR,'Равномерный',gray),(opt['start'],'Начальный',red),(opt['nodes'],'После поиска',teal)]:
        if name=='Начальный' and tuple(law)==LINEAR: continue
        angle=angle_law(t,law)
        a.plot(tt,[angle(x) for x in tt],label=name,c=c,lw=1.9)
        d=simulate(dict(p,Vg0=0.),t,law)
        b.plot(d['t'],d['P'][:,-1]/p['P0'],label=name,c=c,lw=1.55)
    a.scatter(np.linspace(0,t,5),np.array(opt['nodes'])*90,c=teal,zorder=4,s=19)
    a.set(xlabel='Время, с',ylabel='Угол от закрытого положения, °',ylim=(-5,98))
    b.set(xlabel='Время, с',ylabel='Давление у крана / P₀')
    legend(a)
    return fig


def vessel(v):
    fig,(a,)=canvas(height=3.45)
    good=[x for x in v['samples'] if x['status']=='completed']
    bad=[x for x in v['samples'] if x['status']!='completed']
    a.plot([x['litres'] for x in good],[x['peak'] for x in good],'-o',ms=4,c=cool,label='Завершённый расчёт')
    if bad:a.scatter([x['litres'] for x in bad],[x['peak'] for x in bad],marker='x',c=red,label='Расчёт прерван')
    a.axhline(v['limit'],ls='--',color=red,label='Предел '+fmt(v['limit'],1))
    if v['volume'] is not None:
        a.axvline(v['volume'],color=teal,ls=':',label=fmt(v['volume'])+' л')
    a.set(xlabel='Начальный объём газа, л',ylabel='Пиковое давление / P₀')
    legend(a,loc='upper right')
    return fig


def closing(rows):
    fig,(a,b)=canvas(2,3.75)
    for law,color,name in [('linear',cool,'Равномерный'),('two',teal,'Двухступенчатый')]:
        for lam,ls in [(0.,'--'),(.02,'-')]:
            v=[r for r in rows if r['lam']==lam and r['law']==law]
            a.plot([r['ratio'] for r in v],[r['normalized'] for r in v],c=color,ls=ls,
                   label=name+' · λ = '+fmt(lam),lw=1.65)
        angle=angle_law(1.,LINEAR if law=='linear' else TWO_STAGE)
        ts=np.linspace(0,1,241)
        b.plot(ts,[opening(angle(t)) for t in ts],color=color,label=name,lw=2.)
    a.axvline(1.,c=gray,ls=':',lw=1.)
    a.set(xscale='log',xlabel='Время закрытия / (2L/c)',ylabel='(Pмакс − P₀) / (ρcV₀)',ylim=(0,1.09))
    a.set_xticks([.2,.5,1,2,5,10],['0,2','0,5','1','2','5','10'])
    b.set(xlabel='Доля времени закрытия',ylabel='Относительное открытие τ')
    legend(a,loc='upper right',bbox_to_anchor=(1,1.26),ncol=2)
    legend(b)
    return fig


def domain(rows):
    fig,(a,)=canvas(height=4.35)
    vel=np.unique([r['v'] for r in rows])
    times=np.unique([r['t'] for r in rows])
    def code(s):
        if s=='completed':return 0
        if 'cavitation' in s:return 1
        if 'air_ingestion' in s:return 2
        if 'invalid_initial' in s:return 3
        return 4
    arr=np.array([code(r['status']) for r in rows]).reshape(len(vel),len(times))
    colors=['#53B7AB','#DE714C','#EAC469','#8B99AC','#7C4E85']
    names=['Допустимо','Кавитация','Подсос воздуха','Нет начального потока','Нет сходимости']
    a.grid(False)
    a.imshow(arr,origin='lower',aspect='auto',cmap=ListedColormap(colors),vmin=-.5,vmax=4.5,interpolation='nearest')
    a.set_xticks(np.arange(len(times)),[fmt(t,1) if t<1 else fmt(t,0) for t in times],fontsize=8)
    a.set_yticks(np.arange(len(vel))[::2],[fmt(v,1) for v in vel[::2]])
    a.set(xlabel='Время закрытия, с',ylabel='Начальная скорость, м/с')
    a.legend(handles=[Patch(facecolor=colors[i],label=names[i]) for i in np.unique(arr)],
             loc='lower center',bbox_to_anchor=(.5,1.01),ncol=4,fontsize=9,frameon=False)
    return fig


def invariants():
    from system import compute_perturbation_energy
    p=parameters(lam=0.,V0=.5,P0=9*101325.,Nx=100)
    T=2*travel(p)
    fig,(a,b)=canvas(2,3.55)
    for k,col,ls in zip(NAMES,palette,['-','--',':']):
        s=simulate(p,0.,method=k,duration=2.1*T)
        E=compute_perturbation_energy(s['x'],s['P'],s['V'],s['Vg'],p)[0]
        b.plot(s['t'],(E/E[0]-1)*1e16,color=col,ls=ls,label=NAMES[k],lw=1.7)
    a.plot(s['t'],(s['P'][:,-1]-p['P0'])/1e6,c=cool,lw=2.0,label='Расчёт')
    for k in [-1,1]:
        a.axhline(k*speed(p)*p['rho']*p['V0']/1e6,color=red,lw=1.5,ls='--',
                  label='Пределы ±ρcV₀' if k==1 else None)
    a.set(xlabel='Время, с',ylabel='Изменение давления, МПа',ylim=(-.79,.79))
    b.set(xlabel='Время, с',ylabel='(E / E₀ − 1) × 10¹⁶',ylim=(-9,11))
    legend(a,loc='center',ncol=2)
    legend(b,loc='upper left')
    return fig


def main():
    from matplotlib.backends.backend_pdf import PdfPages
    optimal=min(reference('starts'),key=lambda x:x['peak'])
    figs={'invariants':invariants(),'fronts':fronts(),'numerical':numerical(),'characteristics':characteristics(),
          'closing':closing(reference('time')),'valves':valves(parameters(),2.,optimal),
          'vessel':vessel(reference('vessel80')),'domain':domain(reference('map'))}
    with PdfPages(OUT/'figures.pdf') as doc:
        for name,f in figs.items():
            f.savefig(OUT/(name+'.png'),dpi=175)
            doc.savefig(f)
            plt.close(f)


if __name__=='__main__':
    main()


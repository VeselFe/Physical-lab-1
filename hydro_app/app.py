"""Интерфейс А4. Все интерактивные расчёты используют модули проекта."""
from io import StringIO
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from system import ATM, MATERIALS, parameters, travel, speed, horizon, initialize_steady_state
from implementations.model import simulate, outcome, reason, STARTS, ANGLES, OPENING
from implementations.valve_optimization import optimize_valve
from implementations.vessel_volume import find_vessel_volume
from research.scheme_comparison import NAMES, verification, convergence
from research.multimaterial import composite
from research.newton_vs_iteration import iterations
from research.experiments import OUT, reference
from research import graphics as g
from research.graphics import fmt

st.set_page_config(page_title="А4 · Гидроудар",layout="wide")
BASE=Path(__file__).resolve().parent
MENU={'Расчёты':['Волна в трубе','Сравнение трёх схем','Граница у крана',
                'Оптимизация закрытия','Подбор колпака'],
      'Исследования':['Фронт и сходимость','Стык двух материалов','Зависимость от старта',
                      'Время закрытия и трение','Сталь и полиэтилен','Карта применимости'],
      'Проверка и материалы':['Проверки модели','Анимация','Формулы и файлы']}
REF='Сталь, 500 м, диаметр 100 мм, D/e = 40, V₀ = 0,6 м/с, P₀ = 8 атм, λ = 0,02.'


def show(plot):
    try:
        st.pyplot(plot,width='stretch')
    finally:
        plt.close(plot)


def saved(name):
    st.image(str(OUT/name),width='stretch')


def download(path,caption):
    if path.is_file():
        st.download_button(caption,path.read_bytes(),path.name,key=path.name)


def metrics(**kw):
    for c,(name,value) in zip(st.columns(len(kw)),kw.items()):
        c.metric(name,value)


@st.cache_data(show_spinner=False,max_entries=5)
def solve(p,t,law,method,cu,interp):
    return simulate(p,t,law,method=method,cu=cu,interp=interp)


@st.cache_data(show_spinner=False,max_entries=10)
def optimise(p,t,law):
    return optimize_valve(t,law,params=p)


@st.cache_data(show_spinner=False,max_entries=10)
def size(p,t,law):
    return find_vessel_volume(p,t,nodes=law)


def controls(page):
    with st.sidebar:
        st.divider()
        st.subheader('Начальные условия')
        material=st.selectbox('Материал',list(MATERIALS))
        young,sdr=MATERIALS[material]
        if material=='ПНД':
            young=st.number_input('Модуль Юнга, ГПа',.8,1.2,1.,.05)*1e9
        lo,hi=(11.,26.) if material=='ПНД' else (30.,100.)
        ratio=st.number_input('D/e',lo,hi,sdr,1.,key='sdr'+material)
        length=st.number_input('Длина, м',100.,2000.,500.,50.)
        dia=st.number_input('Диаметр, мм',50.,500.,100.,10.)/1000
        v=st.number_input('Скорость, м/с',.5,4.,.6,.05)
        pressure=st.number_input('Давление P₀, атм (изб.)',2.,10.,8.,.5)
        lam=st.number_input('Коэффициент трения λ',0.,.08,.02,.005,format='%.3f')
        t=st.number_input('Время закрытия, с',.1,20.,2. if page==3 else .4,.1,key='time'+str(page))
        law_name=st.selectbox('Начальный закон' if page==3 else 'Закон поворота',list(STARTS))
        litres=st.number_input('Объём воздуха, л',0.,100.,0.,.5) if page<2 else 0.
        nx=st.selectbox('Число ячеек',[40,80,160,320] if page<2 else [40,80,160],index=1)
    p=parameters(material,L=length,D=dia,e=dia/ratio,E=young,V0=v,P0=pressure*ATM,
                 lam=lam,Nx=nx,Vg0=litres*.001)
    _,_,dp=initialize_steady_state(np.array([0.,length]),p)
    st.caption(f'Скорость волны {fmt(speed(p),1)} м/с. Двойной пробег {fmt(travel(p),3)} с. '
               f'Начальный перепад на кране {fmt(dp/1e6,3)} МПа.')
    return p,t,law_name


def wave(compare):
    p,t,name=controls(int(compare))
    method='MOC'
    cu=1.
    interp='linear'
    if compare:
        a,b,c=st.columns(3)
        method=a.selectbox('Схема для подробного графика',list(NAMES),format_func=NAMES.get)
        cu=b.selectbox('Число Куранта',[1.,.5])
        if cu<1:
            interp=c.selectbox('Интерполяция в МОХ',['linear','cubic'],format_func=lambda x:
                               'Линейная' if x=='linear' else 'Кубическая')
        rows=[]
        for key,label in NAMES.items():
            r=solve(p,t,STARTS[name],key,cu,interp)
            q=outcome(r,p)
            rows.append({'Метод':label,'Пик / P₀':fmt(q['peak'],5) if q['status']=='completed' else '—',
                        'Окончание, с':fmt(r['t'][-1],4),'Состояние':reason(q['status'])})
            if key==method: s=r
        st.table(rows)
    else:
        s=solve(p,t,STARTS[name],method,cu,interp)
    info=outcome(s,p)
    if info['status']=='completed':
        metrics(**{'Пиковое давление':fmt(info['peak']*p['P0']/1e6,3)+' МПа',
                   'Пик / P₀':fmt(info['peak'],4),'Момент пика':fmt(info['at'],3)+' с',
                   'Мин. абсолютное':fmt(info['min_abs']/1000,1)+' кПа'})
    else:
        st.warning(reason(info['status'])+' при t = '+fmt(s['t'][-1],4)+
            ' с. Однофазный расчёт прерван. Показана только часть траектории, полный пик неизвестен.')
    show(g.trace(s,p))
    st.subheader('Распределение вдоль трубы')
    k=st.slider('Номер временного слоя',0,len(s['t'])-1,min(len(s['t'])-1,round(.5*min(t,travel(p))/s['dt'])))
    st.caption(f"Момент {fmt(s['t'][k],4)} с. Шаг {fmt(s['dt']*1000,3)} мс. Максимум итераций Ньютона за шаг — {max(s['iters'])}.")
    show(g.profile(s,k))
    buf=StringIO()
    np.savetxt(buf,np.column_stack((s['t'],s['P'][:,-1],s['V'][:,-1],s['Vg']*1000,s['iters'])),
               delimiter=';',header='t_s;P_gauge_Pa;V_pipe_m_s;Vg_L;iterations',comments='')
    st.download_button('Скачать показания у крана',buf.getvalue().encode('utf-8-sig'),method+'_valve.csv','text/csv')


def boundary():
    st.write('При известной приходящей характеристике нужно найти давление, при котором расход воды '
             'из трубы совпадает с расходом через кран. В этом опыте колпака нет.')
    st.latex(r'F(P)=\frac{C_+-P}{\rho c}-\tau V_0\sqrt{P/\Delta P_0}=0')
    st.caption('C₊ = 1,5 МПа, P₀ = 2 атм, V₀ = 1 м/с, начальное приближение 0,2 МПа, допуск 10⁻⁸ м/с.')
    v=st.slider('Степень открытия τ',.05,1.,.6,.05)
    q=iterations(v)
    st.table([{'Метод':k,'Шагов':q[k]['count'],'Исход':q[k]['status'],
               'Корень, МПа':fmt(q[k]['value']*1e-6,6) if q[k]['status']=='сошёлся' else '—'}
               for k in ('Ньютон','Простая итерация')])
    show(g.residuals(v))
    st.write(f"Модуль производной итерационной функции в корне равен {fmt(q['slope'],3)}. "
             'Если он больше единицы, малая ошибка вблизи решения растёт. '
             'При выходе из области корня график заканчивается на последнем допустимом шаге.')


def best_law(p,t,d):
    metrics(**{'Исходный пик / P₀':fmt(d['initial'],5) if np.isfinite(d['initial']) else 'Прерван',
        'Найденный пик / P₀':fmt(d['peak'],5),'Расчётов':str(d['calls']),
        'Время наблюдения':fmt(d['duration'])+' с'})
    show(g.valves(p,t,d))
    st.table([{'Время, с':fmt(t*i/4,3),'Угол до поиска, °':fmt(90*a,3),
               'Угол после поиска, °':fmt(90*b,3)} for i,(a,b) in enumerate(zip(d['start'],d['nodes']))])
    st.caption('Пики по проходам с учётом старта  ·  '+'   →   '.join(
        fmt(v,5) if np.isfinite(v) else 'прерван' for v in d['history']))
    st.write('Внутренние узлы изменяются между соседними углами. После грубого перебора '
             'метод золотого сечения уточняет минимум. Поиск сохраняет лучшее допустимое решение. '
             'Вкладка «Зависимость от старта» сравнивает три начальных закона.')


def calculate(opt):
    p,t,name=controls(3 if opt else 4)
    law=STARTS[name]
    if opt:
        st.write('Ищем наименьший пик у крана при фиксированной длительности закрытия без колпака. '
                 'Угол меняется монотонно от 90° до 0°.')
        default=p==parameters() and t==2.
    else:
        st.write('Ищем начальный объём воздуха от 0 до 100 л, при котором пик у крана не выше 1,5 P₀. '
                 'Сначала проверяем условие на сетке объёмов, затем уточняем границу делением пополам.')
        default=p==parameters(Nx=p['Nx']) and t==.4 and name=='Равномерный'
    key=('valve' if opt else 'vessel',tuple(sorted(p.items())),t,name)
    if st.button('Пересчитать по выбранным параметрам',type='primary'):
        with st.spinner('Выполняются последовательные расчёты. На мелкой сетке это может занять несколько минут.'):
            d=optimise(p,t,law) if opt else size(p,t,law)
            st.session_state['last_'+str(opt)]=(key,d)
    old,data=st.session_state.get('last_'+str(opt),(None,None))
    if old==key:
        d=data
    elif default:
        st.caption('Сохранённая серия для текущих параметров. Кнопка выше повторяет расчёт.')
        d=next(x for x in reference('starts') if x['name']==name) if opt else reference('vessel'+str(p['Nx']))
    else:
        st.info('Параметры изменились. Нажмите кнопку, чтобы выполнить новую серию.')
        return
    if opt:
        best_law(p,t,d)
        return
    if d['volume'] is None:
        st.warning(d['message'])
    else:
        metrics(**{'Начальный объём':fmt(d['volume'])+' л','Пик / P₀':fmt(d['long']['peak'],6),
                   'Время пика':fmt(d['long']['at'],3)+' с','Контрольный интервал':fmt(2*d['end'])+' с'})
        st.write(d['message'])
        if d['volume']>0:
            st.caption('Последние границы поиска в литрах  ·  '+fmt(d['bracket'][0],5)+' и '+fmt(d['bracket'][1],5)+
                       '. Объём округлён вверх до сотых долей литра.')
    show(g.vessel(d))
    st.caption('Крестиком отмечен максимум до остановки, если расчёт прерван. Такой режим не проходит проверку. '
               'Перебор по сетке не доказывает монотонность между её узлами.')
    with st.expander('Показать перебор'):
        st.table([{'Объём, л':fmt(r['litres']),'Пик / P₀':fmt(r['peak'],5) if r['status']=='completed' else '—',
                   'Состояние':reason(r['status']),'Условие выполнено':'Да' if r['ok'] else 'Нет'} for r in d['samples']])


def research(i):
    if i==0:
        st.write('Мгновенное закрытие без трения, V₀ = 0,5 м/с, P₀ = 9 атм. Профиль через 0,4 L/c.')
        saved('fronts.png')
        st.write('При Cu = 1 кривые совпадают. При Cu = 0,5 Лакс–Фридрихс сильнее всего размывает фронт, '
                 'а Мак-Кормак даёт выброс примерно на 18 %.')
        st.subheader('Гладкое закрытие и порядок сходимости')
        saved('numerical.png')
        st.caption('Слева ошибка до первого отражения при Cu = 0,5. Справа волна в составной трубе. '
                   'В следующем разделе можно изменить сетку на стыке.')
        st.table([{'Метод':NAMES[r['method']],'Ячеек':r['cells'],'Шаг, м':fmt(r['dx'],4),
                   'Ошибка':f"{r['error']:.3e}",'Порядок':fmt(r['order']) if r['order'] else '—'} for r in convergence()])
        download(OUT/'convergence.csv','Скачать таблицу сходимости')
    elif i==1:
        st.write('От резервуара до стыка идут 500 м стали, от стыка до крана 500 м ПНД. '
                 'Диаметр обеих труб 100 мм. Волна от крана достигает стыка через 1,966 с.')
        n=st.select_slider('Общее число ячеек',[80,160,320],value=160)
        show(g.joint(n))
        r=[composite(n,m) for m in ('linear','cubic')]
        metrics(**{'Время':fmt(r[0]['time'],4)+' с','Шаг':fmt(r[0]['dx'],3)+' м',
                   'Ошибка L¹, линейная':fmt(r[0]['err'],5),'Ошибка L¹, кубическая':fmt(r[1]['err'],5)})
        st.caption('Нормировка давления по ρc ПНД V₀. Усредняем абсолютную ошибку по длине трубы. '
                   'Кубическая интерполяция точнее в среднем, но локально даёт выбросы.')
        download(OUT/'composite.csv','Скачать ошибки на трёх сетках')
    elif i==2:
        st.write(REF+' Время закрытия 2 с, без колпака.')
        data=reference('starts')
        st.table([{'Начальный закон':r['name'],'Пик до / P₀':fmt(r['initial'],5),'Пик после / P₀':fmt(r['peak'],5),
                   '160 ячеек':fmt(r['fine'],5),'Двойное время':fmt(r['long'],5)} for r in data])
        st.write('Три запуска дали разные результаты. Это указывает на чувствительность к старту. '
                 'Доказательства глобального минимума нет.')
        d=min(data,key=lambda r:r['peak'])
        st.subheader('Лучший результат среди трёх запусков')
        best_law(parameters(),2.,d)
        download(OUT/'starts.json','Скачать историю поиска')
    elif i==3:
        st.write(REF+' Сравниваем λ = 0 и λ = 0,02. Колпака нет.')
        saved('closing.png')
        st.write('При закрытии за время до 2L/c отражённая волна ещё не вернулась. '
                 'При более долгом закрытии она снижает пик. Последние 10° отсекают 23 % открытия, '
                 'поэтому замедление ручки в конце хода уменьшает удар.')
        st.write('Для выбранной таблицы законов влияние трения на выигрыш мало. При закрытии за 2 с '
                 'отношение пика к P₀ уменьшилось с 1,494 до 1,333 без трения и с 1,502 до 1,342 при λ = 0,02.')
        download(OUT/'time.csv','Скачать серию по времени')
    elif i==4:
        st.write('Слева показаны отражения волны без трения при мгновенном закрытии. '
                 'Справа сравниваем показания манометра при одинаковом расходе воды и закрытии за 0,4 с.')
        saved('characteristics.png')
        st.caption('Слева V₀ = 0,5 м/с и P₀ = 9 атм. Справа V₀ = 0,6 м/с, P₀ = 8 атм, D = 100 мм, λ = 0,02.')
        st.write('В стали скорость волны 1236 м/с, в полиэтилене 254 м/с. '
                 'При тех же скорости потока и диаметре пик у крана снижается с 1,908 до 1,187 P₀.')
        download(OUT/'steel.csv','Скачать данные для стали')
        download(OUT/'pe.csv','Скачать данные для ПНД')
    else:
        st.write('Стальная труба 500 м, диаметр 100 мм, P₀ = 8 атм, λ = 0,02. '
                 'Равномерное закрытие без колпака, 40 ячеек, 315 режимов.')
        saved('domain.png')
        rows=reference('map')
        done=sum(r['status']=='completed' for r in rows)
        st.write(f'До конца дошли {done} расчётов из {len(rows)}. В остальных абсолютное давление '
                 'достигло порога 2,3 кПа. Последующие пики требуют модели с паровой фазой.')
        st.caption('Каждая ячейка показывает отдельный расчёт. Первое значение по горизонтали равно 0,1 с, следующее равно 1 с.')
        download(OUT/'map.csv','Скачать карту со статусами')


def materials(i):
    if i==0:
        st.write('Мгновенное закрытие без трения и колпака. Сетка из 100 ячеек, Cu = 1, V₀ = 0,5 м/с, P₀ = 9 атм.')
        rows=verification()
        st.table([{'Схема':NAMES[r['method']],'Скачок, Па':fmt(r['jump'],3),'Ошибка скачка':f"{r['error']:.2e}",
                   'Период, с':fmt(r['period'],7),'Дрейф энергии':f"{r['energy_error']:.2e}"} for r in rows])
        if all(max(r[k] for k in ('error','period_error','energy_error'))<1e-10 for r in rows):
            st.success('Все три схемы прошли проверки скачка, периода и сохранения энергии с относительной точностью 10⁻¹⁰.')
        else: st.error('Отклонение превысило допуск.')
        st.latex(r'\Delta P=\rho c V_0,\quad T=4L/c,\quad E=A\int_0^L\left(\frac{(P-P_0)^2}{2\rho c^2}+\frac{\rho V^2}{2}\right)dx')
        st.write('Энергия в начальный момент равна '+fmt(rows[0]['energy0'],4)+' Дж. '
                 'Период измеряется по соседним восходящим фронтам у крана.')
        saved('invariants.png')
        download(OUT/'verification.csv','Скачать контрольные значения')
    elif i==1:
        st.write(REF+' Колпак 6 л, равномерное закрытие за 0,4 с. Воспроизведение замедлено вдвое.')
        saved('wave.gif')
        st.caption('Стрелки показывают направление потока. Оранжевая область соответствует объёму газа. '
                   'Стенки показаны условно, графики используют физические единицы.')
        download(OUT/'wave.gif','Скачать анимацию')
    else:
        st.latex(r'P_t+\rho c^2V_x=0,\quad V_t+P_x/\rho=-\lambda V|V|/(2D),\qquad c=\sqrt{\frac{K/\rho}{1+KD/(Ee)}}')
        st.write('Давление в трубе отсчитывается от атмосферы. Для газа берём абсолютное давление. '
                 'При подсосе воздуха или кавитации однофазная модель неприменима.')
        st.latex(r'V_{\rm valve}=\tau(\theta)V_0\sqrt{\frac{P(L,t)-P_{\rm out}}{\Delta P_0}},\quad (P+P_{\rm atm})V_g^\gamma=\mathrm{const}')
        st.subheader('Учебная характеристика шарового крана')
        st.table([{'Угол, °':int(a),'Открытие τ':fmt(v,3)} for a,v in zip(ANGLES,OPENING)])
        st.caption('Зависимость τ от угла задаётся натуральным кубическим сплайном. '
                   'Монотонность самого движения ручки обеспечивает кубический сплайн Эрмита.')
        download(BASE/'A4_report.pdf','Скачать отчёт')
        download(BASE/'A4_defense.pdf','Скачать презентацию')
        download(OUT/'figures.pdf','Скачать графики')


with st.sidebar:
    st.title('А4 · Гидроудар')
    section=st.radio('Раздел',list(MENU))
    page=st.selectbox('Задача',MENU[section])
    st.caption('Лабораторная работа № 1')
st.caption('ГИДРОУДАР В ВОДОПРОВОДЕ   /   '+section.upper())
st.title(page)
index=MENU[section].index(page)
try:
    if section=='Расчёты':
        if index<2: wave(index==1)
        elif index==2: boundary()
        else: calculate(index==3)
    elif section=='Исследования': research(index)
    else: materials(index)
except (ValueError,ArithmeticError,MemoryError) as err:
    st.error(str(err) or 'Слишком большая сетка. Уменьшите число ячеек.')


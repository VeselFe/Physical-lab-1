"""Проверка всех разделов, обновления параметров и повторных запусков."""
from pathlib import Path
from streamlit.testing.v1 import AppTest


def pick(items,label):
    return next(x for x in items if x.label==label)


def check(a):
    assert not a.exception,[x.message for x in a.exception]
    assert not a.error,[x.value for x in a.error]


def main():
    a=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=150).run()
    check(a)
    for group in list(a.radio[0].options):
        a.radio[0].set_value(group).run()
        for name in list(pick(a.selectbox,'Задача').options):
            print(group,name,flush=True)
            pick(a.selectbox,'Задача').set_value(name).run()
            check(a)
            if name=='Оптимизация закрытия':
                pick(a.number_input,'Время закрытия, с').set_value(5.).run()
                assert a.info and not a.metric
                a.button[0].click().run()
                check(a)
                assert len(a.metric)>=4 and float(a.metric[3].value.split()[0].replace(',','.'))>5.
            if name=='Подбор колпака':
                a.button[0].click().run()
                check(a)
                assert a.metric[0].value=='14,01 л'
            if name=='Сравнение трёх схем':
                pick(a.selectbox,'Число Куранта').set_value(.5).run()
                check(a)
                pick(a.selectbox,'Интерполяция в МОХ').set_value('cubic').run()
                check(a)
    a.radio[0].set_value('Расчёты').run()
    pick(a.selectbox,'Задача').set_value('Волна в трубе').run()
    pick(a.number_input,'Скорость, м/с').set_value(4.).run()
    pick(a.number_input,'Давление P₀, атм (изб.)').set_value(2.).run()
    assert not a.exception and a.error and 'стационарного потока' in a.error[0].value
    print('Все проверки интерфейса пройдены.')


if __name__=='__main__':
    main()


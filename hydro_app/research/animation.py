"""Покадровый вывод полей из МОХ. Размер стенки в схеме увеличен."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from implementations.model import simulate
from system import parameters
from research.experiments import OUT

INK='#17324B'
TEAL='#007469'
BLUE='#195CB0'
GRID='#D7E4ED'
GRAY='#4C6679'


@lru_cache(None)
def font(size,bold):
    return ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')),size)


def f(x,k=2):
    return f"{x:.{k}f}".replace('.',',')


def frame(s,j):
    im=Image.new("RGB",(1000,562),"white")
    d=ImageDraw.Draw(im)
    def text(x,y,txt,size=16,color=INK,bold=False,anchor='lm'):
        d.text((x,y),txt,font=font(size,bold),anchor=anchor,fill=color)
    t=s['t'][j]
    vol=s['Vg'][j]*1000
    xs=np.linspace(82.,820.,len(s['x']))
    pr=s['P'][j]*1.e-6
    sp=s['V'][j]
    text(32,28,'Волна давления и движение воды',23,INK,True)
    text(968,28,'t = '+f(t)+' с',22,TEAL,True,'rm')
    d.line((32,51,968,51),fill=GRID,width=2)
    # Ширина пропорциональна отклонению P от начального профиля.
    dy=20+13*(pr-s['P'][0]*1e-6)
    top=list(zip(xs,155.-dy))
    bot=list(zip(xs,155.+dy))
    d.polygon(top+bot[::-1],fill='#CDE7FC')
    d.line(top,fill=INK,width=4)
    d.line(bot,fill=INK,width=4)
    d.rectangle((33,87,81,191),fill='#CDE7FC')
    d.line([(33,73),(33,192),(82,192),(82,176)],fill=INK,width=4)
    d.line([(82,135),(82,73)],fill=INK,width=4)
    text(101,92,'Резервуар',16,GRAY)
    for i in range(7,77,10):
        x=xs[i]
        v=sp[i]
        if abs(v)>.04:
            x1=x+43*v
            sign=1 if v>0 else -1
            d.line((x,155,x1,155),fill=BLUE,width=3)
            d.polygon([(x1,155),(x1-sign*7,150),(x1-sign*7,160)],fill=BLUE)
    d.rectangle((744,97,757,155),fill='#CDE7FC')
    d.line((744,105,744,155-dy[72]),fill=INK,width=3)
    d.line((757,105,757,155-dy[73]),fill=INK,width=3)
    d.rectangle((705,59,797,115),fill='#CDE7FC',outline=INK,width=3)
    d.rectangle((708,62,794,62+5*vol),fill='#FFCB83')
    text(688,84,'Воздух   '+f(vol)+' л',17,INK,True,'rm')
    d.ellipse((797,132,843,178),fill='white',outline=INK,width=3)
    angle=np.pi/2*min(t/.4,1.)
    a,b=19*np.cos(angle),19*np.sin(angle)
    d.line((820-a,155-b,820+a,155+b),fill='#BD4920',width=6)
    text(855,142,'Кран',16,INK,True)
    text(855,166,'закрыт' if t>=.4 else f(90*(1-t/.4),0)+'°',16,GRAY)
    def plot(y,vals,low,hi,title,unit,color):
        yy=lambda z:y+99*(hi-z)/(hi-low)
        text(32,y-21,title,17,INK,True)
        for z in [low,(low+hi)/2,hi]:
            d.line((82,yy(z),820,yy(z)),fill=GRID,width=2)
            text(66,yy(z),f(z,1),14,GRAY,False,'rm')
        d.line(list(zip(xs,yy(vals))),fill=color,width=4,joint='curve')
        text(855,y+33,'У крана',15,GRAY)
        text(855,y+59,f(vals[-1])+' '+unit,18,color,True)
    plot(238,pr,.3,1.5,'Избыточное давление, МПа','МПа',BLUE)
    plot(391,sp,-.8,.8,'Скорость воды, м/с','м/с',TEAL)
    for i,x in enumerate(np.linspace(82,820,6)):
        text(x,510,str(i*100),14,GRAY,False,'mm')
    text(855,510,'x, м',15)
    text(32,542,'Сталь   ·   500 м   ·   Закрытие за 0,4 с   ·   Деформация стенок показана с увеличением',15,GRAY)
    return im.convert('P',palette=Image.Palette.ADAPTIVE,colors=128)


def main():
    p=parameters(Vg0=.006)
    s=simulate(p,.4,duration=6.)
    assert s['stopped_reason']=='completed'
    frames=[frame(s,i) for i in np.rint(np.linspace(0,len(s['t'])-1,121)).astype(int)]
    OUT.mkdir(exist_ok=True)
    frames[0].save(OUT/'wave.gif',save_all=True,append_images=frames[1:],
                   loop=0,duration=[100]*120+[700],disposal=2,optimize=True)


if __name__=='__main__':
    main()


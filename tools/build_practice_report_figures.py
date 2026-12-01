"""Build precise report diagrams and extract cited figures from primary PDFs.

Dependencies are confined to .artifacts/report-runtime. Numerical examples
are constructed illustrations, not model outputs or experiment results.
"""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.artifacts' / 'report-runtime'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.artifacts' / 'matplotlib'))
OUT = ROOT / 'writing' / 'assets' / 'practice'
PAPERS = ROOT / 'research' / 'papers'
REVIEW = ROOT / '.artifacts' / 'figure-review'
for directory in (OUT, PAPERS, REVIEW):
    directory.mkdir(parents=True, exist_ok=True)

SOURCES = [
    {'id':'resnet_article', 'source':1, 'url':'https://arxiv.org/pdf/1512.03385', 'page':1, 'figure':2},
    {'id':'attention_article', 'source':3, 'url':'https://arxiv.org/pdf/1706.03762', 'page':3, 'figure':2},
    {'id':'x3d_article', 'source':5, 'url':'https://arxiv.org/pdf/2004.04730', 'page':0, 'figure':1},
    {'id':'slowfast_article', 'source':6, 'url':'https://arxiv.org/pdf/1812.03982', 'page':0, 'figure':1},
]


def download_sources():
    def download(row):
        target = PAPERS / (row['id'] + '.pdf')
        if target.exists():
            assert target.read_bytes().startswith(b'%PDF')
            return target.name
        request = urllib.request.Request(row['url'], headers={'User-Agent':'Academic report figure preparation'})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        assert data.startswith(b'%PDF'), row['url']
        target.write_bytes(data)
        return target.name
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        for name in executor.map(download, SOURCES):
            print('Downloaded', name)


def review_pages():
    import pymupdf as fitz
    for row in SOURCES:
        document = fitz.open(PAPERS / (row['id'] + '.pdf'))
        page = document[row['page']]
        page.get_pixmap(matrix=fitz.Matrix(1.5,1.5), alpha=False).save(REVIEW / (row['id'] + '_page.png'))
        caption = page.search_for('Figure ' + str(row['figure']))
        print(row['id'], 'size', tuple(page.rect), 'caption matches', [tuple(x) for x in caption[:3]])


def build():
    import pymupdf as fitz
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':12,
                         'svg.fonttype':'none', 'figure.facecolor':'white'})
    blue, orange, green, gray = '#245b91', '#bd6229', '#287452', '#516272'
    records = []

    crops = {'resnet_article':(91,70,244,156),
             'attention_article':(137,65,469,251),
             'x3d_article':(305,204,547,309),
             'slowfast_article':(309,215,545,334)}
    for row in SOURCES:
        document = fitz.open(PAPERS / (row['id'] + '.pdf'))
        rectangle = fitz.Rect(crops[row['id']])
        document[row['page']].get_pixmap(matrix=fitz.Matrix(5,5), clip=rectangle,
                                         alpha=False).save(OUT / (row['id'] + '.png'))
        from PIL import Image, ImageOps
        with Image.open(OUT / (row['id'] + '.png')) as excerpt:
            ImageOps.expand(excerpt, border=16, fill='white').save(OUT / (row['id'] + '.png'))
        records.append({**row, 'kind':'paper figure excerpt', 'crop':list(rectangle),
                        'pdf_sha256':hashlib.sha256((PAPERS/(row['id']+'.pdf')).read_bytes()).hexdigest(),
                        'experimental_results':False})

    def canvas(size=(13,6)):
        fig, ax = plt.subplots(figsize=size)
        ax.set(xlim=(0,1), ylim=(0,1)); ax.axis('off')
        return fig, ax

    def box(ax,x,y,w,h,label,color=blue,fontsize=12):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
            boxstyle='round,pad=0.008,rounding_size=0.012',
            edgecolor=color,facecolor=color+'0C',lw=1.6))
        ax.text(x,y,label,ha='center',va='center',fontsize=fontsize,color='#182635')

    def arrow(ax,start,end,color=gray):
        ax.annotate('',xy=end,xytext=start,
                    arrowprops={'arrowstyle':'->','lw':1.8,'color':color})

    def save(fig,name,sources=(),numbers=None):
        fig.savefig(OUT/(name+'.png'),dpi=180,bbox_inches='tight',pad_inches=.12)
        fig.savefig(OUT/(name+'.svg'),bbox_inches='tight',pad_inches=.12)
        plt.close(fig)
        records.append({'id':name,'kind':'original explanatory diagram',
                        'sources':list(sources),'numbers':numbers,'experimental_results':False})

    fig,ax=canvas((13,5))
    box(ax,.14,.72,.23,.21,'Повний відеозапис\nі потрібний тип події')
    box(ax,.50,.72,.28,.21,'Пошук подій\nта визначення меж')
    box(ax,.86,.72,.23,.21,'Фрагменти\nдля перегляду')
    arrow(ax,(.265,.72),(.35,.72)); arrow(ax,(.65,.72),(.735,.72))
    ax.plot([.07,.93],[.34,.34],color=gray,lw=2)
    for a,b in [(.25,.38),(.66,.77)]:
        ax.add_patch(Rectangle((a,.285),b-a,.11,facecolor=orange+'40',edgecolor=orange,lw=1.5))
    ax.text(.5,.18,'У записі зберігається багато контексту; до добірки потрапляють вибрані епізоди.',ha='center',fontsize=12)
    ax.text(.07,.42,'Початок',ha='left',fontsize=10); ax.text(.93,.42,'Кінець',ha='right',fontsize=10)
    save(fig,'scenario')

    fig,ax=canvas((13,6))
    ax.text(.5,.95,'Від просторових карт до опису одного кадру',ha='center',fontsize=16)
    box(ax,.12,.55,.18,.23,'RGB-кадр\n[3, H, W]')
    box(ax,.36,.55,.21,.23,'Згорткові\nшари')
    arrow(ax,(.215,.55),(.245,.55)); arrow(ax,(.475,.55),(.51,.55))
    for index,(x,y) in enumerate([(.57,.67),(.70,.67),(.57,.43),(.70,.43)]):
        values=np.array([[0,1,2],[1,2,3],[2,3,4]],dtype=float)
        values=np.roll(values,index,axis=1)
        for h in range(3):
            for w in range(3):
                ax.add_patch(Rectangle((x-.052+w*.034,y-.064+h*.043),.034,.043,
                    facecolor=plt.cm.Blues(.15+.75*values[h,w]/4),edgecolor='white',lw=.8))
        ax.text(x,y-.092,f'Канал {index+1}',ha='center',fontsize=10)
    ax.text(.635,.80,'Карти [D, H′, W′]',ha='center',fontsize=12)
    ax.text(.635,.23,'Показано лише чотири канали',ha='center',fontsize=10,color=gray)
    arrow(ax,(.767,.55),(.80,.55))
    box(ax,.9,.55,.17,.23,'Середнє кожної\nкарти → вектор\n[$z_1$, …, $z_D$]',fontsize=11)
    ax.text(.5,.08,'Для кінцевих карт ResNet-18: [512, 7, 7] → [512] за входу 224 × 224.',ha='center',fontsize=12)
    save(fig,'spatial_features',(1,11))

    fig,ax=canvas((14,7))
    ax.text(.5,.95,'Однакові покадрові ознаки — різні способи врахування часу',ha='center',fontsize=16)
    positions=[.105,.34,.59,.87]
    for y,title,temporal in [(.69,'А. ResNet-18 + часове усереднення','Середнє\nза кадрами'),
                              (.30,'Б. ResNet-18 + малий часовий Transformer','Позиційна інформація\n+ часовий Transformer')]:
        ax.text(.025,y+.15,title,fontsize=13,weight='bold')
        labels=['Кадри кліпу\n[T, 3, H, W]','Спільний ResNet-18\nознаки [T, 512]',temporal,'Опис кліпу\n→ класифікатор']
        widths=[.17,.23,.23,.22]
        for x,w,label in zip(positions,widths,labels):
            box(ax,x,y,w,.16,label,green if x==.59 else blue,11)
        for i in range(3):
            arrow(ax,(positions[i]+widths[i]/2+.006,y),(positions[i+1]-widths[i+1]/2-.006,y))
    ax.text(.5,.08,'Класифікатор повертає оцінки класів для одного кліпу.',ha='center',fontsize=12)
    save(fig,'resnet_temporal_comparison',(1,3))

    fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True)
    for ax in axes:
        ax.set_xlim(0,24); ax.set_ylim(0,1); ax.set_yticks([])
        ax.spines[['top','right','left']].set_visible(False)
    windows=[(6,10,.2),(8,12,.8),(10,14,.9),(12,16,.6)]
    axes[0].set_title('А. Оцінювання перекривних вікон',loc='left',fontsize=14)
    for index,(a,b,score) in enumerate(windows):
        y=.1+index*.19
        axes[0].add_patch(Rectangle((a,y),b-a,.12,facecolor=blue+'22',edgecolor=blue))
        axes[0].text(b+.3,y+.06,f'{score:.1f}'.replace('.',','),va='center',fontsize=11)
    axes[0].text(1,.67,'Умовна оцінка\nпотрібного класу',fontsize=11)
    axes[1].set_title('Б. Відбір кандидатів і формування події',loc='left',fontsize=14)
    for a,b,y in [(8,12,.66),(10,14,.45)]:
        axes[1].add_patch(Rectangle((a,y),b-a,.13,facecolor=orange+'30',edgecolor=orange))
    axes[1].add_patch(Rectangle((8,.13),6,.15,facecolor=green+'35',edgecolor=green))
    axes[1].text(15,.56,'Поріг 0,7;\nузгоджені кандидати\nоб’єднано',fontsize=11,va='center')
    axes[1].text(15,.17,'Оцінений інтервал [8; 14]',fontsize=11,va='center')
    axes[2].set_title('В. Контекст і готовий фрагмент',loc='left',fontsize=14)
    axes[2].add_patch(Rectangle((7,.40),8,.22,facecolor=orange+'20',edgecolor=orange,lw=1.5))
    axes[2].add_patch(Rectangle((8,.40),6,.22,facecolor=green+'40',edgecolor=green,lw=1.5))
    axes[2].text(11,.79,'Фрагмент [7; 15]: по 1 с контексту',ha='center',fontsize=12)
    axes[2].set_xlabel('Час початкового відеозапису, с',fontsize=12)
    fig.text(.5,.005,'Умовний приклад; оцінки й інтервали не є результатами роботи моделі.',ha='center',fontsize=11)
    fig.tight_layout(rect=(0,.035,1,1),h_pad=2)
    save(fig,'event_processing',(),{'windows':windows,'threshold':.7,'event':[8,14],'clip':[7,15]})

    fig,ax=canvas((13,8))
    ys=[.88,.73,.58,.43,.28,.13]
    labels=['Відеозапис і параметри пошуку','Читання кадрів, часові позначки, підготовка кліпів',
            'Одна вибрана модель → оцінки класів кліпу','Оцінки на часовій шкалі → інтервали подій',
            'Контекст → вирізання й упорядкування фрагментів','Відеодобірка та перелік подій із часом']
    tools=['Локальний інтерфейс: FastAPI','FFmpeg / OpenCV',
           'PyTorch + torchvision / PyTorchVideo','Алгоритм постобробки на Python',
           'FFmpeg','Файл результату та метадані']
    for i,(y,label,tool) in enumerate(zip(ys,labels,tools)):
        box(ax,.36,y,.61,.09,label,fontsize=11)
        ax.text(.72,y,tool,va='center',fontsize=11,color=gray)
        if i:
            arrow(ax,(.36,ys[i-1]-.058),(.36,y+.058))
    ax.text(.5,.005,'Git / Docker — версії та середовище; MLflow — облік дослідницьких запусків.',ha='center',fontsize=11)
    save(fig,'system_pipeline',(10,11,12,13,14,15))

    fig,ax=canvas((13,5))
    ax.text(.5,.94,'Відокремлення цілих відеозаписів до формування кліпів',ha='center',fontsize=15)
    for x,title,videos,color in [(.17,'Навчальна частина','Відео A\nВідео B',blue),
                                 (.50,'Валідаційна частина','Відео C',orange),
                                 (.83,'Тестова частина','Відео D',green)]:
        box(ax,x,.62,.28,.30,title+'\n\n'+videos,color,12)
        arrow(ax,(x,.44),(x,.34),color)
        box(ax,x,.24,.28,.14,'Кліпи лише\nзі своїх відеозаписів',color,11)
    ax.text(.5,.035,'Пов’язані записи одного джерела або сеансу також потребують спільного групування.',ha='center',fontsize=11)
    save(fig,'independent_split')

    (OUT/'provenance.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Built',len(records),'figures in',OUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--review-pages', action='store_true')
    parser.add_argument('--build', action='store_true')
    options = parser.parse_args()
    if options.download:
        download_sources()
    if options.review_pages:
        review_pages()
    if options.build:
        build()

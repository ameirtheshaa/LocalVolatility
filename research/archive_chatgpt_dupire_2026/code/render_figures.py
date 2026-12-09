"""Render the five one-panel Nicolas figures using saved numerical arrays only.

Usage: python render_figures.py --data output --output output
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
os.environ.setdefault('TZ', 'UTC')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

STEMS=['01_nn_vs_finite_difference','02_gbm_synthetic_check',
       '03_market_vs_lognormal','04_price_vs_volatility','05_realised_dax_comparison']
BLUE,ORANGE,TEAL='#176B9B','#C15C21','#16847C'


def build_figure(index,a):
    fig,ax=plt.subplots(figsize=(7.7,4.9))
    fig.subplots_adjust(left=.13,right=.965,bottom=.19,top=.88)
    if index==0:
        ax.plot(a['K'],a['nn'],color=BLUE,lw=2.4,label='NN',zorder=3)
        ax.plot(a['fd_K'],a['fd'],linestyle='none',marker='o',ms=4.5,
                markerfacecolor='white',markeredgecolor=ORANGE,label='Finite difference')
        ax.axhline(0,color='#727C85',lw=.75,zorder=0)
        ax.set(title='Density from DAX option prices',xlabel='Strike K',ylabel='Density')
        ax.set_xlim(3400,10200)
    elif index==1:
        ax.plot(a['K'],a['analytical'],color=BLUE,lw=2.3,label='Analytical',zorder=4)
        ax.plot(a['K'],a['nn'],color=ORANGE,lw=2.,ls='--',label='NN',zorder=5)
        ax.stairs(a['hist'],a['hist_edges'],color=TEAL,lw=1.2,alpha=.85,label='Monte Carlo',zorder=2)
        ax.set(title='Synthetic geometric Brownian motion',xlabel=r'Terminal asset price $S_T$',ylabel='Density')
        ax.set_xlim(0,5000)
    elif index==2:
        ax.plot(a['m'],a['market'],color=BLUE,lw=2.4,label='Market-implied')
        ax.plot(a['m'],a['lognormal'],color=ORANGE,lw=2.,ls='--',label='Lognormal')
        ax.set(title='Market-implied distribution vs lognormal',xlabel='Future level / forward',ylabel='Density')
        ax.set_xlim(.25,1.6)
    elif index==3:
        ax.plot(a['K'],a['prices'],color=BLUE,lw=2.4,label='From prices')
        ax.plot(a['K'],a['volatility'],color=ORANGE,lw=2.,ls='--',label='From volatility')
        ax.set(title='Price and volatility networks',xlabel='Terminal DAX level',ylabel='Density')
        ax.set_xlim(2000,8500)
    else:
        ax.stairs(a['hist'],a['hist_edges'],color=ORANGE,lw=1.7,fill=True,
                  alpha=.28,label='Realised DAX')
        ax.plot(a['z'],a['option_implied'],color=BLUE,lw=2.4,label='Option-implied')
        ax.set(title='Distribution shapes: realised DAX vs option-implied',
               xlabel="Distance from each distribution's own average\n(standard deviations)",ylabel='Density')
        ax.set_xlim(-4.25,4.25)
    ax.legend(loc='upper right',frameon=False,fontsize=10.5)
    ax.grid(axis='y',color='#D9DFE4',lw=.6,alpha=.7)
    ax.set_axisbelow(True)
    for side in ('top','right'):ax.spines[side].set_visible(False)
    for side in ('left','bottom'):ax.spines[side].set_color('#82909B')
    ax.tick_params(colors='#394B59',labelsize=10)
    if index in (0,1,3):
        ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useMathText=True)
    # Preserve the actual negative values and show their range, including GBM.
    if index==1:
        visible=a['K']<=5000
        low=min(0,float(a['nn'][visible].min()))
        high=max(float(a['nn'][visible].max()),float(a['analytical'][visible].max()))
        ax.set_ylim(low-.035*high,1.10*high)
    elif index==2:
        ax.set_ylim(min(-.02,float(a['market'].min())*1.1),None)
    elif index==4:ax.set_ylim(0,None)
    return fig


def main(data,output):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.titlesize':15,'axes.titlepad':16,'axes.labelsize':11,
        'pdf.fonttype':42,'savefig.facecolor':'white','figure.facecolor':'white',
        'path.simplify':False})
    out=Path(output);out.mkdir(parents=True,exist_ok=True);data=Path(data)
    meta={'Title':'Forward-density figures for Nicolas','Author':'Ameir Shaa',
          'CreationDate':None,'ModDate':None}
    structure=[]
    with PdfPages(out/'Nicolas_forward_density_figures.pdf',metadata=meta) as book:
        for i,stem in enumerate(STEMS):
            with np.load(data/(stem+'.npz'),allow_pickle=False) as a:
                arrays={k:a[k] for k in a.files}
            fig=build_figure(i,arrays)
            ax=fig.axes[0]
            fig.savefig(out/(stem+'.png'),dpi=400,metadata={'Software':'Nicolas frozen-array renderer'})
            fig.savefig(out/(stem+'.pdf'),metadata=meta)
            book.savefig(fig)
            structure.append(dict(stem=stem,panels=len(fig.axes),
                legend=[x.get_text() for x in ax.get_legend().get_texts()],
                title=ax.get_title(),xlabel=ax.get_xlabel(),ylabel=ax.get_ylabel(),
                explanatory_texts=len(ax.texts),plot_objects=len(ax.lines)+len(ax.patches),
                xlim=list(ax.get_xlim()),ylim=list(ax.get_ylim())))
            plt.close(fig)
    (out/'figure_structure.json').write_text(json.dumps(structure,indent=2)+'\n')
    print('Rendered 5 PNGs at 400 dpi, 5 vector PDFs and one five-page PDF.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='output');p.add_argument('--output',default='output')
    a=p.parse_args();main(a.data,a.output)

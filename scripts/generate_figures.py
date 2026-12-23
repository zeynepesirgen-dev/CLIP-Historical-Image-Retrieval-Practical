"""Generate figures from the user's final_results.zip, without retraining.
Usage: python generate_figures.py final_results.zip --output figures
Requires pandas, numpy, matplotlib.
"""
import argparse, zipfile
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

parser=argparse.ArgumentParser(); parser.add_argument('source'); parser.add_argument('--output',default='figures'); args=parser.parse_args()
out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
source=Path(args.source)
if source.is_dir():
    paired=pd.read_csv(source/'paired_comparison.csv'); independent=pd.read_csv(source/'independent_queries.csv')
    original=pd.read_csv(source/'original_history.csv'); refined=pd.read_csv(source/'title_only_history.csv')
else:
    with zipfile.ZipFile(source) as z:
        paired=pd.read_csv(z.open('paired_comparison.csv')); independent=pd.read_csv(z.open('independent_queries.csv'))
        original=pd.read_csv(z.open('original_history.csv')); refined=pd.read_csv(z.open('title_only_history.csv'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#273444','xtick.color':'#334155','ytick.color':'#334155','axes.edgecolor':'#94a3b8','figure.facecolor':'white','svg.fonttype':'none'})
blue='#286794';orange='#D88731';green='#237A57';gray='#65758B';violet='#9262A5'
ind_order=['TF-IDF original','TF-IDF title_only','Frozen CLIP','Projection LoRA original','Projection LoRA title_only']
ind_label=['TF-IDF\nOriginal','TF-IDF\nTitle-only','Frozen\nCLIP','LoRA\nOriginal','LoRA\nTitle-only']
conditions=[('Frozen CLIP','original'),('Frozen CLIP','title_only'),('Projection LoRA','original'),('Projection LoRA','title_only')]
labels=['Frozen\nOriginal','Frozen\nTitle-only','LoRA\nOriginal','LoRA\nTitle-only']
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def grid(ax):
    ax.grid(axis='y',color='#dbe3ec',linewidth=.7);ax.set_axisbelow(True)
def values(ax,bars):
    ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)

# Independent user queries, validation vs test
fig,ax=plt.subplots(figsize=(9,4.9),layout='constrained');x=np.arange(5);w=.35
for j,(split,c) in enumerate([('val',gray),('test',green)]):
    d=independent[independent.split==split].set_index('model').loc[ind_order]
    bars=ax.bar(x+(j-.5)*w,d.MRR,w,color=c,label='Validation (14 queries / 20 images)' if split=='val' else 'Test (12 queries / 24 images)');values(ax,bars)
ax.set_title('Independent French queries: mean reciprocal rank',loc='left');ax.set_ylabel('MRR');ax.set_xticks(x,ind_label);ax.set_ylim(0,.82);ax.legend(frameon=False,loc='upper left',fontsize=9);grid(ax);save(fig,'01_independent_mrr')
# Independent test hit rates
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained');d=independent[independent.split=='test'].set_index('model').loc[ind_order];w=.23
for j,(met,c) in enumerate(zip(['R@1','R@5','R@10'],[blue,orange,green])):
    bars=ax.bar(x+(j-1)*w,d[met],w,color=c,label=met);ax.bar_label(bars,labels=[f'{v:.0%}' for v in d[met]],padding=3,fontsize=8)
ax.set_title('Independent queries: top-k hit rate on the test gallery',loc='left');ax.set_ylabel('Queries with a relevant image in top k');ax.set_xticks(x,ind_label);ax.set_ylim(0,1.17);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.legend(ncol=3,frameon=False,loc='upper left');grid(ax);save(fig,'02_independent_recall')
# Paired test retrieval per direction
fig,ax=plt.subplots(figsize=(8.6,4.8),layout='constrained');x=np.arange(4);w=.35
for j,(direction,c) in enumerate([('I2T',blue),('T2I',orange)]):
    d=paired.query("split=='test' and condition=='clean' and relevance=='shared_title'");d=d[d.direction==direction].set_index(['model','caption_mode']).loc[conditions]
    bars=ax.bar(x+(j-.5)*w,d.MRR,w,color=c,label='Image-to-text' if direction=='I2T' else 'Text-to-image');values(ax,bars)
ax.set_title('Catalogue retrieval: clean test set (shared-title relevance)',loc='left');ax.set_ylabel('MRR');ax.set_xticks(x,labels);ax.set_ylim(0,.41);ax.legend(frameon=False,loc='upper left');grid(ax);save(fig,'03_catalogue_retrieval')
# Corruption plus strict relevance (both protocols)
fig,axes=plt.subplots(1,2,figsize=(11.6,4.8),layout='constrained',sharey=True)
for ax,rel,title in zip(axes,['shared_title','strict_record'],['Shared-title proxy relevance','Strict-record relevance']):
    for j,(cond,c) in enumerate([('clean',blue),('blur_3',orange)]):
        d=paired[(paired.split=='test')&(paired.relevance==rel)&(paired.condition==cond)].groupby(['model','caption_mode']).MRR.mean().loc[conditions];bars=ax.bar(x+(j-.5)*w,d,w,color=c,label='Clean' if cond=='clean' else 'Gaussian blur (radius 3)');values(ax,bars)
    ax.set_title(title,loc='left',fontsize=11);ax.set_xticks(x,labels);ax.set_ylim(0,.37);grid(ax)
axes[0].set_ylabel('Mean of I2T and T2I MRR');axes[0].legend(frameon=False,fontsize=9,loc='upper left');fig.suptitle('Catalogue retrieval under image corruption (24 test records)',fontsize=14,fontweight='bold');save(fig,'04_corruption_test')
# Training dynamics
fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
for df,c,label,best in [(original,green,'Original',5),(refined,violet,'Title-only',2)]:
    axes[0].plot(df.epoch,df.train_loss,'o-',color=c,label=label);axes[1].plot(df.epoch,df.val_mean_MRR,'o-',color=c,label=label); point=df[df.epoch==best].iloc[0];axes[1].scatter(best,point.val_mean_MRR,marker='*',s=200,color=c,zorder=5)
for ax in axes:ax.set_xticks(range(1,6));ax.set_xlabel('Epoch');grid(ax)
axes[0].set_title('Training loss',loc='left');axes[0].set_ylabel('Contrastive loss');axes[0].legend(frameon=False)
axes[1].set_title('Validation mean MRR',loc='left');axes[1].set_ylabel('Mean of I2T and T2I MRR');axes[1].set_ylim(.14,.27);axes[1].text(.02,.03,'★ Selected checkpoint',transform=axes[1].transAxes,fontsize=9)
fig.suptitle('Projection LoRA training and checkpoint selection',fontsize=14,fontweight='bold');save(fig,'05_training_dynamics')

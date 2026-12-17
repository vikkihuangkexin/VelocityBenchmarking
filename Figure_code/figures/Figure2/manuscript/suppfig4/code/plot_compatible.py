"""Portable renderer of the reference layout when R is unavailable."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def render(root):
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,
                         'svg.fonttype':'none','pdf.fonttype':42})
    main = pd.read_csv(root/'tables/main26_rank_matrix.csv',index_col=0).T
    pair = pd.read_csv(root/'tables/paired_real_rank_matrix.csv',index_col=0).T
    assert main.index.tolist() == pair.index.tolist()
    palette = pd.read_csv(root/'inputs/reference_palette.csv')
    cmap = LinearSegmentedColormap.from_list('reference_purple',
             list(zip(palette.position, palette.hex)), N=4096)
    cmap.set_bad('#D9D9D9')
    fig = plt.figure(figsize=(14,4.25))
    ax_main = fig.add_axes([.205,.43,.632,.43])
    ax_pair = fig.add_axes([.856,.43,.0486,.43])
    for ax, matrix, maximum in [(ax_main,main,26),(ax_pair,pair,2)]:
        ax.imshow(np.ma.masked_invalid(matrix.to_numpy(dtype=float)), cmap=cmap,
                  norm=Normalize(1,maximum),interpolation='nearest',aspect='auto')
        ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=90,fontsize=8)
        ax.set_yticks(range(len(matrix)),matrix.index if ax is ax_main else ['']*len(matrix),fontsize=9)
        ax.tick_params(length=0,pad=4)
        ax.set_xticks(np.arange(-.5,len(matrix.columns),1),minor=True)
        ax.set_yticks(np.arange(-.5,len(matrix),1),minor=True)
        ax.grid(which='minor',color='white',linewidth=.6)
        ax.tick_params(which='minor',length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    ax_main.set_title('26 methods',fontsize=9,pad=8)
    ax_pair.set_title('Shared real',fontsize=8,pad=8)
    for maximum, rect, ticks in [(26,[.932,.575,.009,.285],[1,10,20,26]),
                                 (2,[.977,.575,.009,.285],[1,2])]:
        bar=fig.colorbar(ScalarMappable(norm=Normalize(1,maximum),cmap=cmap),
                        cax=fig.add_axes(rect),ticks=ticks)
        bar.ax.set_title(f'Rank\n({maximum})',fontsize=8,pad=6)
        bar.ax.tick_params(labelsize=7,length=2,pad=2)
        bar.outline.set_visible(False)
    fig.text(.205,.04,'TSvelo / RegVelo: independent ranks on shared real datasets; simulation excluded.',fontsize=9)
    out=root/'figures';out.mkdir(exist_ok=True)
    for extension in ['png','pdf','svg']:
        fig.savefig(out/f'Supplementary_Fig4.{extension}',dpi=300,facecolor='white')
    plt.close(fig)
    (out/'renderer.json').write_text(json.dumps({'renderer':'matplotlib reference-compatible fallback',
        'reason':'Rscript unavailable in generating environment',
        'R_script_included':'code/plot_reference_updated.R',
        'palette_endpoints':[palette.hex.iloc[0],palette.hex.iloc[-1]],
        'main_range':[1,26],'pair_range':[1,2],'missing_color':'#D9D9D9'},indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT)
    render(p.parse_args().root.resolve())

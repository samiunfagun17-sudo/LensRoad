"""Plot an evaluation confusion CSV, without overwriting prior plots."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('csv',type=Path); p.add_argument('output',type=Path); a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    cm=pd.read_csv(a.csv,index_col=0); fig,ax=plt.subplots(figsize=(9,7))
    ConfusionMatrixDisplay(cm.to_numpy(),display_labels=cm.index).plot(ax=ax,xticks_rotation=40,cmap='Blues')
    fig.tight_layout(); fig.savefig(a.output,dpi=180); plt.close(fig); print('Saved',a.output)


if __name__ == '__main__': main()

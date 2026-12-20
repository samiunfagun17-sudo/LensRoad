"""Validate the original Kaggle JSON exports and plot recorded epochs, never test data."""
from pathlib import Path
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

HERE = Path(__file__).resolve().parent
SERIES = {
    "train_loss": ("Training loss", "#0F647A"),
    "precision": ("Validation precision", "#79469B"),
    "recall": ("Validation recall", "#926020"),
    "map50": ("Validation box mAP50", "#007A5D"),
    "map50_95": ("Validation box mAP50–95", "#254DAC"),
}


def load(name):
    candidates = [p for p in (HERE/name, HERE/'results'/name) if p.is_file()]
    if not candidates or any(p.read_bytes()!=candidates[0].read_bytes() for p in candidates):
        raise ValueError(f'Missing or conflicting copies: {name}')
    return json.loads(candidates[0].read_text(encoding='utf-8-sig'))


def validate():
    hist, test = load("history.json"), load("test.json")
    if not hist or [r["epoch"] for r in hist]!=list(range(1,len(hist)+1)):
        raise ValueError("Expected consecutive epochs starting at 1")
    for row in [*hist,test]:
        for k in [*SERIES,"ms_per_image"]:
            if k=="train_loss" and row is test:
                continue
            v = row[k]
            if type(v) not in (int,float) or not math.isfinite(v) or v<0 or (
                    k not in ("ms_per_image","train_loss") and v>1):
                raise ValueError((k,v))
        if row["ms_per_image"]<=0 or row["map50_95"]>row["map50"]:
            raise ValueError(row)
        n = 618 if row is test else 620
        tp = round(n*row["recall"])
        proposed = round(tp/row["precision"])
        if not math.isclose(tp/n,row["recall"]) or not math.isclose(tp/proposed,row["precision"]):
            raise ValueError(f"Micro P/R inconsistent with {n} objects")
    selected=max(hist,key=lambda row: row["map50_95"])
    print("Best epoch by validation mAP50-95:",selected)
    print("Test:",test)
    return hist,selected


def draw(ax,key,hist,best):
    title,color=SERIES[key]
    x=[r['epoch'] for r in hist]
    y=[r[key] for r in hist]
    e=best['epoch']
    ax.plot(x,y,color=color,lw=2.3,marker='o',ms=4)
    ax.axvline(e,ls='--',color='#758391',lw=1)
    ax.scatter(e,best[key],s=90,color=color,edgecolor="white",zorder=5)
    val=format(best[key],".4f" if key=="train_loss" else ".2%")
    ax.set_title(title,loc="left",fontsize=13,weight="bold",color="#152D44",pad=14)
    ax.set_title(f"E{e}  {val}",loc="right",color=color,fontsize=10,pad=14)
    ax.set_ylim(0,1.12*max(y))
    ax.set_xticks(x)
    ax.set_xlabel("Epoch")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    if key!="train_loss":
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.spines[:].set_visible(False)
    ax.grid(axis="y",color="#DEE6EE")
    ax.tick_params(length=0,pad=6,colors="#40576C",labelsize=9)


def main():
    hist,best=validate()
    out=HERE/'results'/'audit_v1'/'curves'
    out.mkdir(parents=True,exist_ok=False)
    fig,axes=plt.subplots(3,2,figsize=(13,11),layout='constrained')
    for key,ax in zip(SERIES,axes.flat):
        draw(ax,key,hist,best)
        single,a=plt.subplots(figsize=(8,4.5),layout='constrained')
        draw(a,key,hist,best)
        single.savefig(out/(key+'.png'),dpi=170)
        plt.close(single)
    note=axes.flat[-1]
    note.axis('off')
    note.text(.03,.8,'RetinaNet  /  LensRoad',fontsize=19,weight='bold',color='#152D44')
    note.text(.03,.59,'Dashed line: best validation box mAP50–95.\nPrecision and recall: micro, score ≥ 0.25, IoU ≥ 0.50.\nTraining loss is not validation loss.\nNo test scores enter checkpoint selection.',
              va='top',fontsize=11,linespacing=1.65,color='#40576C')
    fig.savefig(out/'overview.png',dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()

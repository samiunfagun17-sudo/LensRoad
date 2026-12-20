"""Validation-only scene sensitivity and operating curves; run after audit_thresholds."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_inference import CLASSES,OUT


def run():
    d=pd.read_csv(OUT/'geometry.csv').query("split=='val'")
    matches=pd.read_csv(OUT/'matches.csv')
    sweep=pd.read_csv(OUT/'sweep.csv')
    fig,axes=plt.subplots(2,3,figsize=(14,7),sharex=True,sharey=True,layout='constrained')
    results=[]
    for ax,label in zip(axes.flat,CLASSES+['micro']):
        sub=sweep[sweep.label==label]
        for key,color in zip(['precision','recall','f1'],['#117666','#b54c25','#3447b2']):
            ax.plot(sub.threshold,sub[key],color=color,label=key)
        t=sub[sub.f1==sub.f1.max()].threshold.max()
        ax.axvline(t,color='#334255',linestyle=':')
        ax.set(title=label.replace('_',' ')+f'  |  {t:.2f}',ylim=(0,1),xlim=(.1,.9))
        ax.grid(alpha=.2)
        a=d if label=='micro' else d[d.label==label]
        b=matches if label=='micro' else matches[matches.label==label]
        for scene in sorted(a.scene.unique()):
            subset=b[b.scene!=scene]
            keep=subset.score.to_numpy()[:,None]>=np.arange(10,91)[None,:]/100
            f=2*keep[subset.type.to_numpy()=='TP'].sum(0)/(keep.sum(0)+(a.scene!=scene).sum())
            results.append(dict(label=label,omit_positive_scene=scene,threshold=(10+np.flatnonzero(f==f.max())[-1])/100,f1=f.max()))
    axes.flat[-1].legend()
    fig.suptitle('Validation only   /   IoU ≥ 0.50   /   dotted line: highest threshold at peak F1')
    fig.supxlabel('Confidence threshold')
    with (OUT/'curves.png').open('xb') as f:fig.savefig(f,format='png',dpi=125)
    report=pd.DataFrame(results)
    report.to_csv(OUT/'sensitivity.csv',index=False,mode='x')
    print(report.groupby('label').threshold.agg(['min','median','max']))
    print(matches.query("label=='Open_Manhole' and score>=.25 and type=='wrong class'").nearest.value_counts())
    print(matches.query("label=='Open_Manhole' and score>=.25 and area>=.25")[['image','type','score','area']])
    print(matches.query("label=='Cracks' and score>=.25").type.value_counts())


if __name__=='__main__':
    run()

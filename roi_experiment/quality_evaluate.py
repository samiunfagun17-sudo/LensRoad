"""Evaluate a paired-image or all-object model; ROI boxes are ground truth."""
import argparse
import json
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from data import HERE, dataset
from model import CLASS_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['paired_full','paired_roi','all_roi'],required=True)
    p.add_argument('--split',choices=['val','test'],default='val'); args=p.parse_args()
    root=HERE/'quality_v1'; folder=root/('training_'+args.experiment)
    target=folder/('evaluation_'+args.split); target.mkdir(exist_ok=False)
    source='objects_deduplicated.csv' if args.experiment=='all_roi' else 'paired_single_label.csv'
    frame=pd.read_csv(root/source); frame=frame[frame.split==args.split].reset_index(drop=True)
    mode='full' if args.experiment=='paired_full' else 'roi'
    model=keras.models.load_model(folder/'best.keras',compile=False)
    pred=model.predict(dataset(frame,mode),verbose=1).argmax(axis=1); truth=frame.class_id.to_numpy()
    kind='object' if args.experiment=='all_roi' else 'paired_single_label_image'
    report=classification_report(truth,pred,labels=np.arange(5),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(target/(kind+'_report.csv'))
    cm=confusion_matrix(truth,pred,labels=np.arange(5))
    pd.DataFrame(cm,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(target/(kind+'_confusion.csv'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(9,7)); ConfusionMatrixDisplay(cm,display_labels=CLASS_NAMES).plot(ax=ax,xticks_rotation=40,cmap='Blues')
    fig.tight_layout(); fig.savefig(target/(kind+'_confusion.png'),dpi=180); plt.close(fig)
    metrics={'metric_unit':kind,'accuracy':float(accuracy_score(truth,pred)),'samples':len(frame),
             'oracle_boxes':mode=='roi','note':'ROI classification uses annotated ground-truth boxes; not end-to-end detection.'}
    (target/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))


if __name__=='__main__': main()

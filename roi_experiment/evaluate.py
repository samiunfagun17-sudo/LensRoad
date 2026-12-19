"""Evaluate a completed model. Image scores for ROI use oracle annotated boxes."""
import argparse
import json
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from data import DATA, HERE, dataset, load_frame
from model import CLASS_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['roi','full'], required=True)
    p.add_argument('--split', choices=['val','test'], default='val')
    args = p.parse_args()
    folder = HERE / ('training_' + args.mode)
    output = folder / ('evaluation_' + args.split)
    output.mkdir(exist_ok=False)
    frame = load_frame(); frame = frame[frame.split == args.split].copy().reset_index(drop=True)
    model = keras.models.load_model(folder/'best.keras', compile=False)
    probs = model.predict(dataset(frame,args.mode), verbose=1)
    y=frame.class_id.to_numpy(); pred=probs.argmax(axis=1)
    report=classification_report(y,pred,labels=np.arange(5),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(output/'object_report.csv')
    pd.DataFrame(confusion_matrix(y,pred,labels=np.arange(5)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(output/'object_confusion.csv')
    scores=pd.DataFrame(probs,columns=CLASS_NAMES); scores['image_id']=frame.image_id
    means=scores.groupby('image_id')[CLASS_NAMES].mean()
    targets=pd.read_csv(DATA/'images.csv').set_index('image_id')['labels']
    ids=[i for i in means.index if i in targets.index and targets.loc[i] in CLASS_NAMES]
    truth=[CLASS_NAMES.index(targets.loc[i]) for i in ids]
    guess=[int(np.argmax(means.loc[i].to_numpy())) for i in ids]
    image_report=classification_report(truth,guess,labels=np.arange(5),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(image_report).T.to_csv(output/'single_label_image_report.csv')
    pd.DataFrame(confusion_matrix(truth,guess,labels=np.arange(5)),index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(output/'single_label_image_confusion.csv')
    metrics={'object_accuracy':float(accuracy_score(y,pred)), 'single_label_image_accuracy':float(accuracy_score(truth,guess)), 'objects':len(y), 'single_label_images':len(ids), 'note':'ROI uses ground-truth boxes, not a detector; image metric excludes multiclass images.'}
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2))


if __name__ == '__main__': main()

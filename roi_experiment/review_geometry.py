"""Flag unusually elongated boxes for manual annotation/crop review."""
import json
import pandas as pd
from data import DATA


def main():
    output=DATA/'review_elongated_boxes.csv'
    if output.exists(): raise FileExistsError(output)
    frame=pd.read_csv(DATA/'objects.csv')
    def ratio(box):
        _,_,w,h=json.loads(box)
        return max(w/h,h/w)
    frame['aspect_ratio']=frame.bbox.map(ratio)
    selected=frame[frame.aspect_ratio>=8].copy()
    selected.to_csv(output,index=False)
    print('Boxes with aspect ratio >= 8:',len(selected))
    print(selected.groupby('label').size().to_string())
    print('These are review candidates, not confirmed incorrect annotations.')


if __name__=='__main__': main()

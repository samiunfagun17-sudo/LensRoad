"""Compare completed frozen and fine-tuned held-out reports, without overwriting."""
import json
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent

def main():
    final = HERE/'resumed_roi_v1'/'final'
    # The resume runner also calls this function against its staging tree.
    tuned = final if final.is_dir() else HERE/'fine_tuning_v1'
    output=tuned/'comparison_with_frozen.csv'
    if output.is_file():
        print(pd.read_csv(output).to_string(index=False))
        return
    rows=[]
    for name in ('paired_roi','all_roi'):
        for version,root in [('frozen',HERE/'approved_training_cached_v1'),('fine_tuned',tuned)]:
            path=root/name/'test_metrics.json'
            if not path.is_file(): raise FileNotFoundError(f'Run is not complete: {path}')
            row=json.loads(path.read_text()); row['version']=version; rows.append(row)
    pd.DataFrame(rows).to_csv(output,index=False,mode='x'); print('Saved',output)

if __name__=='__main__': main()

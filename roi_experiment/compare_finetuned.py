"""Compare completed frozen and fine-tuned held-out reports, without overwriting."""
import json
import pandas as pd
from data import HERE

def main():
    output=HERE/'fine_tuning_v1'/'comparison_with_frozen.csv'
    if output.exists(): raise FileExistsError(output)
    rows=[]
    for name in ('paired_roi','all_roi'):
        for version,root in [('frozen',HERE/'approved_training_cached_v1'),('fine_tuned',HERE/'fine_tuning_v1')]:
            path=root/name/'test_metrics.json'
            if not path.is_file(): raise FileNotFoundError(f'Run is not complete: {path}')
            row=json.loads(path.read_text()); row['version']=version; rows.append(row)
    pd.DataFrame(rows).to_csv(output,index=False); print('Saved',output)

if __name__=='__main__': main()

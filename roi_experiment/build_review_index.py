"""Build a browser index of the 180 annotation review panels."""
import html
from pathlib import Path
import pandas as pd


def main():
    here=Path(__file__).resolve().parent
    root=here/'quality_v1'; output=root/'elongated_review.html'
    if output.exists(): raise FileExistsError(output)
    df=pd.read_csv(here/'prepared_v2'/'review_elongated_boxes.csv')
    parts=['<!doctype html><meta charset="utf-8"><title>Elongated box review</title>',
           '<style>body{font:16px sans-serif;max-width:950px;margin:auto} img{width:100%;height:auto} article{border-bottom:2px solid #888;margin:1em 0}</style>',
           '<h1>Elongated bounding-box candidates</h1><p>Red: target polygon; cyan: other polygons; yellow: target bounding box. These are candidates, not confirmed errors. Narrow cracks may be valid.</p>']
    for row in df.itertuples():
        path=root/'elongated_previews'/f'{row.annotation_id}.jpg'
        if not path.is_file(): raise FileNotFoundError(path)
        label=html.escape(f'{row.annotation_id}: {row.label}, split {row.split}, {row.filename}')
        parts.append(f'<article><h2>{label}</h2><img loading="lazy" src="elongated_previews/{row.annotation_id}.jpg" alt="{label}"></article>')
    output.write_text('\n'.join(parts),encoding='utf8'); print(f'Created {output}, {len(df)} panels')


if __name__=='__main__': main()

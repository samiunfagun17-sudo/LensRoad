"""Create overview sheets for the elongated-box review panels."""
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    root=Path(__file__).resolve().parent/'quality_v1'
    output=root/'review_contact_sheets'
    output.mkdir(exist_ok=False)
    files=sorted((root/'elongated_previews').glob('*.jpg'),key=lambda p:int(p.stem))
    for start in range(0,len(files),20):
        sheet=Image.new('RGB',(1800,1200),'white')
        for pos,path in enumerate(files[start:start+20]):
            with Image.open(path) as im:
                im.thumbnail((360,276))
                x=(pos%5)*360; y=(pos//5)*300
                sheet.paste(im,(x,y)); ImageDraw.Draw(sheet).text((x+3,y+278),f'annotation {path.stem}',fill='black')
        sheet.save(output/f'sheet_{start//20+1:02}.jpg',quality=90)
    print('Created',len(list(output.glob('*.jpg'))),'contact sheets')


if __name__=='__main__': main()

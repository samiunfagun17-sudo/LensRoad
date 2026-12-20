"""Trace the original village detections to anchors; no changes to postprocessing."""
from collections import OrderedDict
import json
from PIL import Image,ImageOps
from audit_inference import ROOT,OUT,WEIGHTS,load_model,save,CLASSES


def run():
    import torch
    from torchvision.transforms.functional import to_tensor
    from torchvision.ops import clip_boxes_to_image,box_iou
    torch.set_num_threads(2)
    model,device=load_model(WEIGHTS,.25)
    info=json.loads((OUT/'external_0.json').read_text())
    with Image.open(ROOT/'test_images'/info['name']) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
    with torch.inference_mode():
        x=to_tensor(rgb)
        inputs,_=model.transform([x])
        feat=model.backbone(inputs.tensors)
        maps=list(feat.values()) if isinstance(feat,OrderedDict) else [feat]
        head=model.head(maps)
        anchors=model.anchor_generator(inputs,maps)[0]
        scores=head['cls_logits'][0].sigmoid()
        deltas=head['bbox_regression'][0]
        raw=model.box_coder.decode_single(deltas,anchors)
        h,w=inputs.image_sizes[0]
        factor=torch.tensor([rgb.width/w,rgb.height/h]*2)
        clipped=clip_boxes_to_image(raw,(h,w))*factor
        levels=torch.cat([torch.full((m.shape[2]*m.shape[3]*9,),3+j) for j,m in enumerate(maps)])
        report={'input_range':[x.min().item(),x.max().item()],'image_hw':[h,w],
                'padded_hw':list(inputs.tensors.shape[-2:]),'max_channel_zero':scores[:,0].max().item(),
                'above_025_before_nms':(scores>.25).sum(0).tolist(),'anchors':len(anchors),'trace':[]}
        for r in info['variants']['original']['rows']:
            k=CLASSES.index(r['label'])+1
            score=scores[:,k]
            i=int(torch.argmin(abs(score-r['confidence'])))
            assert torch.allclose(clipped[i],torch.tensor(r['xyxy']),atol=.01)
            matching=(score>.25)&(box_iou(clipped[i:i+1],clipped)[0]>.5)
            report['trace'].append(dict(label=r['label'],level=int(levels[i]),anchor_resized=anchors[i].tolist(),
                decoded_resized=raw[i].tolist(),returned=clipped[i].tolist(),score=score[i].item(),
                fraction=float((clipped[i,2:]-clipped[i,:2]).prod()/(rgb.width*rgb.height)),
                candidates_iou_over_half_including_self=int(matching.sum())))
        print(report)
        save(OUT/'anchor_trace.json',report)


if __name__=='__main__':
    run()

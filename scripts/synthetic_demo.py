"""Small runnable CLIP retrieval demo using generated shapes only (not benchmark evidence)."""
import argparse
from PIL import Image,ImageDraw
import torch
import torch.nn.functional as F
import open_clip
p=argparse.ArgumentParser();p.add_argument('--query',default='a red circle on a white background');args=p.parse_args()
device='cuda' if torch.cuda.is_available() else 'cpu'
model,_,preprocess=open_clip.create_model_and_transforms('ViT-B-32-quickgelu',pretrained='openai')
model=model.to(device).eval()
tokenizer=open_clip.get_tokenizer('ViT-B-32-quickgelu')
items=[('red circle','red','circle'),('blue square','blue','square'),('green triangle','green','triangle')]
images=[]
for _,color,shape in items:
    im=Image.new('RGB',(224,224),'white');d=ImageDraw.Draw(im)
    if shape=='circle':d.ellipse((40,40,184,184),fill=color)
    elif shape=='square':d.rectangle((40,40,184,184),fill=color)
    else:d.polygon([(112,35),(35,185),(189,185)],fill=color)
    images.append(preprocess(im))
with torch.inference_mode():
    iv=F.normalize(model.encode_image(torch.stack(images).to(device)).float(),dim=-1)
    tv=F.normalize(model.encode_text(tokenizer([args.query]).to(device)).float(),dim=-1)
scores=(tv@iv.T).cpu()[0];order=torch.argsort(scores,descending=True)
print('Query:',args.query)
for i,j in enumerate(order.tolist(),1):print(f'{i}: {items[j][0]} | cosine={scores[j].item():.4f}')

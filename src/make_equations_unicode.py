from PIL import Image, ImageDraw, ImageFont
import os
ROOT=os.path.dirname(os.path.dirname(__file__)); OUT=os.path.join(ROOT,'report','equations'); os.makedirs(OUT,exist_ok=True)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
F=ImageFont.truetype(font,34)
eqs={
'function_composition':'ŷ = fθₙ ∘ fθₙ₋₁ ∘ ··· ∘ fθ₁(X)',
'conv1d':'Z[b,o,i] = b[o] + Σ(c=1..Cᵢₙ) Σ(k=0..K−1) W[o,c,k] · X[b,c, i·s + k − p]',
'conv_out':'Lₒᵤₜ = ⌊(L + 2p − d(K−1) − 1) / s⌋ + 1',
'relu':'ReLU(x) = max(0, x)',
'bce':'L_BCE = −(1/B) Σᵢ [ yᵢ log σ(zᵢ) + (1−yᵢ) log(1−σ(zᵢ)) ]',
'bce_grad':'∂L/∂zᵢ = (σ(zᵢ) − yᵢ)/B,     σ(z) = 1/(1+e^(−z))',
'standardize':'xⱼ(std) = (xⱼ − μⱼ) / σⱼ',
'mse':'MSE = (1/n) Σᵢ (yᵢ − ŷᵢ)²',
'mae':'MAE = (1/n) Σᵢ |yᵢ − ŷᵢ|',
'rmse':'RMSE = √[(1/n) Σᵢ (yᵢ − ŷᵢ)²]',
'r2':'R² = 1 − [Σᵢ(yᵢ − ŷᵢ)²] / [Σᵢ(yᵢ − ȳ)²]',
'conv_dw':'∂L/∂W[o,c,k] = Σ(b,i) (∂L/∂Z[b,o,i]) · X[b,c, i·s+k−p]',
'logtarget':'t = log(1+y),     t̃ = (t−μₜ)/σₜ,     ŷ = exp(σₜ·t̂ + μₜ) − 1'
}
for name,text in eqs.items():
    box=ImageDraw.Draw(Image.new('RGB',(1,1),'white')).textbbox((0,0),text,font=F)
    w=box[2]-box[0]+80; h=box[3]-box[1]+50
    im=Image.new('RGB',(w,h),'white'); d=ImageDraw.Draw(im); d.text((40,20),text,font=F,fill='black')
    im.save(os.path.join(OUT,name+'.png'))
# architecture
im=Image.new('RGB',(1600,300),'white'); d=ImageDraw.Draw(im); f=ImageFont.truetype(font,28)
labels=['Input sequence','Conv1D','ReLU','Global Max Pool','Dense','Output']; xs=[40,310,570,780,1150,1370]
for x,l in zip(xs,labels):
    bbox=d.textbbox((0,0),l,font=f); ww=bbox[2]-bbox[0]+35; hh=65
    d.rounded_rectangle((x,115,x+ww,115+hh),radius=12,outline='black',width=2); d.text((x+17,130),l,font=f,fill='black')
for i in range(len(xs)-1):
    start=xs[i]+200 if i==0 else xs[i]+180
    end=xs[i+1]-15
    d.line((start,147,end,147),fill='black',width=3); d.polygon([(end,147),(end-16,138),(end-16,156)],fill='black')
im.save(os.path.join(OUT,'architecture.png'))

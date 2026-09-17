import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

class Conv1D:
    def __init__(self, in_channels, out_channels, kernel_size, rng=None):
        self.in_channels=in_channels; self.out_channels=out_channels; self.kernel_size=kernel_size
        rng = np.random.default_rng() if rng is None else rng
        fan_in = in_channels*kernel_size
        self.W = rng.normal(0, np.sqrt(2.0/fan_in), size=(out_channels,in_channels,kernel_size)).astype(np.float32)
        self.b = np.zeros(out_channels, dtype=np.float32)
        self.params={'W':self.W,'b':self.b}; self.grads={}
    def forward(self,x):
        self.x=x
        # windows: B,C,Lout,K
        self.windows=sliding_window_view(x, self.kernel_size, axis=2)
        y=np.einsum('bclk,ock->bol', self.windows, self.W) + self.b[None,:,None]
        return y
    def backward(self,dy):
        self.grads['W']=np.einsum('bol,bclk->ock',dy,self.windows)
        self.grads['b']=dy.sum(axis=(0,2))
        B,C,L=self.x.shape; K=self.kernel_size; Lout=dy.shape[2]
        dx=np.zeros_like(self.x)
        # dx[:,:,j+k] += dy[:,o,j]*W[o,c,k]
        for k in range(K):
            contrib=np.einsum('bol,oc->bcl',dy,self.W[:,:,k])
            dx[:,:,k:k+Lout]+=contrib
        return dx

class ReLU:
    def forward(self,x): self.mask=x>0; return np.maximum(x,0)
    def backward(self,dy): return dy*self.mask

class GlobalMaxPool1D:
    def forward(self,x):
        self.x=x; self.idx=np.argmax(x,axis=2); return np.max(x,axis=2)
    def backward(self,dy):
        dx=np.zeros_like(self.x)
        B,C,_=self.x.shape
        dx[np.arange(B)[:,None], np.arange(C)[None,:], self.idx]=dy
        return dx

class Dense:
    def __init__(self,in_dim,out_dim,rng=None, he=True):
        rng=np.random.default_rng() if rng is None else rng
        scale=np.sqrt(2/in_dim) if he else np.sqrt(1/in_dim)
        self.W=rng.normal(0,scale,size=(in_dim,out_dim)).astype(np.float32)
        self.b=np.zeros(out_dim,dtype=np.float32)
        self.params={'W':self.W,'b':self.b}; self.grads={}
    def forward(self,x): self.x=x; return x@self.W+self.b
    def backward(self,dy):
        self.grads['W']=self.x.T@dy; self.grads['b']=dy.sum(axis=0); return dy@self.W.T

class Embedding:
    def __init__(self,vocab_size,embed_dim,rng=None):
        rng=np.random.default_rng() if rng is None else rng
        self.W=rng.normal(0,0.05,size=(vocab_size,embed_dim)).astype(np.float32); self.W[0]=0
        self.params={'W':self.W}; self.grads={}
    def forward(self,idx): self.idx=idx; return self.W[idx]
    def backward(self,dy):
        g=np.zeros_like(self.W)
        np.add.at(g,self.idx,dy)
        g[0]=0
        self.grads['W']=g
        return None

class Adam:
    def __init__(self, named_params, lr=1e-3, beta1=.9,beta2=.999,eps=1e-8):
        self.named_params=named_params; self.lr=lr; self.b1=beta1; self.b2=beta2; self.eps=eps; self.t=0
        self.m={k:np.zeros_like(p) for k,p,_ in named_params}; self.v={k:np.zeros_like(p) for k,p,_ in named_params}
    def step(self):
        self.t+=1
        for name,p,gfun in self.named_params:
            g=gfun()
            self.m[name]=self.b1*self.m[name]+(1-self.b1)*g
            self.v[name]=self.b2*self.v[name]+(1-self.b2)*(g*g)
            mh=self.m[name]/(1-self.b1**self.t); vh=self.v[name]/(1-self.b2**self.t)
            p-=self.lr*mh/(np.sqrt(vh)+self.eps)

def sigmoid(x):
    x=np.clip(x,-30,30); return 1/(1+np.exp(-x))

def bce_with_logits(logits,y):
    y=y.reshape(-1,1).astype(np.float32)
    # stable BCE
    loss=np.mean(np.maximum(logits,0)-logits*y+np.log1p(np.exp(-np.abs(logits))))
    p=sigmoid(logits); grad=(p-y)/len(y)
    return float(loss),grad,p

def mse_loss(pred,y):
    y=y.reshape(-1,1).astype(np.float32)
    diff=pred-y; return float(np.mean(diff**2)), 2*diff/len(y)

class NumericCNNBinary:
    def __init__(self,seq_len,channels=16,kernel_size=3,seed=42):
        rng=np.random.default_rng(seed)
        self.conv=Conv1D(1,channels,kernel_size,rng); self.relu=ReLU(); self.pool=GlobalMaxPool1D(); self.fc=Dense(channels,1,rng,he=False)
    def forward(self,x):
        z=self.conv.forward(x[:,None,:]); h=self.relu.forward(z); p=self.pool.forward(h); return self.fc.forward(p)
    def backward(self,d): return self.conv.backward(self.relu.backward(self.pool.backward(self.fc.backward(d))))
    def optimizer(self,lr=1e-3):
        items=[]
        for lname,layer in [('conv',self.conv),('fc',self.fc)]:
            for pn,p in layer.params.items(): items.append((f'{lname}.{pn}',p,lambda l=layer,n=pn: l.grads[n]))
        return Adam(items,lr)

class NumericCNNRegressor(NumericCNNBinary): pass

class TextCNNBinary:
    def __init__(self,vocab_size,embed_dim=24,channels=24,kernel_size=3,seed=42):
        rng=np.random.default_rng(seed)
        self.emb=Embedding(vocab_size,embed_dim,rng); self.conv=Conv1D(embed_dim,channels,kernel_size,rng); self.relu=ReLU(); self.pool=GlobalMaxPool1D(); self.fc=Dense(channels,1,rng,he=False)
    def forward(self,idx):
        e=self.emb.forward(idx)             # B,L,E
        x=np.transpose(e,(0,2,1))          # B,E,L
        z=self.conv.forward(x); h=self.relu.forward(z); p=self.pool.forward(h); return self.fc.forward(p)
    def backward(self,d):
        d=self.fc.backward(d); d=self.pool.backward(d); d=self.relu.backward(d); d=self.conv.backward(d); d=np.transpose(d,(0,2,1)); self.emb.backward(d)
    def optimizer(self,lr=1e-3):
        items=[]
        for lname,layer in [('emb',self.emb),('conv',self.conv),('fc',self.fc)]:
            for pn,p in layer.params.items(): items.append((f'{lname}.{pn}',p,lambda l=layer,n=pn: l.grads[n]))
        return Adam(items,lr)

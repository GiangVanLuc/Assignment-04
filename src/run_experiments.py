import os, re, json, time, math
from collections import Counter
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from numpy_cnn import TextCNNBinary, NumericCNNBinary, NumericCNNRegressor, bce_with_logits, mse_loss, sigmoid

ROOT=os.path.dirname(os.path.dirname(__file__))
DATA=os.path.join(ROOT,'data'); FIG=os.path.join(ROOT,'results','figures'); MET=os.path.join(ROOT,'results','metrics')
os.makedirs(FIG,exist_ok=True); os.makedirs(MET,exist_ok=True)
SEED=42
np.random.seed(SEED); torch.manual_seed(SEED)

def save_json(name,obj):
    with open(os.path.join(MET,name),'w',encoding='utf8') as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def plot_history(hist,title,file,metric='loss'):
    plt.figure(figsize=(7,4.5))
    plt.plot(hist['train'],marker='o',label='Train')
    if hist.get('val'): plt.plot(hist['val'],marker='o',label='Validation')
    plt.xlabel('Epoch'); plt.ylabel(metric); plt.title(title); plt.grid(alpha=.25); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG,file),dpi=180); plt.close()

def plot_cm(cm,labels,title,file):
    plt.figure(figsize=(5,4.2)); plt.imshow(cm,cmap='Blues'); plt.title(title); plt.colorbar();
    plt.xticks(range(len(labels)),labels); plt.yticks(range(len(labels)),labels); plt.xlabel('Predicted'); plt.ylabel('Actual')
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): plt.text(j,i,str(cm[i,j]),ha='center',va='center')
    plt.tight_layout(); plt.savefig(os.path.join(FIG,file),dpi=180); plt.close()

def best_f1_threshold(y,p):
    best_t,best_f=0.5,-1
    for t in np.linspace(0.1,0.9,81):
        f=f1_score(y,(p>=t).astype(int),zero_division=0)
        if f>best_f: best_f,best_t=f,float(t)
    return best_t

def bin_metrics(y,p,threshold=.5):
    yp=(p>=threshold).astype(int)
    return {'accuracy':float(accuracy_score(y,yp)),'precision':float(precision_score(y,yp,zero_division=0)),
            'recall':float(recall_score(y,yp,zero_division=0)),'f1':float(f1_score(y,yp,zero_division=0)),
            'confusion_matrix':confusion_matrix(y,yp).tolist(),'threshold':float(threshold)}

def tokenize(s): return re.findall(r"[a-z0-9']+",str(s).lower())

def build_vocab(texts,max_vocab=5000):
    c=Counter();
    for t in texts: c.update(tokenize(t))
    words=[w for w,_ in c.most_common(max_vocab-2)]
    vocab={'<PAD>':0,'<OOV>':1}; vocab.update({w:i+2 for i,w in enumerate(words)})
    return vocab

def encode_texts(texts,vocab,max_len=80):
    arr=np.zeros((len(texts),max_len),dtype=np.int64)
    for i,t in enumerate(texts):
        ids=[vocab.get(w,1) for w in tokenize(t)][:max_len]
        arr[i,:len(ids)]=ids
    return arr

def train_scratch_binary(model,Xtr,ytr,Xv,yv,epochs=3,batch=128,lr=1e-3):
    opt=model.optimizer(lr); hist={'train':[],'val':[]}; rng=np.random.default_rng(SEED)
    for ep in range(epochs):
        idx=rng.permutation(len(Xtr)); losses=[]
        for s in range(0,len(idx),batch):
            bi=idx[s:s+batch]; logits=model.forward(Xtr[bi]); loss,dlog,_=bce_with_logits(logits,ytr[bi]); model.backward(dlog); opt.step(); losses.append(loss)
        val_logits=[]
        for s in range(0,len(Xv),batch): val_logits.append(model.forward(Xv[s:s+batch]))
        vl=np.concatenate(val_logits); vloss=bce_with_logits(vl,yv)[0]
        hist['train'].append(float(np.mean(losses))); hist['val'].append(float(vloss)); print('scratch binary',ep+1,hist['train'][-1],vloss)
    return hist

def train_scratch_reg(model,Xtr,ytr,Xv,yv,epochs=8,batch=128,lr=1e-3):
    opt=model.optimizer(lr); hist={'train':[],'val':[]}; rng=np.random.default_rng(SEED)
    for ep in range(epochs):
        idx=rng.permutation(len(Xtr)); losses=[]
        for s in range(0,len(idx),batch):
            bi=idx[s:s+batch]; pred=model.forward(Xtr[bi]); loss,dp=mse_loss(pred,ytr[bi]); model.backward(dp); opt.step(); losses.append(loss)
        vp=np.concatenate([model.forward(Xv[s:s+batch]) for s in range(0,len(Xv),batch)])
        vl=mse_loss(vp,yv)[0]; hist['train'].append(float(np.mean(losses))); hist['val'].append(float(vl)); print('scratch reg',ep+1,hist['train'][-1],vl)
    return hist

class TorchTextCNN(nn.Module):
    def __init__(self,vocab,emb=24,ch=24):
        super().__init__(); self.emb=nn.Embedding(vocab,emb,padding_idx=0); self.conv=nn.Conv1d(emb,ch,3); self.fc=nn.Linear(ch,1)
    def forward(self,x):
        x=self.emb(x).transpose(1,2); x=torch.relu(self.conv(x)); x=torch.amax(x,dim=2); return self.fc(x).squeeze(1)
class TorchNumericCNN(nn.Module):
    def __init__(self,ch=16):
        super().__init__(); self.conv=nn.Conv1d(1,ch,3); self.fc=nn.Linear(ch,1)
    def forward(self,x):
        x=torch.relu(self.conv(x.unsqueeze(1))); x=torch.amax(x,dim=2); return self.fc(x).squeeze(1)

def torch_binary(model,Xtr,ytr,Xv,yv,epochs=3,batch=128,lr=1e-3):
    opt=torch.optim.Adam(model.parameters(),lr=lr); lossfn=nn.BCEWithLogitsLoss(); hist={'train':[],'val':[]}
    tr=DataLoader(TensorDataset(torch.tensor(Xtr),torch.tensor(ytr,dtype=torch.float32)),batch_size=batch,shuffle=True)
    Xvt=torch.tensor(Xv); yvt=torch.tensor(yv,dtype=torch.float32)
    for ep in range(epochs):
        model.train(); ls=[]
        for xb,yb in tr:
            opt.zero_grad(); out=model(xb); loss=lossfn(out,yb); loss.backward(); opt.step(); ls.append(loss.item())
        model.eval();
        with torch.no_grad(): vl=lossfn(model(Xvt),yvt).item()
        hist['train'].append(float(np.mean(ls))); hist['val'].append(float(vl)); print('torch binary',ep+1,hist['train'][-1],vl)
    return hist

def torch_reg(model,Xtr,ytr,Xv,yv,epochs=8,batch=128,lr=1e-3):
    opt=torch.optim.Adam(model.parameters(),lr=lr); lossfn=nn.MSELoss(); hist={'train':[],'val':[]}
    tr=DataLoader(TensorDataset(torch.tensor(Xtr,dtype=torch.float32),torch.tensor(ytr,dtype=torch.float32)),batch_size=batch,shuffle=True)
    Xvt=torch.tensor(Xv,dtype=torch.float32); yvt=torch.tensor(yv,dtype=torch.float32)
    for ep in range(epochs):
        model.train(); ls=[]
        for xb,yb in tr:
            opt.zero_grad(); out=model(xb); loss=lossfn(out,yb); loss.backward(); opt.step(); ls.append(loss.item())
        model.eval();
        with torch.no_grad(): vl=lossfn(model(Xvt),yvt).item()
        hist['train'].append(float(np.mean(ls))); hist['val'].append(float(vl)); print('torch reg',ep+1,hist['train'][-1],vl)
    return hist

def experiment_comments():
    print('\n=== COMMENTS ===')
    df=pd.read_csv(os.path.join(DATA,'comments.csv'))
    df['Title']=df['Title'].fillna(''); df['Review Text']=df['Review Text'].fillna('')
    df['text']=(df['Title'].str.strip()+' '+df['Review Text'].str.strip()).str.strip()
    df=df[df['text'].str.len()>0].drop_duplicates('text').copy()
    y=df['Recommended IND'].astype(int).to_numpy(); texts=df['text'].to_numpy()
    # fixed 16k stratified subset
    idx=np.arange(len(df)); idx,_=train_test_split(idx,train_size=16000,stratify=y,random_state=SEED)
    texts=texts[idx]; y=y[idx]
    tr_idx,te_idx=train_test_split(np.arange(len(y)),test_size=2000,stratify=y,random_state=SEED)
    tr_idx,va_idx=train_test_split(tr_idx,test_size=2000,stratify=y[tr_idx],random_state=SEED)
    vocab=build_vocab(texts[tr_idx],5000); X=encode_texts(texts,vocab,80)
    Xtr,Xv,Xte=X[tr_idx],X[va_idx],X[te_idx]; ytr,yv,yte=y[tr_idx],y[va_idx],y[te_idx]
    meta={'raw_rows':23486,'clean_rows':int(len(df)),'subset':16000,'train':len(tr_idx),'val':len(va_idx),'test':len(te_idx),'vocab_size':len(vocab),'max_len':80,'positive_rate_train':float(ytr.mean())}
    save_json('comments_meta.json',meta)
    t=time.time(); sm=TextCNNBinary(len(vocab),24,24,3,SEED); sh=train_scratch_binary(sm,Xtr,ytr,Xv,yv,epochs=3,lr=2e-3); st=time.time()-t
    sv=sigmoid(np.concatenate([sm.forward(Xv[s:s+256]) for s in range(0,len(Xv),256)])).ravel(); sth=best_f1_threshold(yv,sv); slog=np.concatenate([sm.forward(Xte[s:s+256]) for s in range(0,len(Xte),256)]); sp=sigmoid(slog).ravel(); sr=bin_metrics(yte,sp,sth); sr['train_seconds']=st
    plot_history(sh,'Customer Comments - NumPy CNN','comments_numpy_loss.png'); plot_cm(np.array(sr['confusion_matrix']),['Not rec.','Recommend'],'Comments - NumPy','comments_numpy_cm.png')
    t=time.time(); tm=TorchTextCNN(len(vocab)); th=torch_binary(tm,Xtr,ytr,Xv,yv,epochs=3,lr=2e-3); tt=time.time()-t
    with torch.no_grad(): tv=torch.sigmoid(tm(torch.tensor(Xv))).numpy(); tth=best_f1_threshold(yv,tv); tp=torch.sigmoid(tm(torch.tensor(Xte))).numpy(); tr=bin_metrics(yte,tp,tth); tr['train_seconds']=tt
    plot_history(th,'Customer Comments - PyTorch CNN','comments_torch_loss.png'); plot_cm(np.array(tr['confusion_matrix']),['Not rec.','Recommend'],'Comments - PyTorch','comments_torch_cm.png')
    out={'meta':meta,'numpy':sr,'pytorch':tr}; save_json('comments_results.json',out); return out

def prep_diabetes():
    df=pd.read_csv(os.path.join(DATA,'diabetes.csv'))
    # pedagogical feature sequence; omit location/year (high-cardinality/geographic/time metadata)
    base=['age','race:AfricanAmerican','race:Asian','race:Caucasian','race:Hispanic','race:Other','hypertension','heart_disease','bmi','hbA1c_level','blood_glucose_level']
    cat=pd.get_dummies(df[['gender','smoking_history']],dtype=float)
    X=pd.concat([df[base].astype(float),cat],axis=1); y=df['diabetes'].astype(int).to_numpy()
    idx=np.arange(len(df)); idx,_=train_test_split(idx,train_size=50000,stratify=y,random_state=SEED)
    X=X.iloc[idx].reset_index(drop=True); y=y[idx]
    tri,tei=train_test_split(np.arange(len(y)),test_size=5000,stratify=y,random_state=SEED); tri,vai=train_test_split(tri,test_size=5000,stratify=y[tri],random_state=SEED)
    scaler=StandardScaler().fit(X.iloc[tri]); Xa=scaler.transform(X).astype(np.float32)
    return Xa[tri],y[tri],Xa[vai],y[vai],Xa[tei],y[tei],list(X.columns),len(df)

def experiment_diabetes():
    print('\n=== DIABETES ==='); Xtr,ytr,Xv,yv,Xte,yte,cols,total=prep_diabetes()
    meta={'raw_rows':total,'subset':50000,'train':len(ytr),'val':len(yv),'test':len(yte),'features':cols,'n_features':len(cols),'positive_rate_train':float(ytr.mean())}; save_json('diabetes_meta.json',meta)
    t=time.time(); sm=NumericCNNBinary(Xtr.shape[1],16,3,SEED); sh=train_scratch_binary(sm,Xtr,ytr,Xv,yv,epochs=4,lr=2e-3); st=time.time()-t
    sv=sigmoid(np.concatenate([sm.forward(Xv[s:s+256]) for s in range(0,len(Xv),256)])).ravel(); sth=best_f1_threshold(yv,sv); sp=sigmoid(np.concatenate([sm.forward(Xte[s:s+256]) for s in range(0,len(Xte),256)])).ravel(); sr=bin_metrics(yte,sp,sth); sr['train_seconds']=st
    plot_history(sh,'Diabetes - NumPy 1D CNN','diabetes_numpy_loss.png'); plot_cm(np.array(sr['confusion_matrix']),['No','Yes'],'Diabetes - NumPy','diabetes_numpy_cm.png')
    t=time.time(); tm=TorchNumericCNN(16); th=torch_binary(tm,Xtr,ytr,Xv,yv,epochs=4,lr=2e-3); tt=time.time()-t
    with torch.no_grad(): tv=torch.sigmoid(tm(torch.tensor(Xv,dtype=torch.float32))).numpy(); tth=best_f1_threshold(yv,tv); tp=torch.sigmoid(tm(torch.tensor(Xte,dtype=torch.float32))).numpy(); tr=bin_metrics(yte,tp,tth); tr['train_seconds']=tt
    plot_history(th,'Diabetes - PyTorch 1D CNN','diabetes_torch_loss.png'); plot_cm(np.array(tr['confusion_matrix']),['No','Yes'],'Diabetes - PyTorch','diabetes_torch_cm.png')
    out={'meta':meta,'numpy':sr,'pytorch':tr}; save_json('diabetes_results.json',out); return out

def prep_house():
    df=pd.read_csv(os.path.join(DATA,'house_price.csv'))
    feat=['timeline_hours','area_m2','bedrooms','bathrooms','floors','frontage']
    df=df.dropna(subset=['price_million_vnd']).copy(); df['frontage']=df['frontage'].astype(float)
    X=df[feat].astype(float); y=df['price_million_vnd'].astype(float).to_numpy()
    # Select the subset and split before learning target cutoffs.  The prior
    # version computed these quantiles on the full CSV, which let test targets
    # influence which examples were retained.
    idx=np.arange(len(y)); idx,_=train_test_split(idx,train_size=min(30000,len(y)),random_state=SEED)
    X=X.iloc[idx].reset_index(drop=True); y=y[idx]
    tri,tei=train_test_split(np.arange(len(y)),test_size=3000,random_state=SEED); tri,vai=train_test_split(tri,test_size=3000,random_state=SEED)
    train_lo,train_hi=np.quantile(y[tri],[.01,.99])
    train_keep=(y[tri]>=train_lo)&(y[tri]<=train_hi)
    train_idx=tri[train_keep]
    Xtr=X.iloc[train_idx].copy(); ytr=y[train_idx].copy()
    # Validation and test keep every sampled row; they do not participate in
    # fitting imputation, scaling, target transforms, or the outlier rule.
    med=Xtr.median()
    Xtr=Xtr.fillna(med); Xv=X.iloc[vai].fillna(med); Xte=X.iloc[tei].fillna(med)
    xs=StandardScaler().fit(Xtr)
    Xtr_s=xs.transform(Xtr).astype(np.float32)
    Xv_s=xs.transform(Xv).astype(np.float32)
    Xte_s=xs.transform(Xte).astype(np.float32)
    # Fit the log-target normalization on retained training rows only.
    ytr_log=np.log1p(ytr); mu=ytr_log.mean(); sd=ytr_log.std()
    ytr_s=((ytr_log-mu)/sd).astype(np.float32)
    yv_s=((np.log1p(y[vai])-mu)/sd).astype(np.float32)
    yte_s=((np.log1p(y[tei])-mu)/sd).astype(np.float32)
    return (Xtr_s,ytr_s,Xv_s,yv_s,Xte_s,yte_s,y[tei],feat,mu,sd,len(df),
            float(train_lo),float(train_hi),len(tri),len(train_idx))

def reg_metrics(ytrue,ypred):
    return {'mae_million_vnd':float(mean_absolute_error(ytrue,ypred)), 'rmse_million_vnd':float(mean_squared_error(ytrue,ypred)**0.5), 'r2':float(r2_score(ytrue,ypred))}

def plot_reg(y,yp,title,file):
    plt.figure(figsize=(5.5,5)); n=min(1500,len(y)); ii=np.linspace(0,len(y)-1,n,dtype=int); plt.scatter(y[ii],yp[ii],s=8,alpha=.35); mn=min(y[ii].min(),yp[ii].min()); mx=max(y[ii].max(),yp[ii].max()); plt.plot([mn,mx],[mn,mx],'--'); plt.xlabel('Actual price (million VND)'); plt.ylabel('Predicted price (million VND)'); plt.title(title); plt.tight_layout(); plt.savefig(os.path.join(FIG,file),dpi=180); plt.close()

def experiment_house():
    print('\n=== HOUSE ==='); Xtr,ytr,Xv,yv,Xte,yte,yraw,feat,mu,sd,total,lo,hi,train_before_trim,train_after_trim=prep_house()
    meta={'rows_after_target_drop':total,'subset':30000,'train_before_target_trim':train_before_trim,'train':train_after_trim,'val':len(yv),'test':len(yte),'validation_and_test_rows_kept_unfiltered':True,'features':feat,'target':'price_million_vnd','target_trim_quantiles_train_only':[lo,hi],'target_transform':'standardized log1p fitted on retained training rows'}; save_json('house_meta.json',meta)
    t=time.time(); sm=NumericCNNRegressor(Xtr.shape[1],20,3,SEED); sh=train_scratch_reg(sm,Xtr,ytr,Xv,yv,epochs=10,lr=2e-3); st=time.time()-t
    ps=np.concatenate([sm.forward(Xte[s:s+256]) for s in range(0,len(Xte),256)]).ravel(); yp=np.expm1(ps*sd+mu); sr=reg_metrics(yraw,yp); sr['train_seconds']=st
    plot_history(sh,'House Price - NumPy 1D CNN','house_numpy_loss.png',metric='MSE (standardized log target)'); plot_reg(yraw,yp,'House Price - NumPy','house_numpy_actual_pred.png')
    t=time.time(); tm=TorchNumericCNN(20); th=torch_reg(tm,Xtr,ytr,Xv,yv,epochs=10,lr=2e-3); tt=time.time()-t
    with torch.no_grad(): pt=tm(torch.tensor(Xte,dtype=torch.float32)).numpy(); ypt=np.expm1(pt*sd+mu); tr=reg_metrics(yraw,ypt); tr['train_seconds']=tt
    plot_history(th,'House Price - PyTorch 1D CNN','house_torch_loss.png',metric='MSE (standardized log target)'); plot_reg(yraw,ypt,'House Price - PyTorch','house_torch_actual_pred.png')
    out={'meta':meta,'numpy':sr,'pytorch':tr}; save_json('house_results.json',out); return out

def main():
    allr={'comments':experiment_comments(),'diabetes':experiment_diabetes(),'house':experiment_house()}; save_json('all_results.json',allr)
    print(json.dumps(allr,indent=2))
if __name__=='__main__': main()

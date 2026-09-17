import os, re
import pandas as pd, numpy as np, matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(__file__)); DATA=os.path.join(ROOT,'data'); FIG=os.path.join(ROOT,'results','figures')
os.makedirs(FIG,exist_ok=True)
# comments
c=pd.read_csv(os.path.join(DATA,'comments.csv')); c['Title']=c['Title'].fillna(''); c['Review Text']=c['Review Text'].fillna(''); c['text']=(c['Title']+' '+c['Review Text']).str.strip(); c=c[c.text.str.len()>0]
plt.figure(figsize=(6,4)); c['Recommended IND'].value_counts().sort_index().plot(kind='bar'); plt.xticks([0,1],['Not recommend','Recommend'],rotation=0); plt.ylabel('Samples'); plt.title('Customer Comments - Class Distribution'); plt.tight_layout(); plt.savefig(os.path.join(FIG,'comments_class_distribution.png'),dpi=180); plt.close()
lengths=c['text'].str.split().str.len(); plt.figure(figsize=(6,4)); plt.hist(lengths,bins=40); plt.xlabel('Number of tokens (whitespace approximation)'); plt.ylabel('Reviews'); plt.title('Customer Comments - Review Length Distribution'); plt.tight_layout(); plt.savefig(os.path.join(FIG,'comments_length_distribution.png'),dpi=180); plt.close()
# diabetes
d=pd.read_csv(os.path.join(DATA,'diabetes.csv'))
plt.figure(figsize=(6,4)); d['diabetes'].value_counts().sort_index().plot(kind='bar'); plt.xticks([0,1],['No diabetes','Diabetes'],rotation=0); plt.ylabel('Samples'); plt.title('Diabetes - Class Distribution'); plt.tight_layout(); plt.savefig(os.path.join(FIG,'diabetes_class_distribution.png'),dpi=180); plt.close()
plt.figure(figsize=(6,4));
for lab in [0,1]: plt.hist(d.loc[d.diabetes==lab,'hbA1c_level'],bins=25,alpha=.55,label=f'class {lab}')
plt.xlabel('HbA1c level'); plt.ylabel('Samples'); plt.title('HbA1c Distribution by Diabetes Label'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG,'diabetes_hba1c.png'),dpi=180); plt.close()
# house
h=pd.read_csv(os.path.join(DATA,'house_price.csv')).dropna(subset=['price_million_vnd']); y=h.price_million_vnd.to_numpy(); lo,hi=np.quantile(y,[.01,.99]); yt=y[(y>=lo)&(y<=hi)]
plt.figure(figsize=(6,4)); plt.hist(np.log1p(yt),bins=50); plt.xlabel('log(1 + price_million_vnd)'); plt.ylabel('Listings'); plt.title('House Price - Log Target Distribution (1%-99% trimmed)'); plt.tight_layout(); plt.savefig(os.path.join(FIG,'house_log_target_distribution.png'),dpi=180); plt.close()
# summary comparison from json
import json
with open(os.path.join(ROOT,'results','metrics','all_results.json')) as f: r=json.load(f)
labels=['Comments F1','Diabetes F1','House R2']; npv=[r['comments']['numpy']['f1'],r['diabetes']['numpy']['f1'],r['house']['numpy']['r2']]; pt=[r['comments']['pytorch']['f1'],r['diabetes']['pytorch']['f1'],r['house']['pytorch']['r2']]
x=np.arange(len(labels)); w=.35
plt.figure(figsize=(7,4.5)); plt.bar(x-w/2,npv,w,label='NumPy Scratch'); plt.bar(x+w/2,pt,w,label='PyTorch'); plt.xticks(x,labels); plt.ylabel('Metric value'); plt.ylim(0,1); plt.title('Test Metrics by Implementation'); plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG,'framework_comparison.png'),dpi=180); plt.close()

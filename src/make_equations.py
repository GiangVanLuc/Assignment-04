import os, matplotlib.pyplot as plt
ROOT=os.path.dirname(os.path.dirname(__file__)); OUT=os.path.join(ROOT,'report','equations'); os.makedirs(OUT,exist_ok=True)
eqs={
'function_composition':r'$\hat{\mathbf{y}}=f_{\theta_n}\!\circ f_{\theta_{n-1}}\!\circ\cdots\circ f_{\theta_1}(\mathbf{X})$',
'conv1d':r'$Z_{b,o,i}=b_o+\sum_{c=1}^{C_{in}}\sum_{k=0}^{K-1}W_{o,c,k}\,X_{b,c,\,is+k-p}$',
'conv_out':r'$L_{out}=\left\lfloor\frac{L+2p-d(K-1)-1}{s}\right\rfloor+1$',
'relu':r'$\operatorname{ReLU}(x)=\max(0,x)$',
'bce':r'$\mathcal L_{BCE}=-\frac{1}{B}\sum_{i=1}^{B}\left[y_i\log\sigma(z_i)+(1-y_i)\log(1-\sigma(z_i))\right]$',
'bce_grad':r'$\frac{\partial\mathcal L}{\partial z_i}=\frac{\sigma(z_i)-y_i}{B},\qquad \sigma(z)=\frac{1}{1+e^{-z}}$',
'standardize':r'$x_j^{(std)}=\frac{x_j-\mu_j}{\sigma_j}$',
'mse':r'$\operatorname{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2$',
'mae':r'$\operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|$',
'rmse':r'$\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}$',
'r2':r'$R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}$',
'conv_dw':r'$\frac{\partial\mathcal L}{\partial W_{o,c,k}}=\sum_{b,i}\frac{\partial\mathcal L}{\partial Z_{b,o,i}}\,X_{b,c,\,is+k-p}$',
'logtarget':r'$t=\log(1+y),\qquad \tilde t=\frac{t-\mu_t}{\sigma_t},\qquad \hat y=\exp(\sigma_t\hat t+\mu_t)-1$'
}
for name,eq in eqs.items():
    fig=plt.figure(figsize=(9,0.7)); fig.text(.5,.5,eq,ha='center',va='center',fontsize=18); plt.axis('off'); plt.savefig(os.path.join(OUT,name+'.png'),dpi=220,bbox_inches='tight',transparent=True,pad_inches=.05); plt.close(fig)
# architecture diagram
fig,ax=plt.subplots(figsize=(10,2.2)); ax.axis('off')
labels=['Input sequence','Conv1D','ReLU','Global Max Pool','Dense','Output']
xs=[.05,.22,.39,.56,.76,.91]
for x,l in zip(xs,labels): ax.text(x,.5,l,ha='center',va='center',bbox=dict(boxstyle='round,pad=.4',fc='white',ec='black'),transform=ax.transAxes)
for a,b in zip(xs[:-1],xs[1:]): ax.annotate('',xy=(b-.055,.5),xytext=(a+.065,.5),xycoords=ax.transAxes,arrowprops=dict(arrowstyle='->'))
plt.savefig(os.path.join(OUT,'architecture.png'),dpi=200,bbox_inches='tight'); plt.close()

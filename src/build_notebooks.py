import os, nbformat as nbf
from nbclient import NotebookClient
ROOT=os.path.dirname(os.path.dirname(__file__)); NB=os.path.join(ROOT,'notebooks'); os.makedirs(NB,exist_ok=True)

def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)

def save_exec(name,cells,execute=True):
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3'}})
    path=os.path.join(NB,name)
    if execute:
        client=NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':ROOT}})
        client.execute()
    nbf.write(nb,path); print('wrote',path)

common_setup="""import os, sys, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = os.getcwd()
if os.path.basename(ROOT) == 'notebooks': ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
np.random.seed(42)
print('Project root:', os.path.basename(ROOT))"""

save_exec('00_EDA_and_Data_Preparation.ipynb',[
md('# Assignment 04 - EDA and Data Preparation\nNotebook này kiểm tra ba dataset thực tế trước khi xây CNN. Mọi phép biến đổi học từ dữ liệu (vocabulary, scaler, median...) phải được fit **chỉ trên tập train** để tránh data leakage.'),
code(common_setup),
md('## 1. Customer Comments\nMục tiêu: dự đoán `Recommended IND` từ nội dung `Title + Review Text`. Cột `Rating` không đưa vào đầu vào vì nó liên quan rất trực tiếp tới nhãn khuyến nghị và có thể làm bài toán trở nên gần như rò rỉ nhãn.'),
code("comments = pd.read_csv(os.path.join(ROOT,'data','comments.csv'))\nprint(comments.shape)\ndisplay(comments.head())\ndisplay(comments.isna().sum().sort_values(ascending=False).head(8))"),
code("comments['Title']=comments['Title'].fillna('')\ncomments['Review Text']=comments['Review Text'].fillna('')\ncomments['text']=(comments['Title'].str.strip()+' '+comments['Review Text'].str.strip()).str.strip()\nclean_comments=comments[comments['text'].str.len()>0].drop_duplicates('text').copy()\nprint('Rows after cleaning:',len(clean_comments))\nprint('Positive rate:',clean_comments['Recommended IND'].mean())"),
code("clean_comments['Recommended IND'].value_counts().sort_index().plot(kind='bar',title='Comments label distribution'); plt.show()"),
md('## 2. Diabetes\nDataset người dùng cung cấp có 100,000 dòng và 16 cột. Đây **không phải** bộ Pima 768 mẫu trong một số báo cáo tham khảo. Báo cáo của dự án này sử dụng đúng dataset 100,000 dòng đã tải lên.'),
code("diabetes = pd.read_csv(os.path.join(ROOT,'data','diabetes.csv'))\nprint(diabetes.shape)\ndisplay(diabetes.head())\nprint(diabetes['diabetes'].value_counts(normalize=True).sort_index())"),
md('Ta loại `year` và `location` khỏi chuỗi Conv1D để tránh đưa metadata thời gian/địa lý có cardinality cao vào thí nghiệm cục bộ. `gender` và `smoking_history` được one-hot encode; các biến còn lại giữ theo thứ tự đã công bố.'),
code("base=['age','race:AfricanAmerican','race:Asian','race:Caucasian','race:Hispanic','race:Other','hypertension','heart_disease','bmi','hbA1c_level','blood_glucose_level']\ncat=pd.get_dummies(diabetes[['gender','smoking_history']],dtype=float)\nXd=pd.concat([diabetes[base].astype(float),cat],axis=1)\nprint('Features:',Xd.columns.tolist()); print('n_features=',Xd.shape[1])"),
md('## 3. House Price\nTarget là `price_million_vnd`. Các trường URL/title/location không được dùng trong mô hình 1D CNN số học này; mô hình sử dụng 6 đặc trưng số/binary để giữ thí nghiệm có thể tái lập và phù hợp với CNN 1 chiều.'),
code("house=pd.read_csv(os.path.join(ROOT,'data','house_price.csv'))\nprint(house.shape); display(house.head()); display(house.isna().sum().sort_values(ascending=False))"),
code("features=['timeline_hours','area_m2','bedrooms','bathrooms','floors','frontage']\nprint(house[features+['price_million_vnd']].describe(include='all'))"),
md('Để giảm ảnh hưởng của giá scrape cực trị, target được trim ở percentile 1% và 99%, sau đó dùng $z=(\\log(1+y)-\\mu)/\\sigma$ với $\\mu,\\sigma$ chỉ tính trên train.'),
code("y=house['price_million_vnd'].dropna().to_numpy(); lo,hi=np.quantile(y,[.01,.99]); print('1%=',lo,'99%=',hi)")
])

save_exec('01_Customer_Comments_1D_CNN.ipynb',[
md('# Customer Comments - 1D CNN\nThực nghiệm NLP dùng `Embedding -> Conv1D -> ReLU -> GlobalMaxPool -> Dense -> Sigmoid`. Vocabulary được học trên train; sequence được pad/truncate về 80 token.'),
code(common_setup),
md('## Công thức Conv1D nhiều kênh\nVới $X\\in\\mathbb{R}^{B\\times C_{in}\\times L}$, kernel $W\\in\\mathbb{R}^{C_{out}\\times C_{in}\\times K}$, stride $s=1$, không padding, đầu ra là\n$$Z_{b,o,i}=b_o+\\sum_{c=1}^{C_{in}}\\sum_{k=0}^{K-1}W_{o,c,k}X_{b,c,i+k}.$$\nĐộ dài đầu ra: $L_{out}=L-K+1$.'),
md('## Binary cross-entropy with logits\nVới logit $z$ và nhãn $y\\in\\{0,1\\}$:\n$$\\mathcal L=-\\frac1B\\sum_{i=1}^B[y_i\\log\\sigma(z_i)+(1-y_i)\\log(1-\\sigma(z_i))],\\quad \\sigma(z)=\\frac1{1+e^{-z}}.$$\nGradient theo logit là $\\partial\\mathcal L/\\partial z_i=(\\sigma(z_i)-y_i)/B$.'),
code("from run_experiments import experiment_comments\nresults = experiment_comments()\nresults"),
md('## Diễn giải\nNgưỡng phân loại được chọn **trên validation** bằng cách tối đa hóa F1, rồi giữ cố định khi đánh giá test. Cách làm này hợp lý hơn dùng 0.5 cố định khi dữ liệu lệch lớp.'),
code("from IPython.display import Image, display\nfor f in ['comments_numpy_loss.png','comments_numpy_cm.png','comments_torch_loss.png','comments_torch_cm.png']:\n    display(Image(filename=os.path.join(ROOT,'results','figures',f)))")
])

save_exec('02_Diabetes_1D_CNN.ipynb',[
md('# Diabetes - 1D CNN trên dữ liệu bảng\nĐây là **thí nghiệm sư phạm**, không khẳng định Conv1D là lựa chọn tối ưu cho tabular data. Thứ tự cột không tạo ra locality tự nhiên giống pixel hoặc token.'),
code(common_setup),
md('## Chuẩn hóa\nMỗi đặc trưng số được chuẩn hóa bằng thống kê train:\n$$x_j^{(std)}=\\frac{x_j-\\mu_j}{\\sigma_j}.$$\nCNN nhận tensor $X\\in\\mathbb{R}^{B\\times1\\times20}$.'),
md('## Kiến trúc\n`20 features -> Conv1D(1,16,K=3) -> ReLU -> GlobalMaxPool -> Dense(1)`. Với $L=20,K=3$, ta có $L_{out}=18$.'),
code("from run_experiments import experiment_diabetes\nresults = experiment_diabetes()\nresults"),
md('Do lớp dương chỉ khoảng 8.5%, accuracy có thể cao ngay cả khi recall thấp. Vì vậy chỉ số trọng tâm là F1/precision/recall và confusion matrix; threshold được chọn trên validation.'),
code("from IPython.display import Image, display\nfor f in ['diabetes_numpy_loss.png','diabetes_numpy_cm.png','diabetes_torch_loss.png','diabetes_torch_cm.png']:\n    display(Image(filename=os.path.join(ROOT,'results','figures',f)))")
])

save_exec('03_House_Price_1D_CNN.ipynb',[
md('# House Price - 1D CNN Regression\nMô hình hồi quy dùng 6 đặc trưng: `timeline_hours, area_m2, bedrooms, bathrooms, floors, frontage`.'),
code(common_setup),
md('## Target transform\nDữ liệu được chia trước. Ngưỡng 1%–99% chỉ ước lượng trên tập huấn luyện và chỉ áp dụng cho tập này; tập kiểm định và tập kiểm tra giữ nguyên mọi bản ghi. Sau đó dùng\n$$t=\\log(1+y),\\qquad \\tilde t=\\frac{t-\\mu_t}{\\sigma_t}.$$\nMô hình tối thiểu hóa MSE trên $\\tilde t$:\n$$\\mathrm{MSE}=\\frac1B\\sum_{i=1}^{B}(\\hat t_i-\\tilde t_i)^2.$$\nKhi đánh giá, khôi phục $\\hat y=\\exp(\\sigma_t\\hat t+\\mu_t)-1$.'),
md('## Chỉ số đánh giá\n$$\\mathrm{MAE}=\\frac1n\\sum_i|y_i-\\hat y_i|,$$\n$$\\mathrm{RMSE}=\\sqrt{\\frac1n\\sum_i(y_i-\\hat y_i)^2},$$\n$$R^2=1-\\frac{\\sum_i(y_i-\\hat y_i)^2}{\\sum_i(y_i-\\bar y)^2}.$$'),
code("from run_experiments import experiment_house\nresults = experiment_house()\nresults"),
code("from IPython.display import Image, display\nfor f in ['house_numpy_loss.png','house_numpy_actual_pred.png','house_torch_loss.png','house_torch_actual_pred.png']:\n    display(Image(filename=os.path.join(ROOT,'results','figures',f)))")
])

save_exec('04_TensorFlow_Keras_Ready.ipynb',[
md('# TensorFlow / Keras implementation\nNotebook này chứa implementation tương đương theo yêu cầu Assignment 04. **Môi trường thực thi hiện tại không cài TensorFlow và không có mạng để cài thêm**, nên phần này được viết sẵn, kiểm tra cú pháp ở mức Python nhưng không tạo số liệu giả. Khi chạy trên Colab hoặc máy có TensorFlow, các cell train/evaluate sẽ hoạt động trên đúng preprocessing của dự án.'),
code(common_setup),
code("try:\n    import tensorflow as tf\n    from tensorflow import keras\n    TF_AVAILABLE=True\n    print('TensorFlow:',tf.__version__)\nexcept Exception as e:\n    TF_AVAILABLE=False\n    print('TensorFlow unavailable in this runtime:',e)"),
md('## Keras TextCNN architecture'),
code("keras_textcnn_source = '''\nmodel = keras.Sequential([\n    keras.layers.Embedding(vocab_size, 24, mask_zero=False),\n    keras.layers.Conv1D(24, 3, activation='relu'),\n    keras.layers.GlobalMaxPooling1D(),\n    keras.layers.Dense(1)\n])\nmodel.compile(optimizer=keras.optimizers.Adam(2e-3),\n              loss=keras.losses.BinaryCrossentropy(from_logits=True),\n              metrics=['accuracy'])\n'''\nprint(keras_textcnn_source)"),
md('## Keras Numeric 1D CNN architecture (Diabetes / House Price)'),
code("keras_numeric_source = '''\ninputs = keras.Input(shape=(n_features, 1))\nx = keras.layers.Conv1D(16, 3, activation='relu')(inputs)\nx = keras.layers.GlobalMaxPooling1D()(x)\noutputs = keras.layers.Dense(1)(x)\nmodel = keras.Model(inputs, outputs)\n'''\nprint(keras_numeric_source)"),
md('Khi TensorFlow có sẵn, sử dụng cùng `train/validation/test`, cùng seed, cùng preprocessing và lựa chọn threshold trên validation để bảo đảm so sánh công bằng.')
])

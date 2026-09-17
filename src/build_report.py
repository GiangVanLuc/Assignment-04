import os, json
from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.style import WD_STYLE_TYPE

ROOT=os.path.dirname(os.path.dirname(__file__)); RES=os.path.join(ROOT,'results'); FIG=os.path.join(RES,'figures'); EQ=os.path.join(ROOT,'report','equations')
with open(os.path.join(RES,'metrics','all_results.json'),encoding='utf8') as f: R=json.load(f)

doc=Document(); sec=doc.sections[0]; sec.top_margin=Cm(2.0); sec.bottom_margin=Cm(2.0); sec.left_margin=Cm(2.7); sec.right_margin=Cm(2.2)
styles=doc.styles
styles['Normal'].font.name='Times New Roman'; styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); styles['Normal'].font.size=Pt(12)
styles['Normal'].paragraph_format.line_spacing=1.25; styles['Normal'].paragraph_format.space_after=Pt(6)
for s,size in [('Title',20),('Heading 1',16),('Heading 2',14),('Heading 3',12)]:
    styles[s].font.name='Times New Roman'; styles[s]._element.rPr.rFonts.set(qn('w:eastAsia'),'Times New Roman'); styles[s].font.size=Pt(size); styles[s].font.bold=True
# code style
if 'Code' not in styles:
    st=styles.add_style('Code',WD_STYLE_TYPE.PARAGRAPH); st.font.name='Consolas'; st._element.rPr.rFonts.set(qn('w:eastAsia'),'Consolas'); st.font.size=Pt(9); st.paragraph_format.space_after=Pt(3)

def page_num(paragraph):
    run=paragraph.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'PAGE'); run._r.append(fld)
for section in doc.sections:
    p=section.footer.paragraphs[0]; p.alignment=WD_ALIGN_PARAGRAPH.CENTER; page_num(p)

def add_title(t):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(t); r.bold=True; r.font.name='Times New Roman'; r.font.size=Pt(18)
def add_p(text,bold_prefix=None):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix and text.startswith(bold_prefix):
        p.add_run(bold_prefix).bold=True; p.add_run(text[len(bold_prefix):])
    else: p.add_run(text)
    return p
def add_eq(name,caption=None,width=6.5):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(os.path.join(EQ,name+'.png'),width=Inches(width))
    if caption:
        c=doc.add_paragraph(caption); c.alignment=WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic=True

def add_fig(fname,caption,width=6.2):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(os.path.join(FIG,fname),width=Inches(width))
    c=doc.add_paragraph(caption); c.alignment=WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic=True

def add_table(headers,rows,widths=None):
    table=doc.add_table(rows=1,cols=len(headers)); table.alignment=WD_TABLE_ALIGNMENT.CENTER; table.style='Table Grid'
    for j,h in enumerate(headers):
        cell=table.rows[0].cells[j]; cell.text=str(h); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for r in cell.paragraphs[0].runs: r.bold=True
    for row in rows:
        cells=table.add_row().cells
        for j,v in enumerate(row): cells[j].text=str(v); cells[j].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    return table

def codeblock(text):
    for line in text.strip('\n').split('\n'):
        p=doc.add_paragraph(style='Code'); p.paragraph_format.left_indent=Cm(.5); p.add_run(line)

def chapter(title):
    doc.add_page_break(); doc.add_heading(title,level=1)

# Cover
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run('HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG\nKHOA CÔNG NGHỆ THÔNG TIN 1'); r.bold=True; r.font.size=Pt(14)
doc.add_paragraph('\n')
add_title('HỌC PHẦN: PHÁT TRIỂN CÁC HỆ THỐNG THÔNG MINH')
doc.add_paragraph('\n')
add_title('ASSIGNMENT 04')
add_title('CONVOLUTIONAL NEURAL NETWORKS')
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('Từ toán học hợp thành hàm đến NumPy From Scratch và PyTorch\nThực nghiệm trên Customer Comments, Diabetes và House Price'); r.font.size=Pt(14)
doc.add_paragraph('\n\n')
for line in ['Họ và tên sinh viên: ........................................................','Mã sinh viên: ....................................................................','Lớp: .....................................................................................','Giảng viên hướng dẫn: PGS.TS. Trần Đình Quế']:
    p=doc.add_paragraph(line); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('\n')
p=doc.add_paragraph('Hà Nội - 2026'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER

# Abstract
doc.add_page_break(); doc.add_heading('TÓM TẮT',level=1)
add_p('Báo cáo trình bày quá trình xây dựng và kiểm chứng mạng nơ-ron tích chập một chiều (1D CNN) trên ba miền dữ liệu khác nhau: văn bản đánh giá thương mại điện tử, dữ liệu y tế dự đoán tiểu đường và dữ liệu bất động sản dự đoán giá nhà. Trọng tâm của Assignment 04 là xem Deep Learning như sự hợp thành của các hàm có tham số, từ đó hiện thực hóa trực tiếp các phép toán Conv1D, ReLU, Global Max Pooling, Dense, hàm mất mát và lan truyền ngược bằng NumPy trước khi đối chiếu với PyTorch.')
add_p('Toàn bộ số liệu trong báo cáo được tạo từ ba dataset người dùng cung cấp và từ code trong project đi kèm. Customer Comments có 23.486 dòng thô, sau làm sạch còn 22.637 review; thí nghiệm dùng một split cố định 12.000/2.000/2.000. Dataset Diabetes có 100.000 dòng; do mục tiêu vừa minh họa NumPy from scratch vừa bảo đảm thời gian tái lập, nghiên cứu lấy mẫu phân tầng 50.000 dòng và chia 40.000/5.000/5.000. Dataset House Price có 66.912 dòng; sau bỏ target thiếu và kiểm soát ngoại lai, thí nghiệm dùng 30.000 mẫu chia 24.000/3.000/3.000.')
add_p('Kết quả test cho thấy mô hình TextCNN NumPy đạt F1 = %.4f và PyTorch đạt F1 = %.4f. Trên Diabetes lệch lớp, threshold được chọn trên validation; NumPy đạt F1 = %.4f, PyTorch đạt F1 = %.4f. Trên House Price, NumPy đạt R² = %.4f và PyTorch đạt R² = %.4f. Kết quả House Price còn thấp, phản ánh giới hạn của việc ép dữ liệu bảng thành chuỗi cục bộ và việc chỉ dùng sáu đặc trưng số. Điều này được xem là một kết quả thực nghiệm có ý nghĩa thay vì che giấu bằng việc tối ưu quá mức mô hình.'%(R['comments']['numpy']['f1'],R['comments']['pytorch']['f1'],R['diabetes']['numpy']['f1'],R['diabetes']['pytorch']['f1'],R['house']['numpy']['r2'],R['house']['pytorch']['r2']))
add_p('Ghi chú về TensorFlow/Keras: project có notebook và kiến trúc Keras tương đương, tuy nhiên môi trường thực thi hiện tại không cài TensorFlow và không có kết nối mạng để cài bổ sung. Vì vậy báo cáo không tạo hoặc suy diễn số liệu TensorFlow giả. Các kết quả định lượng trong báo cáo chỉ bao gồm những framework đã được chạy thực tế: NumPy và PyTorch.')

# TOC
doc.add_page_break(); doc.add_heading('MỤC LỤC NỘI DUNG',level=1)
for x in ['Chương 1. Mục tiêu, dữ liệu và thiết kế nghiên cứu','Chương 2. Cơ sở toán học của CNN và hợp thành hàm','Chương 3. Hiện thực hóa CNN thuần NumPy','Chương 4. Thực nghiệm Customer Comments','Chương 5. Thực nghiệm Diabetes','Chương 6. Thực nghiệm House Price','Chương 7. So sánh NumPy và PyTorch','Chương 8. TensorFlow/Keras và khả năng tái lập','Chương 9. Kết luận, hạn chế và hướng phát triển','Phụ lục A. Cấu trúc notebook và cell','Tài liệu tham khảo']:
    doc.add_paragraph(x,style='List Bullet')

chapter('CHƯƠNG 1. MỤC TIÊU, DỮ LIỆU VÀ THIẾT KẾ NGHIÊN CỨU')
doc.add_heading('1.1. Mục tiêu của Assignment 04',level=2)
add_p('Exercise 04 trong slide học phần đặt mục tiêu Build - Run - Evaluate - Compare CNNs. Tư tưởng phương pháp luận là đi từ Mathematics → NumPy → PyTorch → TensorFlow/Keras: trước tiên hiểu phép biến đổi toán học, sau đó tự hiện thực để quan sát cơ chế, cuối cùng dùng framework nhằm tập trung vào thiết kế mô hình. Báo cáo này bám theo mục tiêu đó, nhưng chỉ báo cáo số liệu cho các implementation đã chạy thực sự.')
doc.add_heading('1.2. Các câu hỏi nghiên cứu',level=2)
for q in ['CNN có thể được diễn giải nhất quán như hợp thành các hàm có tham số hay không?','Kết quả NumPy from scratch có cùng xu hướng với PyTorch khi dùng cùng dữ liệu và kiến trúc cơ sở hay không?','Conv1D phù hợp tự nhiên với văn bản đến mức nào so với dữ liệu bảng?','Trên dữ liệu lệch lớp, threshold 0.5 có phải lựa chọn phù hợp hay nên chọn threshold trên validation?','Giới hạn của CNN cục bộ khi hồi quy giá nhà với số đặc trưng ít là gì?']:
    doc.add_paragraph(q,style='List Bullet')
doc.add_heading('1.3. Dataset Customer Comments',level=2)
add_p('File `Womens Clothing E-Commerce Reviews.csv` gồm 23.486 dòng và 11 cột. Hai trường văn bản `Title` và `Review Text` được ghép thành chuỗi đầu vào; nhãn là `Recommended IND` (0/1). `Title` thiếu 3.810 giá trị và `Review Text` thiếu 845 giá trị. Sau khi điền chuỗi rỗng, loại review rỗng và loại trùng theo trường text ghép, còn 22.637 review.')
add_fig('comments_class_distribution.png','Hình 1.1. Phân bố nhãn Customer Comments trong dữ liệu đã đọc.',5.8)
add_fig('comments_length_distribution.png','Hình 1.2. Phân bố độ dài review theo số token xấp xỉ.',5.8)
doc.add_heading('1.4. Dataset Diabetes',level=2)
add_p('Dataset `diabetes.csv` người dùng cung cấp có 100.000 dòng, 16 cột và khác với bộ Pima 768 mẫu xuất hiện trong một số báo cáo tham khảo. Target `diabetes` có tỷ lệ lớp dương khoảng 8,5%, vì vậy đây là bài toán lệch lớp rõ rệt. Các feature dùng trong thí nghiệm gồm age, 5 biến race one-hot, hypertension, heart_disease, bmi, hbA1c_level, blood_glucose_level, gender one-hot và smoking_history one-hot; `year` và `location` không đưa vào mô hình cơ sở.')
add_fig('diabetes_class_distribution.png','Hình 1.3. Phân bố nhãn Diabetes cho thấy mất cân bằng lớp.',5.5)
add_fig('diabetes_hba1c.png','Hình 1.4. Phân bố HbA1c theo nhãn Diabetes.',5.8)
doc.add_heading('1.5. Dataset House Price',level=2)
add_p('Dataset `house_price.csv` có 66.912 dòng, 11 cột. Target là `price_million_vnd`. Các feature số/binary sử dụng gồm timeline_hours, area_m2, bedrooms, bathrooms, floors và frontage. Dữ liệu chứa missing values đáng kể ở area_m2, bedrooms, bathrooms, floors và target. Median imputation cho feature được học trên train; các dòng thiếu target bị loại.')
add_p('Giá nhà scrape có đuôi phân phối rất dài. Để giảm ảnh hưởng của lỗi/ngoại lệ cực trị đến MSE, target được giữ trong khoảng percentile 1%-99% trước khi lấy mẫu 30.000 dòng. Việc trim này là một quyết định thực nghiệm được ghi rõ, không phải thao tác ẩn.')
add_fig('house_log_target_distribution.png','Hình 1.5. Phân bố log(1 + giá nhà) sau khi trim target 1%-99%.',5.8)
doc.add_heading('1.6. Nguyên tắc chia dữ liệu và chống rò rỉ',level=2)
add_p('Mọi phép biến đổi có tham số đều chỉ được fit trên train. Với văn bản, vocabulary 5.000 token chỉ được xây từ train. Với dữ liệu số, mean/standard deviation của StandardScaler và median để điền missing chỉ được tính từ train. Validation được dùng để chọn threshold hoặc theo dõi loss; test chỉ dùng cho đánh giá cuối cùng.')
add_table(['Dataset','Train','Validation','Test','Chỉ số chính'],[
['Comments','12.000','2.000','2.000','F1, Precision, Recall, Accuracy'],['Diabetes','40.000','5.000','5.000','F1, Precision, Recall, Accuracy'],['House Price','24.000','3.000','3.000','MAE, RMSE, R²']])

chapter('CHƯƠNG 2. CƠ SỞ TOÁN HỌC CỦA CNN VÀ HỢP THÀNH HÀM')
doc.add_heading('2.1. Deep Learning như hợp thành hàm',level=2)
add_p('Một tầng mạng nơ-ron được xem là một hàm có tham số. Mạng sâu là phép hợp thành nhiều hàm. Cách nhìn này giúp tách bản chất toán học khỏi framework: PyTorch hay TensorFlow chỉ thay đổi cách hiện thực, không thay đổi ánh xạ mà mô hình biểu diễn.')
add_eq('function_composition')
add_p('Trong đó θ₁,…,θₙ là các tập tham số học được. Với CNN, một block có thể viết dưới dạng f(X)=Pool(ReLU(Conv(X;W,b))).')
doc.add_heading('2.2. Phép tích chập một chiều nhiều kênh',level=2)
add_p('Quy ước tensor của bản NumPy/PyTorch là channels-first: X ∈ tensor ba chiều B×C_in×L. Kernel W ∈ tensor C_out×C_in×K, bias b ∈ R^(C_out). Với stride s, padding p và dilation d, giá trị tại batch b, filter o, vị trí i là:')
add_eq('conv1d',width=7.0)
add_p('Chỉ số ngoài miền input được hiểu là padding. Trong project hiện tại, các mô hình cơ sở dùng stride 1, dilation 1 và valid convolution (p=0).')
add_eq('conv_out')
add_p('Hai thuộc tính quan trọng là local connectivity và weight sharing. Kernel chỉ nhìn một cửa sổ cục bộ K phần tử, đồng thời cùng W được tái sử dụng trên mọi vị trí. Với văn bản, điều này tương ứng việc học các n-gram cục bộ. Với dữ liệu bảng, giả định cục bộ yếu hơn vì thứ tự cột thường là quy ước chứ không phải topology tự nhiên.')
doc.add_heading('2.3. Hàm kích hoạt ReLU',level=2)
add_eq('relu',width=3.4)
add_p('ReLU đưa phi tuyến vào mạng. Nếu chỉ hợp thành các phép biến đổi affine thì toàn bộ mạng vẫn là một phép biến đổi affine; vì vậy độ sâu sẽ không tạo thêm năng lực biểu diễn phi tuyến.')
doc.add_heading('2.4. Global Max Pooling',level=2)
add_p('Sau Conv1D và ReLU, Global Max Pooling lấy giá trị lớn nhất theo chiều dài cho từng channel: p_{b,c}=max_i H_{b,c,i}. Trong TextCNN, thao tác này trả lời câu hỏi: filter c có phát hiện pattern của nó ở bất kỳ vị trí nào trong câu hay không. Khi backpropagation, gradient chỉ truyền về vị trí argmax của channel.')
doc.add_heading('2.5. Dense layer và đầu ra',level=2)
add_p('Với batch vector đặc trưng h có kích thước B×d, tầng Dense thực hiện phép biến đổi affine z = hW + b. Bài toán classification nhị phân giữ z dưới dạng logits và dùng sigmoid khi cần xác suất. Bài toán regression xuất trực tiếp một số thực đã chuẩn hóa.')
doc.add_heading('2.6. Binary Cross-Entropy và gradient',level=2)
add_eq('bce',width=7.0); add_eq('bce_grad',width=6.0)
add_p('Việc dùng BCE trực tiếp trên logits có thể được cài đặt ổn định số bằng biểu thức max(z,0) - zy + log(1+exp(-|z|)), tránh overflow khi |z| lớn.')
doc.add_heading('2.7. Backpropagation qua Conv1D',level=2)
add_p('Giả sử G = ∂L/∂Z là gradient từ tầng sau. Gradient của kernel là tổng đóng góp của mọi batch và mọi cửa sổ sử dụng kernel đó:')
add_eq('conv_dw',width=7.0)
add_p('Gradient theo bias bằng tổng gradient đầu ra trên toàn bộ batch và vị trí. Gradient theo input được cộng dồn từ tất cả cửa sổ chồng lấn có chứa phần tử tương ứng. Notebook `05_NumPy_CNN_From_Scratch_Detailed.ipynb` kiểm tra một phần gradient bằng finite differences; sai số tuyệt đối phải nhỏ hơn 10⁻².')
doc.add_heading('2.8. Adam và khởi tạo He',level=2)
add_p('Kernel Conv1D được khởi tạo theo He Normal với độ lệch chuẩn sqrt(2/fan_in), phù hợp khi dùng ReLU. Bộ tối ưu Adam duy trì moment bậc nhất và bậc hai của gradient. Project dùng learning rate 2×10⁻³ cho các thí nghiệm chính nhằm hội tụ nhanh trong số epoch nhỏ.')
add_fig(os.path.relpath(os.path.join(EQ,'architecture.png'),FIG) if False else 'framework_comparison.png','',1) if False else None
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(os.path.join(EQ,'architecture.png'),width=Inches(6.8)); c=doc.add_paragraph('Hình 2.1. Kiến trúc 1D CNN cơ sở dùng xuyên suốt báo cáo.'); c.alignment=WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic=True

chapter('CHƯƠNG 3. HIỆN THỰC HÓA CNN THUẦN NUMPY')
doc.add_heading('3.1. Mục tiêu',level=2)
add_p('Bản NumPy không dùng autograd. Các lớp Conv1D, ReLU, GlobalMaxPool1D, Dense và Embedding tự lưu trạng thái forward cần thiết và tự tính gradient trong backward. Mục tiêu là quan sát rõ luồng tensor, chia sẻ trọng số, vị trí argmax và gradient của từng tham số.')
doc.add_heading('3.2. Conv1D vector hóa',level=2)
add_p('Thay vì vòng lặp Python qua từng cửa sổ, code sử dụng `numpy.lib.stride_tricks.sliding_window_view` để tạo tensor cửa sổ có shape B×C_in×L_out×K rồi dùng `einsum` thực hiện tích tensor. Cách này vẫn đúng công thức nhưng nhanh hơn đáng kể.')
codeblock("windows = sliding_window_view(x, kernel_size, axis=2)\ny = np.einsum('bclk,ock->bol', windows, W) + b[None, :, None]")
doc.add_heading('3.3. Backward Conv1D',level=2)
codeblock("dW = np.einsum('bol,bclk->ock', dZ, windows)\ndb = dZ.sum(axis=(0, 2))\nfor k in range(K):\n    dX[:, :, k:k+Lout] += np.einsum('bol,oc->bcl', dZ, W[:, :, k])")
add_p('Đoạn code phản ánh trực tiếp ba công thức gradient ở Chương 2. Mỗi offset k của kernel đóng góp gradient vào một đoạn dịch tương ứng của dX.')
doc.add_heading('3.4. TextCNN NumPy',level=2)
add_p('TextCNN gồm Embedding(5000,24) → Conv1D(24,24,K=3) → ReLU → GlobalMaxPool → Dense(24,1). Embedding là tham số học được. Gradient embedding được cộng dồn bằng np.add.at theo chỉ số token; vector PAD có index 0 được cố định gradient bằng 0.')
doc.add_heading('3.5. Numeric CNN NumPy',level=2)
add_p('Diabetes và House Price được đưa về tensor B×1×L. Model gồm Conv1D(1,C,K=3) → ReLU → GlobalMaxPool → Dense(C,1), với C=16 cho Diabetes và C=20 cho House Price. Đây là kiến trúc nhỏ có chủ đích để so sánh cơ chế, không nhằm đạt state-of-the-art.')
doc.add_heading('3.6. Kiểm tra tính đúng',level=2)
add_p('Notebook From Scratch chạy các assert trên ví dụ thủ công X=[2,1,3,4,2], W=[1,-1,1], tạo output [4,2,1]. Sau đó finite-difference check thay đổi một phần tử W một lượng ε=10^-3 và đối chiếu gradient số với gradient giải tích. Việc kiểm tra này quan trọng hơn việc chỉ nhìn loss giảm, vì một implementation backward sai đôi khi vẫn có thể tạo loss dao động khó phát hiện.')

chapter('CHƯƠNG 4. THỰC NGHIỆM CUSTOMER COMMENTS')
doc.add_heading('4.1. Tiền xử lý văn bản',level=2)
add_p('Title và Review Text được điền chuỗi rỗng nếu thiếu, ghép lại, bỏ mẫu không còn text và drop duplicate theo text. Vocabulary gồm 5.000 token: index 0 là PAD, index 1 là OOV, các token còn lại được chọn theo tần suất trên train. Mỗi review được truncate/pad về 80 token. `Rating` không được dùng làm feature để hạn chế shortcut gần với nhãn khuyến nghị.')
doc.add_heading('4.2. Cấu hình huấn luyện',level=2)
add_table(['Thành phần','NumPy','PyTorch'],[['Embedding','5000×24','5000×24'],['Conv1D','24 filters, K=3','24 filters, K=3'],['Pooling','Global Max','Global Max'],['Optimizer','Adam, lr=0.002','Adam, lr=0.002'],['Epoch','3','3'],['Batch size','128','128']])
doc.add_heading('4.3. Lựa chọn threshold',level=2)
add_p(f"Do lớp Recommend chiếm khoảng 81,9% train, threshold 0,5 không nhất thiết tối ưu F1. Nghiên cứu quét threshold từ 0,1 đến 0,9 trên validation với bước 0,01, chọn threshold đạt F1 validation cao nhất, sau đó khóa threshold để đánh giá test. NumPy chọn {R['comments']['numpy']['threshold']:.2f}; PyTorch chọn {R['comments']['pytorch']['threshold']:.2f}.")
doc.add_heading('4.4. Kết quả',level=2)
add_table(['Implementation','Accuracy','Precision','Recall','F1','Time (s)'],[[ 'NumPy',f"{R['comments']['numpy']['accuracy']:.4f}",f"{R['comments']['numpy']['precision']:.4f}",f"{R['comments']['numpy']['recall']:.4f}",f"{R['comments']['numpy']['f1']:.4f}",f"{R['comments']['numpy']['train_seconds']:.2f}"],[ 'PyTorch',f"{R['comments']['pytorch']['accuracy']:.4f}",f"{R['comments']['pytorch']['precision']:.4f}",f"{R['comments']['pytorch']['recall']:.4f}",f"{R['comments']['pytorch']['f1']:.4f}",f"{R['comments']['pytorch']['train_seconds']:.2f}"]])
add_fig('comments_numpy_loss.png','Hình 4.1. BCE loss theo epoch - TextCNN NumPy.',5.8)
add_fig('comments_numpy_cm.png','Hình 4.2. Confusion matrix test - TextCNN NumPy.',5.0)
add_fig('comments_torch_loss.png','Hình 4.3. BCE loss theo epoch - TextCNN PyTorch.',5.8)
add_fig('comments_torch_cm.png','Hình 4.4. Confusion matrix test - TextCNN PyTorch.',5.0)
doc.add_heading('4.5. Nhận xét',level=2)
add_p('Cả hai model đều khai thác được pattern token cục bộ. NumPy đạt F1 cao hơn trong lần chạy này (%.4f so với %.4f), nhưng PyTorch có thời gian train ngắn hơn. Không nên diễn giải chênh lệch nhỏ này thành ưu thế bản chất của framework vì initialization, implementation chi tiết và threshold validation đều ảnh hưởng kết quả.'%(R['comments']['numpy']['f1'],R['comments']['pytorch']['f1']))
add_p('Confusion matrix cho thấy recall lớp Recommend cao, phù hợp với tỷ lệ dương lớn. Sai số chính nằm ở việc một số review không khuyến nghị bị dự đoán thành khuyến nghị. Nếu mục tiêu nghiệp vụ coi false positive nghiêm trọng, threshold nên được chọn theo cost thay vì tối đa F1.')

chapter('CHƯƠNG 5. THỰC NGHIỆM DIABETES')
doc.add_heading('5.1. Cảnh báo phương pháp luận',level=2)
add_p('Diabetes là tabular data. Việc đặt feature cạnh nhau trong vector không tạo ra quan hệ không gian như pixel hoặc quan hệ thứ tự tự nhiên như token. Vì vậy Conv1D ở đây là một thí nghiệm giảng dạy để kiểm tra tính tổng quát của cùng khung hàm, không phải khẳng định CNN là lựa chọn tốt nhất cho dữ liệu bảng.')
doc.add_heading('5.2. Tiền xử lý',level=2)
add_p('Các biến categorical gender và smoking_history được one-hot encode. 20 feature đầu vào được StandardScaler bằng thống kê train:')
add_eq('standardize',width=4.2)
add_p('Dataset được lấy mẫu phân tầng 50.000 dòng từ 100.000 dòng gốc, sau đó chia 40.000/5.000/5.000. Tỷ lệ diabetes=1 trong train là %.3f.'%R['diabetes']['meta']['positive_rate_train'])
doc.add_heading('5.3. Kiến trúc và threshold',level=2)
add_p('Kiến trúc: 20 → Conv1D(16,K=3) → ReLU → GlobalMaxPool → Dense(1). NumPy và PyTorch đều train 4 epoch, batch 128, Adam lr=0,002. Threshold được chọn bằng F1 validation. NumPy chọn %.2f, PyTorch chọn %.2f.'%(R['diabetes']['numpy']['threshold'],R['diabetes']['pytorch']['threshold']))
doc.add_heading('5.4. Kết quả',level=2)
add_table(['Implementation','Accuracy','Precision','Recall','F1','Time (s)'],[[ 'NumPy',f"{R['diabetes']['numpy']['accuracy']:.4f}",f"{R['diabetes']['numpy']['precision']:.4f}",f"{R['diabetes']['numpy']['recall']:.4f}",f"{R['diabetes']['numpy']['f1']:.4f}",f"{R['diabetes']['numpy']['train_seconds']:.2f}"],[ 'PyTorch',f"{R['diabetes']['pytorch']['accuracy']:.4f}",f"{R['diabetes']['pytorch']['precision']:.4f}",f"{R['diabetes']['pytorch']['recall']:.4f}",f"{R['diabetes']['pytorch']['f1']:.4f}",f"{R['diabetes']['pytorch']['train_seconds']:.2f}"]])
add_fig('diabetes_numpy_loss.png','Hình 5.1. BCE loss - Diabetes NumPy.',5.8); add_fig('diabetes_numpy_cm.png','Hình 5.2. Confusion matrix - Diabetes NumPy.',5.0)
add_fig('diabetes_torch_loss.png','Hình 5.3. BCE loss - Diabetes PyTorch.',5.8); add_fig('diabetes_torch_cm.png','Hình 5.4. Confusion matrix - Diabetes PyTorch.',5.0)
doc.add_heading('5.5. Phân tích',level=2)
add_p('Nếu chỉ nhìn accuracy khoảng 0,92, model có vẻ rất tốt; tuy nhiên đây là kết luận sai lệch vì 91,5% mẫu thuộc lớp âm. F1 chỉ khoảng 0,56 và recall lớp dương khoảng 0,59-0,61 mới phản ánh đúng khó khăn của bài toán. Đây là lý do báo cáo không dùng accuracy làm metric duy nhất.')
add_p('Threshold thấp hơn 0,5 làm recall tăng mạnh, đổi lại precision giảm. Việc chọn threshold trên validation ngăn việc “nhìn test rồi chỉnh ngưỡng”, tránh leakage trong đánh giá.')

chapter('CHƯƠNG 6. THỰC NGHIỆM HOUSE PRICE')
doc.add_heading('6.1. Tiền xử lý target và feature',level=2)
add_p(f"Sau khi bỏ target thiếu, còn 64.809 dòng. Target được trim trong khoảng percentile 1%-99%: {R['house']['meta']['target_trim_quantiles'][0]:.2f} đến {R['house']['meta']['target_trim_quantiles'][1]:.2f} triệu VND. Sáu feature được median-impute từ train và StandardScaler. Để giảm độ lệch phải của target, mô hình học standardized log-target:")
add_eq('logtarget',width=6.6)
doc.add_heading('6.2. Hàm mất mát và metric',level=2)
add_eq('mse',width=4.2); add_eq('mae',width=4.5); add_eq('rmse',width=5.0); add_eq('r2',width=5.2)
add_p('MSE được tối ưu trên target log chuẩn hóa. MAE, RMSE và R² được báo cáo sau khi inverse transform trở lại đơn vị triệu VND.')
doc.add_heading('6.3. Kết quả',level=2)
add_table(['Implementation','MAE (triệu VND)','RMSE (triệu VND)','R²','Time (s)'],[[ 'NumPy',f"{R['house']['numpy']['mae_million_vnd']:.2f}",f"{R['house']['numpy']['rmse_million_vnd']:.2f}",f"{R['house']['numpy']['r2']:.4f}",f"{R['house']['numpy']['train_seconds']:.2f}"],[ 'PyTorch',f"{R['house']['pytorch']['mae_million_vnd']:.2f}",f"{R['house']['pytorch']['rmse_million_vnd']:.2f}",f"{R['house']['pytorch']['r2']:.4f}",f"{R['house']['pytorch']['train_seconds']:.2f}"]])
add_fig('house_numpy_loss.png','Hình 6.1. MSE log-target - House Price NumPy.',5.8); add_fig('house_numpy_actual_pred.png','Hình 6.2. Giá thực tế và dự đoán - NumPy.',5.2)
add_fig('house_torch_loss.png','Hình 6.3. MSE log-target - House Price PyTorch.',5.8); add_fig('house_torch_actual_pred.png','Hình 6.4. Giá thực tế và dự đoán - PyTorch.',5.2)
doc.add_heading('6.4. Phân tích giới hạn',level=2)
add_p('R² chỉ khoảng 0,13-0,14, cho thấy mô hình giải thích được một phần nhỏ phương sai giá. Đây không phải lỗi code: loss giảm ổn định nhưng feature đầu vào rất hạn chế và dữ liệu bất động sản phụ thuộc mạnh vào vị trí, pháp lý, chất lượng nhà, mặt đường/ngõ, nội dung tiêu đề và nhiều yếu tố không được mã hóa. `location` và `title` bị loại trong mô hình cơ sở để giữ thí nghiệm Conv1D số học đơn giản, vì vậy thông tin dự báo quan trọng bị mất.')
add_p('Ngoài ra, thứ tự sáu cột không có locality tự nhiên. Một mô hình cây gradient boosting, CatBoost hoặc MLP với encoding vị trí có thể là baseline phù hợp hơn. Assignment này quan tâm việc áp dụng cùng ý tưởng CNN trên nhiều miền dữ liệu, nên kết quả thấp là bằng chứng quan trọng về giới hạn inductive bias thay vì lý do để loại bỏ thí nghiệm.')

chapter('CHƯƠNG 7. SO SÁNH NUMPY VÀ PYTORCH')
add_fig('framework_comparison.png','Hình 7.1. So sánh metric test của NumPy from scratch và PyTorch.',6.3)
doc.add_heading('7.1. Tổng hợp kết quả',level=2)
add_table(['Dataset','Metric','NumPy','PyTorch'],[['Comments','F1',f"{R['comments']['numpy']['f1']:.4f}",f"{R['comments']['pytorch']['f1']:.4f}"],['Diabetes','F1',f"{R['diabetes']['numpy']['f1']:.4f}",f"{R['diabetes']['pytorch']['f1']:.4f}"],['House Price','R²',f"{R['house']['numpy']['r2']:.4f}",f"{R['house']['pytorch']['r2']:.4f}"]])
doc.add_heading('7.2. Ý nghĩa học thuật của NumPy',level=2)
add_p('Ưu điểm lớn nhất của NumPy from scratch không phải tốc độ mà là tính minh bạch. Người học nhìn thấy windows, shape tensor, dW, db, dX, argmax pooling và cập nhật Adam. Điều này biến CNN từ “black box” thành chuỗi phép toán có thể kiểm chứng.')
doc.add_heading('7.3. Ý nghĩa kỹ thuật của PyTorch',level=2)
add_p('PyTorch sử dụng autograd và các kernel tối ưu, do đó code mô hình ngắn hơn và dễ mở rộng. Trong thực nghiệm Comments, PyTorch nhanh hơn NumPy; ở Diabetes và House, thời gian gần nhau do model nhỏ và overhead framework. Không có một framework luôn nhanh hơn trong mọi regime.')
doc.add_heading('7.4. Vì sao không nên xếp hạng framework từ ba thí nghiệm',level=2)
add_p('Các khác biệt metric ở đây nằm trong bối cảnh kiến trúc nhỏ, seed đơn và lịch train ngắn. Kết quả không đủ để kết luận NumPy tốt hơn PyTorch hoặc ngược lại. Mục tiêu phù hợp hơn là xác nhận hai implementation tạo hành vi học hợp lý, loss giảm và metric cùng bậc, từ đó củng cố tính đúng của công thức.')

chapter('CHƯƠNG 8. TENSORFLOW/KERAS VÀ KHẢ NĂNG TÁI LẬP')
doc.add_heading('8.1. Kiến trúc Keras tương đương',level=2)
add_p('Project cung cấp notebook `04_TensorFlow_Keras_Ready.ipynb`. TextCNN Keras dùng Embedding → Conv1D → GlobalMaxPooling1D → Dense(1). Numeric CNN dùng Input(n_features,1) → Conv1D → GlobalMaxPooling1D → Dense(1). Loss classification là BinaryCrossentropy(from_logits=True); House Price dùng MSE.')
codeblock("model = keras.Sequential([\n    keras.layers.Embedding(vocab_size, 24),\n    keras.layers.Conv1D(24, 3, activation='relu'),\n    keras.layers.GlobalMaxPooling1D(),\n    keras.layers.Dense(1)\n])")
doc.add_heading('8.2. Giới hạn môi trường thực thi',level=2)
add_p('Runtime tạo báo cáo không có package TensorFlow. Nỗ lực cài `tensorflow-cpu` không thành công vì runtime không có kết nối mạng tới package index. Theo nguyên tắc trung thực thực nghiệm, báo cáo không sao chép số TensorFlow từ bài của người khác và không tạo số liệu giả. Notebook Keras đã được chạy phần kiểm tra môi trường và in rõ trạng thái TensorFlow unavailable.')
doc.add_heading('8.3. Cách chạy hoàn chỉnh trên Colab/máy cá nhân',level=2)
for s in ['Cài `tensorflow` hoặc dùng Google Colab có TensorFlow sẵn.','Chạy notebook 00 để kiểm tra dữ liệu.','Chạy notebook 04; dùng chính split/seed/preprocessing đã lưu thay vì tạo split mới.','Lưu history, confusion matrix và metric vào `results/` rồi bổ sung cột TensorFlow vào bảng benchmark.']:
    doc.add_paragraph(s,style='List Number')

chapter('CHƯƠNG 9. KẾT LUẬN, HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN')
doc.add_heading('9.1. Kết quả đạt được',level=2)
for s in ['Đã xây dựng Conv1D forward/backward, ReLU, Global Max Pool, Dense, Embedding, BCE/MSE và Adam bằng NumPy.','Đã kiểm tra Conv1D bằng ví dụ thủ công và finite differences.','Đã chạy ba dataset thật do người dùng cung cấp với NumPy và PyTorch.','Đã tạo loss curve, confusion matrix, actual-vs-predicted plots và bảng metric từ code.','Đã áp dụng nguyên tắc train/validation/test và fit preprocessing chỉ trên train.','Đã xử lý class imbalance bằng lựa chọn threshold trên validation thay vì điều chỉnh theo test.']:
    doc.add_paragraph(s,style='List Bullet')
doc.add_heading('9.2. Hạn chế',level=2)
for s in ['Chưa có kết quả TensorFlow do hạn chế package/runtime; code Keras đã chuẩn bị nhưng không bịa số liệu.','Chỉ sử dụng một seed; chưa báo cáo mean ± std qua nhiều lần chạy.','CNN trên tabular phụ thuộc thứ tự feature tùy ý; chưa làm permutation study.','House Price bỏ thông tin location/title nên R² thấp; chưa so sánh với CatBoost/XGBoost/MLP baseline.','Comments dùng tokenizer đơn giản bằng regex, chưa dùng subword tokenizer hoặc pretrained embedding.','Số epoch được giữ nhỏ để toàn bộ pipeline tái lập nhanh trên CPU.']:
    doc.add_paragraph(s,style='List Bullet')
doc.add_heading('9.3. Hướng phát triển',level=2)
for s in ['Chạy TensorFlow/Keras trên Colab và bổ sung benchmark ba khung.','Lặp 5 seed, báo cáo mean ± std và confidence interval.','Thử nhiều kernel size song song (3,4,5) cho TextCNN.','Làm permutation study cho thứ tự feature Diabetes để định lượng độ nhạy locality giả.','House Price: encode location, khai thác title bằng text encoder và đối chiếu với gradient boosting.','Thử class-weight/focal loss hoặc PR-AUC cho Diabetes.']:
    doc.add_paragraph(s,style='List Bullet')

chapter('PHỤ LỤC A. CẤU TRÚC NOTEBOOK VÀ CELL')
notebooks=[
('00_EDA_and_Data_Preparation.ipynb',['Cell 1: import thư viện, xác định project root và seed.','Cell 2-4: đọc/kiểm tra/làm sạch Customer Comments.','Cell 5-7: đọc Diabetes, kiểm tra mất cân bằng và tạo 20 feature.','Cell 8-9: đọc House Price, thống kê missing và percentile target.']),
('01_Customer_Comments_1D_CNN.ipynb',['Markdown: công thức Conv1D và BCE với logits.','Code: chạy preprocessing + NumPy TextCNN + PyTorch TextCNN.','Code: hiển thị loss curve và confusion matrix sinh trực tiếp từ run.']),
('02_Diabetes_1D_CNN.ipynb',['Markdown: cảnh báo locality tabular và công thức standardization.','Code: chạy NumPy/PyTorch 1D CNN, chọn threshold validation.','Code: hiển thị loss và confusion matrix.']),
('03_House_Price_1D_CNN.ipynb',['Markdown: log-target, MSE, MAE, RMSE, R².','Code: chạy NumPy/PyTorch regression.','Code: hiển thị loss và actual-vs-predicted.']),
('04_TensorFlow_Keras_Ready.ipynb',['Cell: kiểm tra TensorFlow availability.','Cell: source kiến trúc TextCNN Keras.','Cell: source kiến trúc Numeric CNN Keras.']),
('05_NumPy_CNN_From_Scratch_Detailed.ipynb',['Cell: ví dụ Conv1D thủ công [4,2,1].','Cell: class Conv1D forward/backward.','Cell: finite-difference gradient check.','Cell: ReLU, Global Max Pool, Dense, BCE gradients.'])]
for name,items in notebooks:
    doc.add_heading(name,level=2)
    for it in items: doc.add_paragraph(it,style='List Bullet')
add_p('Ngoài notebook, `src/numpy_cnn.py` chứa implementation tái sử dụng; `src/run_experiments.py` là pipeline chạy toàn bộ thí nghiệm và lưu metric JSON/PNG; `results/metrics/all_results.json` là nguồn duy nhất cho các bảng số liệu trong báo cáo.')

chapter('TÀI LIỆU THAM KHẢO')
refs=[
'[1] Trần Đình Quế, Lecture 04: Introduction to Convolutional Neural Networks - From Mathematical Convolution to NumPy, PyTorch and TensorFlow, PTIT, 2026.',
'[2] Deep Learning as Function Composition - From Neurons and Functions to CNN, ResNet, Attention, and Vision Transformers, tutorial for undergraduate students.',
'[3] Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, “Gradient-Based Learning Applied to Document Recognition,” Proceedings of the IEEE, 1998.',
'[4] A. Krizhevsky, I. Sutskever, G. Hinton, “ImageNet Classification with Deep Convolutional Neural Networks,” NeurIPS, 2012.',
'[5] D. P. Kingma, J. Ba, “Adam: A Method for Stochastic Optimization,” ICLR, 2015.',
'[6] Dataset: Womens Clothing E-Commerce Reviews.csv, file supplied for Assignment 04.',
'[7] Dataset: diabetes.csv, file supplied for Assignment 04 (100,000 rows).',
'[8] Dataset: house_price.csv, file supplied for Assignment 04 (Vietnam real-estate listings).']
for r in refs: doc.add_paragraph(r)

out=os.path.join(ROOT,'report','Assignment04_CNN_Report.docx'); doc.save(out); print(out)

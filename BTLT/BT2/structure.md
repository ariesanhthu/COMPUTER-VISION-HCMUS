
# Cấu trúc nên dùng (chuẩn cho bài này)

Chỉ cần **4 section lớn**:

```
1. Introduction
2. Dataset Analysis
3. HOG Feature Analysis
4. Discussion and Conclusion
```

Flow này tương ứng pipeline:

```
dataset statistics
→ feature extraction
→ feature space analysis
→ interpretation
```

---

# Cấu trúc report đề xuất (viết lại)

## 1. Introduction

Mục tiêu bài tập + dataset.

```latex
\section{Introduction}

Bài tập này phân tích đặc trưng thống kê của ba tập dữ liệu ảnh phổ biến:

\begin{itemize}
\item MNIST (handwritten digit recognition)
\item Fashion-MNIST (fashion item classification)
\item ChestMNIST (medical image classification)
\end{itemize}

Mục tiêu là đánh giá mức độ tách biệt của các lớp trong không gian đặc trưng khi sử dụng phương pháp Histogram of Oriented Gradients (HOG). Phân tích được thực hiện thông qua các phương pháp thống kê và trực quan hóa đặc trưng.
```

---

# 2. Dataset Analysis

Gộp các phần:

* dataset description
* class distribution
* shape characteristics

```
2. Dataset Analysis
    2.1 Dataset description
    2.2 Class distribution
    2.3 Visual characteristics
```

---

## 2.1 Dataset description

(bảng dataset bạn đã viết là ổn)

---

## 2.2 Class distribution

Phân tích imbalance.

---

## 2.3 Visual characteristics

Phân tích shape differences.

---

# 3. HOG Feature Analysis

Gộp toàn bộ phần:

* HOG pipeline
* centroid distance
* PCA
* clustering

```
3. HOG Feature Analysis
    3.1 Feature extraction
    3.2 Centroid distance analysis
    3.3 PCA visualization
    3.4 Hierarchical clustering
```

---

## 3.1 Feature extraction

HOG pipeline.

---

## 3.2 Centroid distance

Heatmap.

---

## 3.3 PCA

Visualization.

---

## 3.4 Clustering

Dendrogram.

---

# 4. Discussion and Conclusion

Gộp:

* trả lời câu hỏi
* kết luận.

```latex
\section{Discussion and Conclusion}

Các phân tích thống kê cho thấy mức độ tách biệt của các lớp trong không gian đặc trưng HOG giảm dần từ MNIST đến Fashion-MNIST và ChestMNIST.

MNIST có cấu trúc stroke rõ ràng nên phân bố gradient giữa các lớp khác nhau đáng kể. Fashion-MNIST có nhiều lớp với hình dạng tương tự nên đặc trưng HOG có mức độ chồng lấn cao hơn.

Đối với ChestMNIST, các dấu hiệu bệnh lý chủ yếu nằm ở texture hoặc thay đổi cường độ nhỏ trong ảnh X-ray. Những đặc trưng này không tạo ra gradient mạnh, dẫn đến việc HOG khó thể hiện sự khác biệt rõ ràng giữa các lớp.

Các kết quả centroid distance, PCA và hierarchical clustering đều phản ánh xu hướng này trong không gian đặc trưng.
```

---

# So sánh cấu trúc

## Cấu trúc hiện tại (không tối ưu)

```
I   Introduction
II  Dataset Analysis
III Feature Analysis
IV  Classification Experiment
V   Conclusion
```

---

## Cấu trúc nên dùng

```
1 Introduction
2 Dataset Analysis
3 HOG Feature Analysis
4 Discussion and Conclusion
```

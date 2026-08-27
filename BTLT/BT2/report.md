# 1. Introduction

## Vấn đề

Phần Introduction khá ổn nhưng còn **2 lỗi logic nhỏ**:

### (1) Hypothesis chưa gắn rõ với **representation assumption**

Bạn viết:

> HOG mã hóa phân bố hướng gradient

Nhưng **thiếu statement về representation bias**.

### (2) Câu cuối hơi “tool listing”

Bạn viết:

> ta sử dụng các phương pháp phân tích thống kê và trực quan hóa

Trong paper CV nên nói **analysis objective**, không phải liệt kê tool.

---

## Nên sửa đoạn cuối Introduction

### PHẦN NÀY

> Để kiểm chứng giả thuyết này, ta sử dụng các phương pháp phân tích thống kê và trực quan hóa không gian đặc trưng: centroid distance analysis, PCA, t-SNE và hierarchical clustering. 

---

### ĐỔI THÀNH

```latex
Để kiểm chứng giả thuyết này, báo cáo phân tích cấu trúc của không gian đặc trưng HOG thông qua nhiều phương pháp thống kê và trực quan hóa. 

Các phương pháp này cho phép đánh giá cả cấu trúc toàn cục (global structure) và cấu trúc lân cận cục bộ (local neighborhood structure) của dữ liệu trong không gian đặc trưng, từ đó xác định mức độ mà HOG có thể biểu diễn sự khác biệt giữa các lớp trong từng dataset.
```

Lý do:

* chuyển **tool → analysis objective**
* đúng style **representation analysis paper**

---

# 2. Dataset description

## Vấn đề

Bảng dataset **viết rất tốt**, nhưng có **1 lỗi logic nhỏ**.

### ChestMNIST

Bạn ghi:

> 112,120 ảnh (train/val/test)

Nhưng phía dưới class distribution lại ghi:

> ChestMNIST: 78 468 mẫu 

=> **inconsistent dataset size**

---

## Sửa

### PHẦN NÀY

```text
ChestMNIST: 78 468 mẫu
```

---

### ĐỔI THÀNH

```text
ChestMNIST: 112 120 mẫu
```

hoặc

```text
ChestMNIST: 78 468 mẫu train
```

---

# 3. Class distribution

## Vấn đề

Đoạn này **bị hơi mô tả hình vẽ**, chưa gắn với **analysis goal**.

Ví dụ:

> Phân bố lớp gần đồng đều

nên nói:

> implications for feature analysis

---

## Nên sửa đoạn kết

### PHẦN NÀY

> Sự mất cân bằng và cấu trúc multi-label của ChestMNIST làm cho việc phân tích đặc trưng và tách lớp trong không gian feature trở nên khó hơn 

---

### ĐỔI THÀNH

```latex
Sự mất cân bằng lớp và bản chất multi-label của ChestMNIST làm cho cấu trúc không gian đặc trưng trở nên phức tạp hơn. 

Trong trường hợp này, các vector đặc trưng của một ảnh có thể đồng thời liên quan đến nhiều lớp khác nhau, làm giảm khả năng hình thành các cụm rõ ràng tương ứng với từng nhãn lớp.
```

Điểm này **quan trọng cho clustering interpretation sau này**.

---

# 4. Visual characteristics

## Vấn đề

Đoạn này tốt nhưng **chưa link rõ với HOG representation**.

---

### PHẦN NÀY

> Điều này tạo ra sự khác biệt đáng kể về cấu trúc gradient. 

---

### ĐỔI THÀNH

```latex
Điều này tạo ra các cấu trúc gradient khác biệt giữa các lớp, vốn là loại thông tin mà HOG được thiết kế để biểu diễn.
```

---

# 5. HOG Feature Analysis (mở đầu section)

Phần này **viết tốt**, nhưng thiếu một câu **bridge từ dataset analysis**.

---

### THÊM 1 câu đầu section

```latex
Dựa trên các đặc điểm hình ảnh đã phân tích ở phần trước, HOG được sử dụng như một descriptor dựa trên gradient nhằm đánh giá khả năng biểu diễn cấu trúc hình học của các dataset trong không gian đặc trưng.
```

---

# 6. Feature extraction

## Vấn đề

Thiếu **dimension của feature vector**.

Giảng viên CV thường muốn thấy **feature dimensionality**.

---

### THÊM

```latex
Với cấu hình tham số này, mỗi ảnh được biểu diễn bởi một vector đặc trưng HOG có kích thước cố định, cho phép so sánh trực tiếp giữa các mẫu trong không gian đặc trưng.
```

---

# 7. Centroid distance analysis

## Vấn đề

Phần này **chưa nói rõ metric**.

---

### PHẦN NÀY

> Ma trận khoảng cách giữa các centroid lớp 

---

### ĐỔI THÀNH

```latex
Ma trận khoảng cách Euclidean giữa centroid của các lớp trong không gian HOG được sử dụng để đánh giá mức độ tách biệt toàn cục giữa các lớp.
```

---

# 8. PCA visualization

## Vấn đề

Đoạn này tốt nhưng **thiếu variance explanation**.

---

### THÊM 1 câu

```latex
Hai thành phần chính đầu tiên nắm giữ phần lớn phương sai của dữ liệu, cho phép quan sát cấu trúc tổng thể của không gian đặc trưng trong biểu diễn hai chiều.
```

---

# 9. t-SNE section

## Vấn đề

Bạn viết:

> bảo toàn cấu trúc lân cận cục bộ

Nhưng **chưa nói rõ t-SNE khác PCA ở đâu**.

---

### THÊM 1 câu đầu

```latex
Khác với PCA là phương pháp tuyến tính, t-SNE là kỹ thuật giảm chiều phi tuyến nhằm bảo toàn quan hệ lân cận giữa các điểm dữ liệu trong không gian đặc trưng.
```

---

# 10. Hierarchical clustering

## Vấn đề

Đoạn này **thiếu linkage method**.

---

### THÊM

```latex
Khoảng cách giữa các cụm được tính bằng phương pháp linkage phân cấp dựa trên độ tương đồng giữa các vector đặc trưng.
```

(nếu dùng ward/average thì ghi rõ)

---

# 11. Bảng tổng hợp cuối

Bảng này rất tốt nhưng **title chưa rõ**.

---

### PHẦN NÀY

```
Dataset Khoảng cách centroid PCA Phân cụm phân cấp
```

---

### ĐỔI THÀNH

```
Dataset | Centroid Distance | PCA Structure | Clustering Structure
```

---

# 12. Discussion

Discussion khá tốt nhưng **thiếu insight về feature representation limitation**.

---

## Thêm đoạn cuối Discussion

```latex
Kết quả này cũng phản ánh một hạn chế chung của các descriptor thủ công dựa trên gradient. 

Những phương pháp này giả định rằng thông tin phân biệt giữa các lớp chủ yếu nằm ở cấu trúc hình học và orientation của biên. Khi sự khác biệt giữa các lớp nằm ở texture, intensity pattern hoặc cấu trúc phi tuyến phức tạp, các descriptor như HOG thường không đủ khả năng biểu diễn thông tin phân lớp một cách hiệu quả.
```

Trong **Statistical Analysis of Dataset**, mục tiêu là **mô tả và hiểu đặc điểm thống kê của dữ liệu trước khi áp dụng feature hoặc model**. Phần này không train model; nó trả lời: *dataset có đặc điểm gì và có phù hợp với feature như HOG không*. Dưới đây là các bước nên làm theo thứ tự.

---

# 1. Basic dataset statistics

Thống kê cơ bản của dataset.

Cần báo cáo:

| thống kê          | ý nghĩa         |
| ----------------- | --------------- |
| Number of samples | tổng số ảnh     |
| Number of classes | số lớp          |
| Image size        | kích thước ảnh  |
| Color format      | grayscale / RGB |

Ví dụ với MNIST:

| statistic     | value     |
| ------------- | --------- |
| Total samples | 70,000    |
| Classes       | 10        |
| Image size    | 28×28     |
| Color         | grayscale |

---

# 2. Class distribution

Kiểm tra **dataset có cân bằng lớp không**.

Tính:

[
P(y = k) = \frac{n_k}{N}
]

Trong đó:

* (n_k) = số mẫu lớp k
* (N) = tổng số mẫu

Biểu diễn:

* bar chart
* histogram

Ví dụ:

| class | samples |
| ----- | ------- |
| 0     | 6000    |
| 1     | 6000    |
| 2     | 6000    |

Nếu dataset lệch lớp → ảnh hưởng kết quả phân lớp.

---

# 3. Pixel intensity statistics

Phân tích **giá trị pixel**.

Tính:

[
\mu = \text{mean pixel value}
]

[
\sigma = \text{standard deviation}
]

Ví dụ:

| dataset | mean | std  |
| ------- | ---- | ---- |
| MNIST   | 0.13 | 0.31 |

Ý nghĩa:

* mean → độ sáng trung bình
* std → độ tương phản

---

# 4. Image variability

Đo mức **đa dạng của ảnh**.

Có thể tính:

[
Var(I)
]

hoặc variance pixel theo class.

Ví dụ:

| class | variance |
| ----- | -------- |
| 0     | 0.18     |
| 1     | 0.12     |

Variance cao → ảnh đa dạng hơn.

---

# 5. Gradient statistics (quan trọng cho HOG)

Feature bạn dùng là:

* Histogram of Oriented Gradients

HOG dựa trên **gradient orientation** nên cần phân tích:

* gradient magnitude
* gradient direction distribution

Ví dụ:

[
G = \sqrt{G_x^2 + G_y^2}
]

Sau đó vẽ:

* histogram của gradient magnitude
* histogram của orientation

Ý nghĩa:

* nếu gradient rõ → HOG tốt
* nếu gradient yếu → HOG kém

---

# 6. Structural statistics

Phân tích **cấu trúc hình học của ảnh**.

Ví dụ:

MNIST:

* shape rõ
* edge rõ

Fashion:

* shape phức tạp

Medical:

* nhiều texture

Có thể đo:

* edge density
* number of edge pixels

Edge có thể trích xuất bằng:

* Canny Edge Detector

---

# 7. Visualization statistics

Luôn cần visualization.

Nên có:

* sample images mỗi class
* average image mỗi class

Ví dụ:

[
I_{avg} = \frac{1}{n_k} \sum I_i
]

Average image giúp thấy **shape trung bình của class**.

---

# 8. Summary statistics table

Cuối phần nên có bảng tổng hợp.

Ví dụ:

| dataset | samples | classes | mean pixel | std pixel |
| ------- | ------- | ------- | ---------- | --------- |
| MNIST   | 70000   | 10      | 0.13       | 0.31      |
| Fashion | 70000   | 10      | 0.29       | 0.35      |
| Medical | 50000   | 5       | 0.41       | 0.28      |

---

# 9. Kết luận phần Statistical Analysis

Phần này nên kết luận:

* dataset có cân bằng không
* pixel distribution như thế nào
* gradient có rõ không
* cấu trúc ảnh có phù hợp với HOG không

Ví dụ:

* MNIST có edge rõ → HOG phù hợp
* Fashion có shape phức tạp → HOG trung bình
* Medical có texture → HOG hạn chế

---

✅ **Tóm tắt: Statistical Analysis of Dataset nên gồm**

1. Basic dataset statistics
2. Class distribution
3. Pixel intensity statistics
4. Image variability
5. Gradient statistics
6. Structural statistics
7. Visualization
8. Summary table
9. Discussion

---

Nếu bạn muốn, mình có thể tiếp tục viết luôn **template Latex chuẩn cho phần “Statistical Analysis of Dataset” (giống paper CVPR)** để bạn dùng thẳng trong báo cáo.

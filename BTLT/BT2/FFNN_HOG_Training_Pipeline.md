# FFNN with HOG Features for Three Datasets
 L2-Hysteresis
## 1. Mục tiêu tài liệu

Tài liệu này mô tả đầy đủ pipeline khi:

1. tiền xử lý ảnh của 3 dataset,
2. trích xuất đặc trưng HOG,
3. đưa vector HOG vào Feed Forward Neural Network (FFNN),
4. huấn luyện, theo dõi validation, và đánh giá trên test set.

Phần mô tả được tổng hợp từ:

- phân tích dữ liệu và HOG trong `BT2/statistics.ipynb`,
- các nhận xét/định hướng trong `BT2/report.md`,
- cấu trúc FFNN và quy trình train trong `23127266_report.pdf`.

Mục tiêu ở đây không phải train trực tiếp trên pixel thô `28 x 28 = 784`, mà là thay input của mạng bằng vector HOG đã chuẩn hóa. Vì vậy, phần kiến trúc FFNN trong report gốc được giữ tinh thần nhưng thay đổi `input dimension` để phù hợp với HOG.

## 2. Ba dataset được dùng

### 2.1. MNIST

- Dạng bài toán: single-label multi-class classification.
- Kích thước ảnh: `28 x 28`, grayscale.
- Số mẫu trong notebook:
  - train: `60,000`
  - test: `10,000`

### 2.2. Fashion-MNIST

- Dạng bài toán: single-label multi-class classification.
- Kích thước ảnh: `28 x 28`, grayscale.
- Số mẫu trong notebook:
  - train: `60,000`
  - test: `10,000`

### 2.3. ChestMNIST

- Dạng bài toán gốc: multi-label classification.
- Kích thước ảnh: `28 x 28`, grayscale.
- Số mẫu trong notebook:
  - train: `78,468`
  - test: `22,433`

Lưu ý rất quan trọng:

- Trong `statistics.ipynb`, `ChestMNIST` được dùng theo hai cách khác nhau:
  - để trực quan hóa 1D, nhãn đa lớp bị ép về single-label bằng `argmax`,
  - để train SVM, notebook dùng `y_chest_multi_*` với `OneVsRestClassifier`, tức là vẫn giữ logic multi-label.
- Vì vậy, nếu viết docs cho **FFNN train đúng bản chất bài toán**, `ChestMNIST` phải dùng:
  - output nhiều node,
  - `sigmoid`,
  - loss kiểu binary cross-entropy.
- Nếu cố ép `ChestMNIST` về `argmax + softmax`, mô hình sẽ sai về mặt thiết kế bài toán.

## 3. Động cơ dùng HOG trước FFNN

Từ phần phân tích dataset và HOG:

- `MNIST` có stroke và edge rõ, khác biệt hình học giữa các lớp khá mạnh, nên HOG biểu diễn tốt.
- `Fashion-MNIST` có nhiều lớp gần nhau về silhouette, nên HOG vẫn dùng được nhưng bị chồng lấn nhiều hơn.
- `ChestMNIST` có thông tin phân biệt nằm nhiều ở texture, intensity variation nhỏ, và cấu trúc multi-label; đây là vùng yếu của HOG.

Baseline trong notebook khi dùng `HOG + Linear SVM`:

| Dataset | Accuracy | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 0.9529 | 0.9528 | 0.9529 | 0.9528 |
| Fashion-MNIST | 0.8163 | 0.8117 | 0.8163 | 0.8118 |
| ChestMNIST | 0.5318 | 0.0697 | 0.0014 | 0.0027 |

Ý nghĩa:

- Với `MNIST`, HOG đã tạo không gian đặc trưng rất sạch.
- Với `Fashion-MNIST`, HOG đủ tốt để làm baseline mạnh.
- Với `ChestMNIST`, accuracy nhìn có vẻ không quá thấp nhưng macro metrics gần như sụp; điều này xác nhận rằng HOG không nắm tốt cấu trúc phân biệt của dataset này, đặc biệt dưới setting multi-label.

Do đó, FFNN phía sau HOG nên được xem là:

- một bộ phân lớp phi tuyến nhẹ trên feature đã trích,
- không phải mô hình đủ mạnh để cứu một feature representation vốn đã kém trên `ChestMNIST`.

## 4. Pipeline tổng thể

Pipeline huấn luyện đầy đủ:

```text
Raw image
-> convert grayscale if needed
-> resize to 28 x 28
-> normalize pixel to [0, 1]
-> extract HOG feature
-> standardize HOG feature with StandardScaler
-> split train / validation / test
-> train FFNN on HOG vectors
-> monitor train loss / val loss / val metric
-> select best checkpoint
-> evaluate on test set
```

Nếu bám đúng structure trong `23127266_report.pdf`, nên dùng:

- train set: để cập nhật trọng số,
- validation set: để theo dõi overfitting và chọn checkpoint tốt nhất,
- test set: chỉ dùng một lần ở cuối.

## 5. Tiền xử lý ảnh

Theo `statistics.ipynb`, phần tiền xử lý trước HOG gồm:

1. Nếu ảnh có 3 chiều thì lấy một kênh grayscale.
2. Resize tất cả ảnh về `28 x 28`.
3. Chuyển kiểu dữ liệu sang `float32`.
4. Chia `255.0` để đưa pixel về `[0, 1]`.

Điểm khác với report FFNN gốc:

- Report gốc chuẩn hóa trực tiếp vector pixel phẳng `784-D`.
- Ở đây, chuẩn hóa đầu vào cho mạng được thực hiện **sau khi trích HOG**, không phải trước khi vào mạng.

## 6. Cấu hình HOG

Notebook đang dùng cấu hình:

```python
hog(
    img,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2"
)
```

### 6.1. Ý nghĩa tham số

- `orientations=9`: chia không gian hướng gradient thành 9 bins.
- `pixels_per_cell=(8, 8)`: mỗi cell gom histogram trên vùng `8 x 8`.
- `cells_per_block=(2, 2)`: chuẩn hóa cục bộ trên block `2 x 2` cell.
- `block_norm="L2"`: chuẩn hóa block theo chuẩn L2.

### 6.2. Kích thước vector HOG

Với ảnh đầu vào `28 x 28`:

- số cell theo mỗi chiều: `floor(28 / 8) = 3`
- số block theo mỗi chiều: `3 - 2 + 1 = 2`
- tổng số block: `2 x 2 = 4`
- số đặc trưng mỗi block:
  - `2 x 2 x 9 = 36`
- tổng số chiều HOG:
  - `4 x 36 = 144`

Vì vậy:

```text
Input to FFNN = 144-dimensional HOG vector
```

Đây là thay đổi quan trọng nhất so với report FFNN gốc:

- cũ: `784 -> 128 -> 64 -> 10`
- mới cho HOG: `144 -> hidden -> hidden -> output`

## 7. Chuẩn hóa đặc trưng trước khi vào mạng

Sau khi trích HOG, notebook dùng `StandardScaler` riêng cho từng dataset:

```python
scaler_mnist = StandardScaler()
scaler_fashion = StandardScaler()
scaler_chest = StandardScaler()
```

Quy tắc đúng khi train FFNN:

1. `fit` scaler trên train set,
2. `transform` validation set bằng scaler của train,
3. `transform` test set bằng scaler của train,
4. tuyệt đối không `fit` lại trên validation hay test.

Lý do:

- HOG có các chiều mang scale khác nhau.
- FFNN train ổn định hơn khi đầu vào được zero-mean / unit-variance.
- Nếu fit scaler trên cả test thì bị leakage.

## 8. Chia train / validation / test

### 8.1. Quy tắc chung

Để đồng nhất với `23127266_report.pdf`, dùng:

- `80%` từ train split làm train thật,
- `20%` từ train split làm validation,
- test set giữ nguyên.

### 8.2. Cấu hình cụ thể

#### MNIST

- train gốc: `60,000`
- train thật: `48,000`
- validation: `12,000`
- test: `10,000`

#### Fashion-MNIST

- train gốc: `60,000`
- train thật: `48,000`
- validation: `12,000`
- test: `10,000`

#### ChestMNIST

Nếu giữ đúng convention của report FFNN gốc:

- train gốc: `78,468`
- train thật: `62,774`
- validation: `15,694`
- test: `22,433`

Nếu muốn đúng hơn với bản chất MedMNIST thì có thể dùng official validation split riêng. Tuy nhiên, tài liệu này ưu tiên flow thống nhất với report FFNN gốc: `train -> validation (20%) -> test`.

## 9. Kiến trúc FFNN khi đầu vào là HOG

## 9.1. Kiến trúc cơ sở cho MNIST và Fashion-MNIST

Giữ tinh thần từ `23127266_report.pdf`:

- 2 hidden layers,
- ReLU ở hidden layers,
- output layer cho phân lớp,
- train bằng mini-batch SGD.

Kiến trúc đề xuất:

```text
144 -> 128 -> 64 -> 10
```

Chi tiết:

1. `Input layer`
   - nhận vector HOG `x in R^144`
2. `Hidden layer 1`
   - fully connected `144 -> 128`
   - activation `ReLU`
3. `Hidden layer 2`
   - fully connected `128 -> 64`
   - activation `ReLU`
4. `Output layer`
   - fully connected `64 -> 10`
   - activation:
     - `Softmax` nếu code mạng tách activation riêng như report gốc,
     - hoặc không gắn activation ngoài nếu dùng loss kiểu `CrossEntropyLoss` của framework

### 9.2. Kiến trúc cho ChestMNIST

Có 2 phương án.

#### Phương án A: train đúng bài toán multi-label

Đây là phương án nên dùng.

```text
144 -> 128 -> 64 -> C_chest
```

Trong đó:

- `C_chest = y_chest_multi_train.shape[1]`
- output activation: `sigmoid`
- loss: binary cross-entropy trên từng label

Ý nghĩa:

- mỗi output node dự đoán xác suất độc lập cho một pathology,
- một ảnh có thể bật nhiều nhãn cùng lúc.

#### Phương án B: ép về single-label bằng argmax

Phương án này chỉ nên dùng nếu muốn so khớp với vài biểu đồ 1D trong notebook.

```text
144 -> 128 -> 64 -> K
```

Trong đó:

- `K` là số lớp sau khi ép nhãn bằng `argmax`,
- output activation: `softmax`,
- loss: cross-entropy.

Nhược điểm:

- mất thông tin multi-label,
- sai semantic của bài toán,
- kết quả nhìn dễ đẹp giả nhưng không đúng bản chất.

## 10. Khởi tạo tham số

Theo report FFNN gốc:

- trọng số khởi tạo từ phân phối chuẩn phương sai nhỏ,
- bias khởi tạo bằng `0`.

Giữ nguyên nguyên lý đó cho HOG-FFNN:

```text
W ~ N(0, 0.01^2)
b = 0
```

Vì HOG đã được chuẩn hóa bằng `StandardScaler`, kiểu khởi tạo nhỏ như trên là đủ ổn để bắt đầu train. Nếu dùng PyTorch hiện đại thì có thể thay bằng `kaiming_uniform_` cho các layer ReLU, nhưng nếu muốn giữ đúng tinh thần report gốc thì `N(0, 0.01^2)` là nhất quán hơn.

## 11. Forward propagation

### 11.1. Với MNIST và Fashion-MNIST

Cho một batch `X in R^{N x 144}`:

```text
Z1 = XW1 + b1
A1 = ReLU(Z1)

Z2 = A1W2 + b2
A2 = ReLU(Z2)

Z3 = A2W3 + b3
Y_hat = Softmax(Z3)
```

Trong đó:

- `W1 in R^{144 x 128}`
- `W2 in R^{128 x 64}`
- `W3 in R^{64 x 10}`

### 11.2. Với ChestMNIST multi-label

```text
Z1 = XW1 + b1
A1 = ReLU(Z1)

Z2 = A1W2 + b2
A2 = ReLU(Z2)

Z3 = A2W3 + b3
Y_hat = Sigmoid(Z3)
```

Khác biệt chính:

- `Softmax` chuẩn hóa theo toàn bộ class và giả định mỗi mẫu chỉ có một class đúng.
- `Sigmoid` cho từng chiều độc lập và phù hợp khi một mẫu có nhiều nhãn.

## 12. Loss function

### 12.1. MNIST và Fashion-MNIST

Dùng:

- `Cross-Entropy Loss`

Vì đây là bài toán multi-class single-label chuẩn.

### 12.2. ChestMNIST

Nếu train đúng multi-label:

- `Binary Cross-Entropy`
- tốt nhất là `BCEWithLogitsLoss` nếu dùng framework hiện đại

Không nên dùng accuracy đơn thuần làm chỉ số chính cho `ChestMNIST`. Nên theo dõi:

- macro F1,
- macro recall,
- AUROC theo label hoặc macro AUROC.

## 13. Backward propagation và cập nhật trọng số

Theo cấu trúc trong `23127266_report.pdf`, quá trình train của mỗi mini-batch đi theo thứ tự:

1. forward pass qua toàn bộ mạng,
2. tính loss,
3. backprop từ output layer về input layer,
4. cập nhật `W`, `b`.

### 13.1. Công thức cập nhật

Với learning rate `alpha`:

```text
W <- W - alpha * dL/dW
b <- b - alpha * dL/db
```

### 13.2. Tinh thần triển khai

- mỗi `FCLayer` giữ `weights`, `bias`,
- mỗi `ActivationLayer` chỉ biến đổi phi tuyến và truyền gradient,
- `Network.fit()` chịu trách nhiệm:
  - chia mini-batch,
  - loop epoch,
  - gọi forward/backward,
  - tính metric train/val.

## 14. Cấu hình huấn luyện

Lấy trực tiếp từ report FFNN gốc và map sang bài toán HOG:

```python
training_config = {
    "learning_rate": 0.05,
    "batch_size": 64,
    "hidden_layers": [128, 64],
    "normalization": "StandardScaler on HOG features"
}
```

Số epoch:

- sample setting trong report gốc: `200`
- full setting trong report gốc: `100`

Khi train trên 3 dataset với HOG, nên dùng:

```python
epoch_config = {
    "MNIST": 100,
    "FashionMNIST": 100,
    "ChestMNIST": 100
}
```

Lý do:

- đầu vào chỉ còn `144-D`, nhẹ hơn nhiều so với pixel hoặc CNN feature lớn,
- `100` epoch đủ để quan sát hội tụ và overfitting,
- với `ChestMNIST`, tăng epoch thường không giải quyết gốc rễ nếu HOG chưa đủ giàu thông tin.

## 15. Monitoring khi train

Theo logic của report FFNN gốc, sau mỗi epoch cần lưu:

- `train_loss`
- `val_loss`
- `train_acc`
- `val_acc`

Với docs này, nên sửa nhẹ theo dataset:

### 15.1. MNIST và Fashion-MNIST

Theo dõi:

- training loss
- validation loss
- training accuracy
- validation accuracy

### 15.2. ChestMNIST

Theo dõi:

- training loss
- validation loss
- macro precision
- macro recall
- macro F1
- macro AUROC nếu có

Nếu chỉ log `accuracy` cho `ChestMNIST`, mô hình có thể trông như ổn dù thực tế gần như không thu hồi được nhãn dương.

## 16. Checkpoint và chọn mô hình

Nên lưu checkpoint theo `best validation metric`, không phải chỉ theo epoch cuối.

Quy tắc chọn:

- `MNIST`, `Fashion-MNIST`: chọn checkpoint có `val_accuracy` cao nhất hoặc `val_loss` thấp nhất.
- `ChestMNIST`: chọn checkpoint có `macro_F1` hoặc `macro_AUROC` tốt nhất.

Thông tin nên lưu:

```python
checkpoint = {
    "dataset_name": "...",
    "hog_config": {
        "orientations": 9,
        "pixels_per_cell": (8, 8),
        "cells_per_block": (2, 2),
        "block_norm": "L2"
    },
    "architecture": [144, 128, 64, "output_dim"],
    "learning_rate": 0.05,
    "batch_size": 64,
    "epoch": "...",
    "state_dict": "...",
    "scaler": "fitted StandardScaler"
}
```

Phải lưu cả `scaler`, nếu không lúc inference vector HOG đầu vào sẽ bị lệch phân phối so với lúc train.

## 17. Pipeline train chi tiết theo từng dataset

### 17.1. MNIST

```text
MNIST images
-> preprocess to 28 x 28 grayscale
-> extract 144-D HOG
-> fit StandardScaler on train
-> split 48k train / 12k val / 10k test
-> FFNN 144 -> 128 -> 64 -> 10
-> ReLU + ReLU + Softmax
-> Cross-Entropy Loss
-> mini-batch SGD
-> choose best val checkpoint
-> evaluate on test
```

Kỳ vọng:

- hội tụ nhanh,
- decision boundary không cần quá sâu,
- HOG đã đủ mạnh nên FFNN chủ yếu học non-linear refinement.

### 17.2. Fashion-MNIST

```text
Fashion images
-> preprocess to 28 x 28 grayscale
-> extract 144-D HOG
-> fit StandardScaler on train
-> split 48k train / 12k val / 10k test
-> FFNN 144 -> 128 -> 64 -> 10
-> ReLU + ReLU + Softmax
-> Cross-Entropy Loss
-> mini-batch SGD
-> choose best val checkpoint
-> evaluate on test
```

Kỳ vọng:

- mô hình học được nhưng dễ nhầm giữa class có silhouette tương tự,
- FFNN có thể cải thiện nhẹ so với classifier tuyến tính, nhưng mức tăng thường không quá lớn nếu HOG vẫn là feature chính.

### 17.3. ChestMNIST

```text
Chest X-ray images
-> preprocess to 28 x 28 grayscale
-> extract 144-D HOG
-> fit StandardScaler on train
-> split 62,774 train / 15,694 val / 22,433 test
-> FFNN 144 -> 128 -> 64 -> C_chest
-> ReLU + ReLU + Sigmoid
-> Binary Cross-Entropy
-> mini-batch SGD
-> choose best val checkpoint by macro F1 or AUROC
-> evaluate on test
```

Kỳ vọng:

- khó học hơn hẳn 2 dataset còn lại,
- bottleneck không nằm hoàn toàn ở classifier mà nằm ở chính HOG representation,
- nếu muốn tăng mạnh chất lượng trên `ChestMNIST`, nên đổi feature extractor trước khi nghĩ đến việc làm FFNN sâu hơn.

## 18. Cấu hình khuyến nghị cuối cùng

Nếu cần một cấu hình thống nhất, ngắn gọn, có thể ghi trong report như sau:

```python
MODEL_CONFIG = {
    "image_size": (28, 28),
    "hog": {
        "orientations": 9,
        "pixels_per_cell": (8, 8),
        "cells_per_block": (2, 2),
        "block_norm": "L2",
        "feature_dim": 144
    },
    "ffnn_single_label": {
        "architecture": [144, 128, 64, 10],
        "hidden_activation": "ReLU",
        "output_activation": "Softmax",
        "loss": "CrossEntropy"
    },
    "ffnn_multi_label": {
        "architecture": [144, 128, 64, "C_chest"],
        "hidden_activation": "ReLU",
        "output_activation": "Sigmoid",
        "loss": "BinaryCrossEntropy"
    },
    "training": {
        "optimizer": "Mini-batch SGD",
        "learning_rate": 0.05,
        "batch_size": 64,
        "epochs": 100,
        "validation_split": 0.2,
        "random_seed": 42
    }
}
```

## 19. Kết luận kỹ thuật

Nếu mô tả chuẩn pipeline `HOG -> FFNN` cho 3 dataset, kết luận kỹ thuật nên viết như sau:

1. `MNIST` và `Fashion-MNIST` dùng chung một FFNN head kiểu `144 -> 128 -> 64 -> 10`, vì đây đều là single-label multi-class.
2. `ChestMNIST` không nên dùng cùng output setting với 2 dataset kia; phải tách riêng sang multi-label head dùng `sigmoid` và binary cross-entropy.
3. Phần thay đổi cốt lõi so với report FFNN gốc là `input dimension`: từ `784` pixel phẳng sang `144` chiều HOG.
4. HOG phù hợp mạnh nhất với `MNIST`, trung bình với `Fashion-MNIST`, và yếu với `ChestMNIST`; vì vậy hiệu quả FFNN phía sau sẽ bị chặn trên bởi chất lượng representation của HOG.

## 20. Source nội bộ

- `BT2/statistics.ipynb`
- `BT2/report.md`
- `23127266_report.pdf`

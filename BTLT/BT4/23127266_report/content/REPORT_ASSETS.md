# Ảnh / path dùng bởi báo cáo (kiểm tra `content/` + `title.tex`)

## Chuỗi `\input` thực tế (`main.tex`)

| Thứ tự | File | Ảnh / ghi chú |
|--------|------|----------------|
| 1 | `content/title.tex` | `img/hcmus-logo.png` |
| 2 | `content/acknowledgement.tex` | *(không có ảnh)* |
| 3 | `content/content.tex` → `content/cnn_lenet.tex` | bảng dưới |

## Ảnh bắt buộc trong `23127266_report/img/` (đường dẫn LaTeX: `img/...`)

| File | Nguồn tạo / ghi chú |
|------|----------------------|
| `hcmus-logo.png` | Logo trường — thủ công (đã có trong template). |
| `report_mnist_grid.png` | Notebook → cell **Ảnh mẫu cho báo cáo LaTeX** (`save_report_sample_grids`). |
| `report_fashion_mnist_grid.png` | Giống trên. |
| `report_chestmnist_grid.png` | Giống trên. |
| `mnist_loss.png` | Sau train: `plot_training_curves` + `sync_cnn_output_pngs_to_report`; hoặc cell **làm mới từ CSV** (không train lại). |
| `mnist_accuracy.png` | Giống trên. |
| `fashion_mnist_loss.png` | Giống trên. |
| `fashion_mnist_accuracy.png` | Giống trên. |
| `chestmnist_loss.png` | Giống trên. |
| `chestmnist_macro_f1.png` | Giống trên — **tên đúng theo code** (metric ChestMNIST là macro-F1, không phải `accuracy`). |

### File tên cũ / tương thích

- `sync_cnn_output_pngs_to_report()` nếu thấy `chestmnist_accuracy.png` mà **chưa** có `chestmnist_macro_f1.png` sẽ **tự copy** sang tên chuẩn cho LaTeX (do bản plot cũ có thể chọn nhầm cột `exact_match` trước `macro_f1`).
- Trong `plot_training_curves`, thứ tự chọn metric: **macro_f1 → accuracy → exact_match** để tên file khớp báo cáo.

## Cập nhật notebook (`cnn.ipynb`)

1. **Ảnh lưới mẫu** — chạy cell *Ảnh mẫu cho báo cáo LaTeX* (ghi `data/` + copy sang `img/`).
2. **Biểu đồ loss/metric** — chạy pipeline train **hoặc** cell *Làm mới biểu đồ LeNet từ CSV* (đọc `cnn_outputs/lenet5_history_all.csv` → vẽ lại → `sync` vào `img/`).
3. **Kiểm tra nhanh** — chạy cell *Kiểm tra asset `img/`* (`verify_report_img_assets()`).

## File `.tex` trong `content/` đang dùng

- `content.tex`, `cnn_lenet.tex`, `title.tex`, `acknowledgement.tex`, `REPORT_ASSETS.md` (tài liệu).

Các file `sec*.tex`, `ch*.tex`, `conclusion.tex` đã **xoá** vì không còn được `\input` từ `main.tex`.

## File trong `img/` không còn được LaTeX BT4 dùng

Các file kiểu `*.csv`, script `generate_report_figures.py`, hoặc ảnh cũ (`img/chart/...`, `mnist_samples.png`, …) từng gắn với các `.tex` đã xoá — có thể giữ làm tài liệu hoặc dọn dẹp tay; **không** ảnh hưởng build `main.tex` hiện tại.

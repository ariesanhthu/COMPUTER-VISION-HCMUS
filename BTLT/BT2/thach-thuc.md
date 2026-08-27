| Thuộc tính phân tích           | MNIST                                         | FashionMNIST                               | ChestMNIST                                       |
| ------------------------------ | --------------------------------------------- | ------------------------------------------ | ------------------------------------------------ |
| Variability trong cùng lớp     | do phong cách viết tay khác nhau              | do hình dạng và nếp gấp quần áo            | do mức độ bệnh lý và cấu trúc phổi khác nhau     |
| Overlap giữa các lớp           | xảy ra ở một số chữ số có hình dạng gần giống | nhiều lớp có silhouette tương tự           | nhiều bệnh có biểu hiện X-ray giống nhau         |
| Tính chất nhãn                 | đơn nhãn, phân biệt rõ                        | đơn nhãn nhưng ranh giới lớp mờ            | đa nhãn, nhiều bệnh đồng thời                    |
| Nguồn nhiễu                    | nét viết không đều                            | texture quần áo bị mất ở độ phân giải thấp | nhiễu X-ray, cấu trúc giải phẫu chồng lấn        |
| Ý nghĩa cho feature extraction | cần mô tả **shape / stroke direction**        | cần mô tả **shape + texture**              | cần mô tả **texture y sinh và pattern cường độ** |

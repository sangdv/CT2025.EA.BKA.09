# Thành phần sử dụng

- **VietASR** (`NamCyan/VietASR`): giao diện nhận dạng và `StreamingRecognizer` của ASR; giấy phép của repository nguồn.
- **ZipVoice** (`k2-fsa/ZipVoice`): kiến trúc và hàm suy luận TTS; Apache-2.0.
- **icefall** (`k2-fsa/icefall`): thành phần mô hình/giải mã Zipformer, dùng khi chọn mô hình ASR Zipformer; Apache-2.0.
- **Checkpoints**: người vận hành cung cấp hoặc tải từ trang phát hành của từng mô hình; các tệp giấy phép và metadata nguồn được lưu tại repository tương ứng.

Các phụ thuộc được cài và lưu ở `deps/` sau `bash setup.sh`. Source tích hợp trong gói này sử dụng giấy phép `LICENSE`.

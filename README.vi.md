# video-h3-toolkit

**[English](README.md)**

Bộ công cụ làm phim ngắn bằng model video mở **MiniMax H3** trên một máy Windows với card đồ họa phổ thông: quay từng cảnh, cho máy nghe lại và đo,
sửa lỗi, làm nét, và cho cả danh sách cảnh tự quay trong đêm. Mọi thứ chạy trên máy của bạn qua ComfyUI, chỉ lúc tải model mới cần mạng.

Bộ này ra đời khi làm phim ngắn có lời thoại tiếng Việt. Phần có lẽ hữu ích nhất là [docs/lessons.md](docs/lessons.md) (tiếng Anh): các lỗi H3 hay mắc,
chúng tôi thấy gì, cách nào chữa được và cách nào không.

> Đây là đồ nghề đang dùng, không phải sản phẩm hoàn chỉnh. Mới chạy trên **một** máy: Windows 11, RTX 5060 Ti 16 GB, ComfyUI portable 0.48.0.

## Cần có

- Windows 11 và card NVIDIA. Mới thử với card 16 GB.
- Khoảng 50 GB ổ đĩa cho ComfyUI và H3, 100 GB nếu tải hết các model ở đây.
- [ComfyUI portable](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.0) 0.48.0, không cần custom node.

## Bắt đầu

`PY` là Python đi kèm ComfyUI: `comfyui\app\ComfyUI_windows_portable\python_embeded\python.exe -X utf8`. Mọi lệnh chạy trong thư mục của repo.

1. Tải ComfyUI và H3 (Python 3.10 trở lên; đứt mạng thì tải tiếp được, file nào tải về cũng được đối chiếu mã kiểm đã công bố):

   ```powershell
   python tools\download.py base
   ```

2. Giải nén `comfyui\dl\ComfyUI_windows_portable_nvidia.7z` bằng 7-Zip vào `comfyui\app`, sao cho có thư mục `comfyui\app\ComfyUI_windows_portable`.

3. Các công cụ kiểm tra cần OpenCV:

   ```powershell
   PY -m pip install opencv-python-headless
   ```

4. Bật ComfyUI (chỉ mở trên chính máy này) rồi quay thử, khoảng hai phút một lượt:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\comfyui.ps1 start
   ```

   ```powershell
   PY tools\video.py hello --prompt-file examples\spoken.txt --size 480x864 --frames 107 --seed 1
   ```

   Phim nằm ở `comfyui\output\hello_00001_.mp4`. File mẫu cho thấy cách viết lời tả; chúng tôi chưa quay đúng đoạn này.

5. Làm nét lượt đã chọn lên 1088x1920:

   ```powershell
   python tools\download.py sharpen
   ```

   ```powershell
   PY tools\upscale.py comfyui\output\hello_00001_.mp4 hello-sharp --size 1088x1920 --model seedvr2_3b_old_int8_convrot.safetensors
   ```

ComfyUI của bạn nằm chỗ khác? Chép `config.example.json` thành `config.json` rồi sửa `comfy_root`: thư mục chứa `app`, `models`, `input` và `output`.

## Các công cụ

Đầu mỗi file có phần mô tả đầy đủ các tùy chọn (tiếng Anh).

**Quay**

| File | Việc |
|---|---|
| `tools\video.py` | Quay một lượt: ảnh đầu, ảnh cuối, ảnh tham chiếu, mẫu giọng, cảnh dài, quay lại một vùng |
| `tools\anh.py` | Tạo hoặc sửa ảnh tĩnh bằng MiniMax-H3-Image (`download.py image`) |
| `tools\do-dai.py` | Câu thoại này cần cảnh dài bao nhiêu (0,32 giây mỗi tiếng) |
| `tools\lam-lai-tieng.py` | Giữ hình, làm lại riêng tiếng |
| `tools\ve-lai.py` | Quay lại một vùng rồi ghép vào chỗ cũ (`download.py more`). Chúng tôi thử 4 lần thì 3 lần còn thấy viền |
| `tools\wait.py` | Chờ tới khi ComfyUI hết việc |

**Nghe và soi**

| File | Việc |
|---|---|
| `tools\nghe.py` | Máy nghe lại câu thoại tiếng Việt và so với kịch bản (`download.py ear`) |
| `tools\kiem-canh.py` | Nghe mọi lượt quay, kể cả cảnh im lặng, và đếm số người trong hình (`download.py ear checks`) |
| `tools\soi-mat.py`, `rang.py`, `mouth.py` | Soi mắt (`download.py checks`), răng, môi khớp tiếng |
| `tools\mat.py` | Có phải cùng một khuôn mặt không (`download.py checks`) |
| `tools\sheet.py`, `khung.py`, `pho.py` | Bảng ảnh, khung hình cỡ thật, phổ âm thanh |
| `tools\do-net.py` | Đo xem bước làm nét đã đổi những gì |
| `tools\kiem-phim.py` | Kiểm phim đã xong bằng số: file, âm lượng, hình đứng, vệt màu |

**Sửa và hoàn thiện**

| File | Việc |
|---|---|
| `tools\upscale.py` | Làm nét bằng SeedVR2 hoặc RelayVSR (`download.py sharpen`, `relay`) |
| `tools\on-net.py` | Làm đều độ nét sau RelayVSR 4x |
| `tools\deu.py` | Tìm bước giật sáu lần mỗi giây của H3. Gọi từ code của bạn thì nó vẽ thêm hình còn thiếu (`download.py even`) |
| `tools\theo.py`, `xoa-vet.py` | Bám theo một vết và xóa nó trước khi làm nét |
| `tools\phong.py`, `loudness.py`, `narrate.py` | Tiếng phòng dưới các chỗ cắt (gọi từ code dựng phim của bạn), âm lượng chung (-16 LUFS), lồng tiếng |
| `tools\ghi.py`, `bo-edit-list.py` | Ghi file phim đúng yêu cầu của các nền tảng (gọi từ code của bạn); bỏ edit list của file cũ |
| `tools\say.py` | Đọc một câu bằng [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) (tự cài riêng) |

**Quay trong đêm:** [quay-dem/README.md](quay-dem/README.md). Viết danh sách cảnh, kiểm trước ban ngày, máy quay từ 22:00 đến 04:20, sáng có bản tóm tắt tiếng Việt.
Nếu card đang chạy một AI khác, chương trình tắt nó đi rồi bật lại sau khi quay.

**Phần nghe lại** (`nghe.py`) chạy trong Python riêng; `kiem-canh.py` chạy bằng `PY` và tự gọi nó:

```powershell
python -m venv ear\venv; ear\venv\Scripts\python.exe -m pip install sherpa-onnx numpy soundfile
```

## Số đo trên một máy

RTX 5060 Ti 16 GB, 480x864, 24 hình mỗi giây, 8 bước với LoRA tăng tốc 4 bước:

| | |
|---|---|
| Quay 124 hình (5,2 giây) | khoảng 110 giây |
| Quay 243 hình (10 giây) | khoảng 6 phút |
| Quay 362 hình (15 giây, dài nhất) | khoảng 11,5 phút |
| SeedVR2, 124 hình lên 1088x1920 | khoảng 6 phút |

Hai điều chúng tôi rút ra muộn. Trong một lần nghe mù (một người nghe, bốn câu), LoRA tăng tốc tính riêng bên cạnh model (`--bypass --lora 0.6`) được chọn hai câu,
còn cách thường là trộn vào model ở mức 0.8 thì không được câu nào, dù theo tính toán hai cách mạnh ngang nhau.
Và sáu lượt AI chấm hình đều xếp cuối bản mà người xem chọn đầu tiên. Máy chỉ nên loại bản lỗi, còn chọn bản hay là việc của người.

## Kiểm thử

Không dùng card, không cần bật ComfyUI, chỉ cần Python của nó và OpenCV. Bài thứ hai chạy 4 đến 7 phút.

```powershell
PY tools\thu\test_tools.py
```

```powershell
PY quay-dem\thu\test_dem.py
```

## Giấy phép

Code ở đây theo [giấy phép MIT](LICENSE). **Model không nằm trong đó.** Mỗi model có giấy phép riêng, có cái giới hạn ai được dùng và phim được dùng ở nước nào. Hãy đọc trước khi tải:
[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image), [SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2),
[RelayVSR](https://huggingface.co/Comfy-Org/RelayVSR), [RIFE](https://huggingface.co/Comfy-Org/Frame-Interpolation), [YuNet](https://huggingface.co/opencv/face_detection_yunet),
[SFace](https://huggingface.co/opencv/face_recognition_sface), [bộ nghe tiếng Việt](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-vi-int8-2025-04-20).
`deu.py` và `kiem_comfy.py` nạp code từ ComfyUI trên máy bạn, phần đó theo [giấy phép của ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE).

Hãy nói cho người xem biết phim làm bằng AI, và chỉ dùng mẫu giọng khi chủ giọng đồng ý.

Cảm ơn MiniMax, nhóm ComfyUI và Thefrizzy1, tác giả workflow mà `lam-lai-tieng.py` làm theo.

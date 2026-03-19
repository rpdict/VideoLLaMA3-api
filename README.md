# VideoLLaMA3 Gemini API

用 Python + FastAPI 模仿 Gemini API，底层默认模型是 `DAMO-NLP-SG/VideoLLaMA3-2B-Image`。

目前实现的是最常用的两个接口：

- `GET /v1beta/models`
- `POST /v1beta/models/{model}:generateContent`

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

如果你在 CUDA 环境下运行，建议提前安装和你本机匹配的 PyTorch。

## 2. 启动服务

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

可选环境变量：

```bash
set MODEL_NAME=DAMO-NLP-SG/VideoLLaMA3-2B-Image
set MAX_NEW_TOKENS=512
set TEMPERATURE=0.2
set TOP_P=0.9
```

## 3. Gemini 风格调用

### 列出模型

```bash
curl "http://127.0.0.1:8000/v1beta/models?key=dummy"
```

### 图片问答

把图片转成 base64 后，请求体按 Gemini 的 `contents -> parts` 组织。

```bash
curl -X POST "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy" ^
  -H "Content-Type: application/json" ^
  -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"请描述这张图片\"},{\"inlineData\":{\"mimeType\":\"image/jpeg\",\"data\":\"<BASE64_IMAGE>\"}}]}],\"generationConfig\":{\"temperature\":0.2,\"maxOutputTokens\":256}}"
```

也兼容这种模型路径写法：

```text
models/DAMO-NLP-SG/VideoLLaMA3-2B-Image
```

### 视频分析

视频支持两种传法：

- `inlineData`：直接传 base64 视频
- `fileData.fileUri`：传本地文件路径、`file://` 路径或网络 URL

你也可以额外传扩展字段：

- `videoConfig.fps`：抽帧频率
- `videoConfig.maxFrames`：最多送入模型的帧数（默认 `32`，用于控制内存）

PowerShell 里建议直接用 `curl.exe`，不要用 `curl` 别名，也不要用 `^` 续行。

```powershell
curl.exe -X POST "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy" `
  -H "Content-Type: application/json" `
  -d "{\"contents\":[{\"role\":\"user\",\"parts\":[{\"text\":\"请总结这个视频的主要内容\"},{\"fileData\":{\"mimeType\":\"video/mp4\",\"fileUri\":\"D:/data/demo.mp4\"}}]}],\"generationConfig\":{\"temperature\":0.2,\"maxOutputTokens\":256},\"videoConfig\":{\"fps\":1.0,\"maxFrames\":32}}"
```
或者
```powershell
curl.exe -sS -X POST "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy" -H "Content-Type: application/json" --data-binary "@D:\code\VideoLLaMA3-api\body.json" --max-time 420
```

或者直接用 PowerShell 原生方式：

```powershell
$body = @{
  contents = @(
    @{
      role = "user"
      parts = @(
        @{ text = "请总结这个视频的主要内容" },
        @{
          fileData = @{
            mimeType = "video/mp4"
            fileUri = "D:/data/demo.mp4"
          }
        }
      )
    }
  )
  generationConfig = @{
    temperature = 0.2
    maxOutputTokens = 256
  }
  videoConfig = @{
    fps = 1.0
  }
} | ConvertTo-Json -Depth 8

Invoke-RestMethod `
  -Method Post `
  -Uri "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy" `
  -ContentType "application/json" `
  -Body $body
```

## 4. Python 客户端示例

```python
import base64
import requests

with open("test.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode("utf-8")

payload = {
    "contents": [
        {
            "role": "user",
            "parts": [
                {"text": "请描述这张图片"},
                {
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": image_b64,
                    }
                },
            ],
        }
    ],
    "generationConfig": {
        "temperature": 0.2,
        "maxOutputTokens": 256,
    },
}

resp = requests.post(
    "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy",
    json=payload,
    timeout=600,
)
print(resp.json())
```

### Python 视频示例

```python
import requests

payload = {
    "contents": [
        {
            "role": "user",
            "parts": [
                {"text": "请总结这个视频的主要内容"},
                {
                    "fileData": {
                        "mimeType": "video/mp4",
                        "fileUri": "D:/data/demo.mp4",
                    }
                },
            ],
        }
    ],
    "generationConfig": {
        "temperature": 0.2,
        "maxOutputTokens": 256,
    },
    "videoConfig": {
        "fps": 1.0,
        "maxFrames": 32,
    },
}

resp = requests.post(
    "http://127.0.0.1:8000/v1beta/models/DAMO-NLP-SG/VideoLLaMA3-2B-Image:generateContent?key=dummy",
    json=payload,
    timeout=600,
)
print(resp.json())
```

## 5. 当前限制

- 目前只实现了 Gemini 的 `generateContent` 基础能力。
- `parts` 里支持 `text`、图片 `inlineData`、视频 `inlineData`、`fileData.fileUri`。
- 视频输入可通过 `videoConfig.fps` 和 `videoConfig.maxFrames` 控制抽帧与峰值内存。
- 还没实现流式输出、函数调用、多轮会话状态管理。
- 首次请求会下载并加载 Hugging Face 模型，耗时较长。

## 6. 参考

- Hugging Face 模型页: <https://huggingface.co/DAMO-NLP-SG/VideoLLaMA3-2B-Image>
- Transformers 文档: <https://huggingface.co/docs/transformers/main/en/model_doc/video_llama_3>

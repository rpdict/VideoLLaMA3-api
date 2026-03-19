import base64
import mimetypes
import os
import tempfile
import importlib.util
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

import torch
import transformers.image_utils as hf_image_utils
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor


MODEL_NAME = os.getenv("MODEL_NAME", "DAMO-NLP-SG/VideoLLaMA3-2B-Image")
DEFAULT_MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))
DEFAULT_TEMPERATURE = float(os.getenv("TEMPERATURE", "0.2"))
DEFAULT_TOP_P = float(os.getenv("TOP_P", "0.9"))
DEFAULT_VIDEO_FPS = float(os.getenv("VIDEO_FPS", "1"))
DEFAULT_VIDEO_MAX_FRAMES = int(os.getenv("VIDEO_MAX_FRAMES", "32"))
DEFAULT_VISION_MAX_TOKENS = int(os.getenv("VISION_MAX_TOKENS", "2048"))


app = FastAPI(title="Gemini-Compatible VideoLLaMA3 API", version="0.1.0")


class InlineData(BaseModel):
    mime_type: str = Field(alias="mimeType")
    data: str


class FileData(BaseModel):
    mime_type: str | None = Field(default=None, alias="mimeType")
    file_uri: str | None = Field(default=None, alias="fileUri")


class Part(BaseModel):
    text: str | None = None
    inline_data: InlineData | None = Field(default=None, alias="inlineData")
    file_data: FileData | None = Field(default=None, alias="fileData")


class Content(BaseModel):
    role: str
    parts: list[Part]


class GenerationConfig(BaseModel):
    temperature: float | None = None
    top_p: float | None = Field(default=None, alias="topP")
    max_output_tokens: int | None = Field(default=None, alias="maxOutputTokens")


class VideoConfig(BaseModel):
    fps: float | None = None
    max_frames: int | None = Field(default=None, alias="maxFrames")


class GenerateContentRequest(BaseModel):
    contents: list[Content]
    generation_config: GenerationConfig | None = Field(
        default=None, alias="generationConfig"
    )
    video_config: VideoConfig | None = Field(default=None, alias="videoConfig")


class ModelManager:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._lock = Lock()

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _model_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
        }
        if self.device == "cuda":
            kwargs["device_map"] = "auto"
            kwargs["dtype"] = (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            # flash-attn is optional and often unavailable on Windows.
            if importlib.util.find_spec("flash_attn") is not None:
                kwargs["attn_implementation"] = "flash_attention_2"
        else:
            kwargs["dtype"] = torch.float32
        return kwargs

    def load(self) -> tuple[Any, Any]:
        if self._model is None or self._processor is None:
            with self._lock:
                if self._model is None or self._processor is None:
                    _ensure_transformers_compat()
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        **self._model_kwargs(),
                    )
                    self._processor = AutoProcessor.from_pretrained(
                        self.model_name,
                        trust_remote_code=True,
                    )
                    image_processor = getattr(self._processor, "image_processor", None)
                    if image_processor is not None and hasattr(image_processor, "max_tokens"):
                        image_processor.max_tokens = DEFAULT_VISION_MAX_TOKENS
                    if self.device == "cpu":
                        self._model.to("cpu")
        return self._model, self._processor


manager = ModelManager(MODEL_NAME)


def _ensure_transformers_compat() -> None:
    # VideoLLaMA3 remote processor imports VideoInput from transformers.image_utils.
    # Some installed transformers versions do not export this symbol.
    if not hasattr(hf_image_utils, "VideoInput"):
        hf_image_utils.VideoInput = Any


def _decode_image(part: Part) -> Image.Image:
    if part.inline_data is None:
        raise HTTPException(status_code=400, detail="Missing inlineData payload.")
    try:
        raw = base64.b64decode(part.inline_data.data)
        image = Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid inlineData: {exc}") from exc
    return image


def _guess_suffix_from_mime(mime_type: str | None) -> str:
    if not mime_type:
        return ".bin"
    suffix = mimetypes.guess_extension(mime_type.split(";")[0].strip())
    return suffix or ".bin"


def _materialize_inline_video(part: Part) -> str:
    if part.inline_data is None:
        raise HTTPException(status_code=400, detail="Missing inlineData payload.")

    suffix = _guess_suffix_from_mime(part.inline_data.mime_type)
    try:
        raw = base64.b64decode(part.inline_data.data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid video inlineData: {exc}") from exc

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        temp_file.write(raw)
        temp_file.flush()
    finally:
        temp_file.close()
    return temp_file.name


def _normalize_file_uri(file_uri: str) -> str:
    if file_uri.startswith("file://"):
        return file_uri[7:]
    return file_uri


def _convert_file_data(part: Part) -> dict[str, Any]:
    if part.file_data is None or not part.file_data.file_uri:
        raise HTTPException(status_code=400, detail="fileData.fileUri is required.")

    file_uri = _normalize_file_uri(part.file_data.file_uri)
    mime = (part.file_data.mime_type or "").lower()
    inferred_mime, _ = mimetypes.guess_type(file_uri)
    effective_mime = mime or (inferred_mime or "").lower()

    if effective_mime.startswith("image/"):
        return {"type": "image", "image": {"image_path": file_uri}}
    if effective_mime.startswith("video/"):
        return {"type": "video", "video": {"video_path": file_uri}}

    if file_uri.startswith(("http://", "https://")):
        lower_uri = file_uri.lower()
        if lower_uri.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")):
            return {"type": "image", "image": {"image_path": file_uri}}
        if lower_uri.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")):
            return {"type": "video", "video": {"video_path": file_uri}}
    else:
        suffix = Path(file_uri).suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
            return {"type": "image", "image": {"image_path": file_uri}}
        if suffix in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
            return {"type": "video", "video": {"video_path": file_uri}}

    raise HTTPException(
        status_code=400,
        detail="Unsupported fileData type. Provide an image/video mimeType or a recognizable file extension.",
    )


def _to_videollama_conversation(
    contents: list[Content],
) -> tuple[list[dict[str, Any]], list[str]]:
    conversation: list[dict[str, Any]] = []
    temp_paths: list[str] = []
    for item in contents:
        role = "assistant" if item.role == "model" else item.role
        converted_parts: list[dict[str, Any]] = []
        for part in item.parts:
            if part.text is not None:
                converted_parts.append({"type": "text", "text": part.text})
                continue
            if part.inline_data is not None:
                mime = part.inline_data.mime_type.lower()
                if not mime.startswith("image/"):
                    if mime.startswith("video/"):
                        temp_path = _materialize_inline_video(part)
                        temp_paths.append(temp_path)
                        converted_parts.append(
                            {"type": "video", "video": {"video_path": temp_path}}
                        )
                        continue
                    raise HTTPException(
                        status_code=400,
                        detail=f"Only image/video inlineData is supported, got {mime}.",
                    )
                converted_parts.append({"type": "image", "image": _decode_image(part)})
                continue
            if part.file_data is not None:
                converted_parts.append(_convert_file_data(part))
                continue
            raise HTTPException(
                status_code=400,
                detail="Each part must contain text, inlineData, or fileData.",
            )
        conversation.append({"role": role, "content": converted_parts})
    return conversation, temp_paths


def _normalize_model_name(model_name: str) -> str:
    if model_name.startswith("models/"):
        return model_name.split("/", 1)[1]
    return model_name


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/v1beta/models")
def list_models(key: str | None = Query(default=None)) -> dict[str, Any]:
    _ = key
    return {
        "models": [
            {
                "name": f"models/{MODEL_NAME}",
                "baseModelId": MODEL_NAME,
                "version": "custom",
                "displayName": "VideoLLaMA3 2B Image",
                "description": "Gemini-compatible wrapper around VideoLLaMA3.",
                "inputTokenLimit": 32768,
                "outputTokenLimit": 2048,
                "supportedGenerationMethods": ["generateContent"],
            }
        ]
    }


@app.post("/v1beta/models/{model_name:path}:generateContent")
def generate_content(
    model_name: str,
    request: GenerateContentRequest,
    key: str | None = Query(default=None),
) -> dict[str, Any]:
    _ = key
    normalized = _normalize_model_name(model_name)
    if normalized != MODEL_NAME:
        raise HTTPException(
            status_code=404,
            detail=f"Model {model_name} not found. Available model: models/{MODEL_NAME}",
        )

    model, processor = manager.load()
    conversation, temp_paths = _to_videollama_conversation(request.contents)

    generation_config = request.generation_config or GenerationConfig()
    video_config = request.video_config or VideoConfig()
    max_new_tokens = generation_config.max_output_tokens or DEFAULT_MAX_NEW_TOKENS
    temperature = generation_config.temperature
    if temperature is None:
        temperature = DEFAULT_TEMPERATURE
    top_p = generation_config.top_p
    if top_p is None:
        top_p = DEFAULT_TOP_P
    fps = video_config.fps or DEFAULT_VIDEO_FPS
    max_frames = video_config.max_frames or DEFAULT_VIDEO_MAX_FRAMES
    if max_frames < 1:
        raise HTTPException(status_code=400, detail="videoConfig.maxFrames must be >= 1.")

    try:
        try:
            try:
                inputs = processor(
                    conversation=conversation,
                    return_tensors="pt",
                    fps=fps,
                    max_frames=max_frames,
                )
            except TypeError:
                inputs = processor(
                    conversation=conversation,
                    return_tensors="pt",
                )
        except Exception:
            try:
                inputs = processor.apply_chat_template(
                    conversation,
                    fps=fps,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except TypeError:
                inputs = processor.apply_chat_template(
                    conversation,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to prepare model inputs: {exc}",
                ) from exc

        if hasattr(inputs, "to"):
            if manager.device == "cuda":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to("cpu")
        model_dtype = getattr(model, "dtype", None)
        if model_dtype is not None:
            for key, value in list(inputs.items()):
                if isinstance(value, torch.Tensor) and torch.is_floating_point(value):
                    inputs[key] = value.to(dtype=model_dtype)

        do_sample = temperature > 0

        generate_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            generate_kwargs["top_p"] = top_p

        with torch.inference_mode():
            output_ids = model.generate(**generate_kwargs)

        prompt_length = inputs["input_ids"].shape[1]
        if output_ids.shape[1] > prompt_length:
            generated_ids = output_ids[:, prompt_length:]
        else:
            generated_ids = output_ids
        response_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
    finally:
        for temp_path in temp_paths:
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    return {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": response_text}],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": int(prompt_length),
            "candidatesTokenCount": int(generated_ids.shape[1]),
            "totalTokenCount": int(output_ids.shape[1]),
        },
        "modelVersion": MODEL_NAME,
        "videoMetadata": {
            "fps": fps,
            "maxFrames": int(max_frames),
            "visionMaxTokens": int(DEFAULT_VISION_MAX_TOKENS),
        },
    }

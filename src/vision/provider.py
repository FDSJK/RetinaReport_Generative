from typing import Protocol
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from src.utils.image_utils import encode_image_base64


class VisionModelProvider(Protocol):
    def analyze(self, image_paths: list[str], prompt: str) -> str: ...


class CloudVisionProvider:
    def __init__(self, model: str, model_provider: str, temperature: float = 0.3):
        self._model = init_chat_model(model, model_provider=model_provider)
        self._model.temperature = temperature

    def analyze(self, image_paths: list[str], prompt: str) -> str:
        content_blocks = [{"type": "text", "text": prompt}]
        for path in image_paths:
            b64 = encode_image_base64(path)
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        message = HumanMessage(content=content_blocks)
        response = self._model.invoke([message])
        return response.content


class LocalVisionProvider:
    def __init__(self, model: str, base_url: str, api_key: str, temperature: float = 0.3):
        self._model = init_chat_model(
            model,
            model_provider="openai",
            base_url=base_url,
            api_key=api_key,
        )
        self._model.temperature = temperature

    def analyze(self, image_paths: list[str], prompt: str) -> str:
        content_blocks = [{"type": "text", "text": prompt}]
        for path in image_paths:
            b64 = encode_image_base64(path)
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        message = HumanMessage(content=content_blocks)
        response = self._model.invoke([message])
        return response.content


def create_vision_provider(config: dict) -> VisionModelProvider:
    vision_cfg = config["vision"]
    provider_type = vision_cfg["provider"]
    if provider_type == "cloud":
        cloud = vision_cfg["cloud"]
        return CloudVisionProvider(
            model=cloud["model"],
            model_provider=cloud["model_provider"],
            temperature=cloud.get("temperature", 0.3)
        )
    elif provider_type == "local":
        local = vision_cfg["local"]
        return LocalVisionProvider(
            model=local["model"],
            base_url=local["base_url"],
            api_key=local["api_key"],
            temperature=local.get("temperature", 0.3)
        )
    else:
        raise ValueError(f"Unknown vision provider type: {provider_type}")

from typing import Protocol, Any
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from src.utils.image_utils import encode_image_base64


class VisionModelProvider(Protocol):
    def analyze(self, image_paths: list[str], system_prompt: str, user_prompt: str,
                response_format: Any = None) -> Any: ...


class CloudVisionProvider:
    def __init__(self, model: str, model_provider: str, temperature: float = 0.3,
                 base_url: str | None = None, api_key: str | None = None):
        kwargs = {}
        if base_url:
            kwargs["base_url"] = base_url
        if api_key:
            kwargs["api_key"] = api_key
        self._model = init_chat_model(model, model_provider=model_provider, **kwargs)
        self._model.temperature = temperature

    def analyze(self, image_paths: list[str], system_prompt: str, user_prompt: str,
                response_format=None) -> Any:
        content_blocks = [{"type": "text", "text": user_prompt}]
        for path in image_paths:
            b64 = encode_image_base64(path)
            extension = path.split('.')[-1].lower()
            mime_type = "image/jpeg" if extension in ["jpg", "jpeg"] else f"image/{extension}"
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64}"}
            })
        user_message = HumanMessage(content=content_blocks)
        message = [
            {"role": "system", "content": system_prompt},
            user_message
        ]
        if response_format:
            model = self._model.with_structured_output(response_format)
        else:
            model = self._model
        response = model.invoke(message)
        return response if response_format else response.content


# class LocalVisionProvider:
#     def __init__(self, model: str, base_url: str, api_key: str, temperature: float = 0.3):
#         self._model = init_chat_model(
#             model,
#             model_provider="openai",
#             base_url=base_url,
#             api_key=api_key,
#         )
#         self._model.temperature = temperature

#     def analyze(self, image_paths: list[str], prompt: str) -> str:
#         content_blocks = [{"type": "text", "text": prompt}]
#         for path in image_paths:
#             b64 = encode_image_base64(path)
#             content_blocks.append({
#                 "type": "image_url",
#                 "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
#             })
#         message = HumanMessage(content=content_blocks)
#         response = self._model.invoke([message])
#         return response.content


def create_vision_provider(config: dict) -> VisionModelProvider:
    vision_cfg = config["vision"]
    provider_type = vision_cfg["provider"]
    if provider_type == "cloud":
        cloud = vision_cfg["cloud"]
        return CloudVisionProvider(
            model=cloud["model"],
            model_provider=cloud["model_provider"],
            temperature=cloud.get("temperature", 0.3),
            base_url=cloud.get("base_url"),
            api_key=cloud.get("api_key"),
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

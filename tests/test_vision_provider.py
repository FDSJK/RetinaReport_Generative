import pytest
from unittest.mock import patch, MagicMock
from src.vision.provider import create_vision_provider, CloudVisionProvider, LocalVisionProvider


def test_create_vision_provider_cloud():
    config = {
        "vision": {
            "provider": "cloud",
            "cloud": {"model": "deepseek-chat", "model_provider": "deepseek"},
            "local": {"model": "qwen2-vl-7b", "base_url": "http://localhost:11434/v1", "api_key": "ollama"}
        }
    }
    provider = create_vision_provider(config)
    assert isinstance(provider, CloudVisionProvider)


def test_create_vision_provider_local():
    config = {
        "vision": {
            "provider": "local",
            "cloud": {"model": "deepseek-chat", "model_provider": "deepseek"},
            "local": {"model": "qwen2-vl-7b", "base_url": "http://localhost:11434/v1", "api_key": "ollama"}
        }
    }
    provider = create_vision_provider(config)
    assert isinstance(provider, LocalVisionProvider)


@patch("src.vision.provider.encode_image_base64", return_value="ZmFrZWJhc2U2NA==")
@patch("src.vision.provider.init_chat_model")
def test_cloud_provider_analyze_returns_string(mock_init, mock_encode):
    mock_model = MagicMock()
    mock_model.invoke.return_value = MagicMock(content="右眼后极部可见散在出血点")
    mock_init.return_value = mock_model

    provider = CloudVisionProvider(
        model="deepseek-chat",
        model_provider="deepseek",
        temperature=0.3
    )
    result = provider.analyze(["/fake/path.jpg"], "描述图像")
    assert isinstance(result, str)
    assert "出血" in result

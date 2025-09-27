from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy.proxy_server import UserAPIKeyAuth, DualCache
from typing import Literal, Optional

class ThinkHeaderCallback(CustomLogger):
    def __init__(self):
        pass

    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict,
        call_type: Literal[
            "completion",
            "text_completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
        ]
    ):
        # Check if messages contain the word "think"
        messages = data.get("messages", [])
        contains_think = False

        for message in messages:
            if isinstance(message, dict) and "content" in message:
                content = message["content"]
                if isinstance(content, str) and "think" in content.lower():
                    contains_think = True
                    break

        # Add header if "think" is found
        if contains_think:
            if "extra_headers" not in data:
                data["extra_headers"] = {}
            data["extra_headers"]["X-Enable-Thinking"] = "true"

        return data

proxy_handler_instance = ThinkHeaderCallback()
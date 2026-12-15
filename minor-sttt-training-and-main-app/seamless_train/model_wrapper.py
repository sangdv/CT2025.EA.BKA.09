import torch
from transformers import SeamlessM4TForSpeechToText, SeamlessM4TProcessor

class StatedSeamlessM4TForSpeechToText(SeamlessM4TForSpeechToText):
    def generate(
        self,
        input_features=None,
        tgt_lang=None,
        generation_config=None,
        logits_processor=None,
        stopping_criteria=None,
        prefix_allowed_tokens_fn=None,
        synced_gpus=False,
        **kwargs,
    ):
        if not tgt_lang:
            tgt_lang = getattr(self.generation_config, "tgt_lang", None)
        return super().generate(
            input_features=input_features,
            tgt_lang=tgt_lang,
            generation_config=generation_config,
            logits_processor=logits_processor,
            stopping_criteria=stopping_criteria,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            synced_gpus=synced_gpus,
            **kwargs,
        )

def build_processor_and_model(model_name: str, tgt_lang: str, max_new_tokens: int, device: str | None = None):
    processor = SeamlessM4TProcessor.from_pretrained(model_name)
    processor.tokenizer.tgt_lang = tgt_lang

    model = StatedSeamlessM4TForSpeechToText.from_pretrained(model_name)
    model.generation_config.max_new_tokens = max_new_tokens
    model.generation_config.tgt_lang = tgt_lang

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    return processor, model, dev

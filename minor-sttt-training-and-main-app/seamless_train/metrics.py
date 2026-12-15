import jiwer
import sacrebleu
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vieth_data import clean_text  # noqa: E402

def build_metrics(processor):
    pad_id = processor.tokenizer.pad_token_id

    def compute_metrics(pred):
        # pred.predictions là token ids khi predict_with_generate=True
        pred_ids = pred.predictions
        pred_ids[pred_ids == -100] = pad_id
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = pad_id

        # Decode toàn bộ để lấy chuỗi
        pred_str_full = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str_full = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        # BLEU / chrF / WER trên TOÀN BỘ tập dev, cùng chuẩn hoá với whisper
        preds = [clean_text(s) for s in pred_str_full]
        refs = [clean_text(s) for s in label_str_full]
        return {
            "bleu": sacrebleu.corpus_bleu(preds, [refs]).score,
            "chrf": sacrebleu.corpus_chrf(preds, [refs]).score,
            "wer": 100 * jiwer.wer(refs, [p or "<empty>" for p in preds]),
        }

    return compute_metrics
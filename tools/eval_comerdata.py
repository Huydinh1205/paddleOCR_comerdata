"""
Evaluate PaddleOCR accuracy on ComerData (Japanese OCR dataset).
Metrics: CER (Character Error Rate), Character Accuracy, Exact Match Rate
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")

from paddleocr import PaddleOCR
from tqdm import tqdm


def edit_distance(s1, s2):
    """Levenshtein distance between two strings."""
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            if s1[i - 1] == s2[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def load_ground_truth(caption_path):
    """
    Parse caption.txt: each line is `image_id char1 char2 ...`
    Returns dict: {image_id: text_without_spaces}
    """
    gt = {}
    with open(caption_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                img_id = parts[0]
                text = "".join(parts[1:])  # join characters, remove spaces
                gt[img_id] = text
    return gt


def run_evaluation(data_dir, split="test", max_samples=None, lang="japan"):
    caption_path = os.path.join(data_dir, split, "caption.txt")
    img_dir = os.path.join(data_dir, split, "img")

    print(f"Loading ground truth from {caption_path}...")
    gt = load_ground_truth(caption_path)

    img_ids = sorted(gt.keys())
    if max_samples:
        img_ids = img_ids[:max_samples]

    print(f"Total samples: {len(img_ids)} | Lang: {lang}")
    print("Initializing PaddleOCR...")

    ocr = PaddleOCR(lang=lang)

    total_chars = 0
    total_edit_dist = 0
    exact_matches = 0
    errors = 0

    results_log = []

    for img_id in tqdm(img_ids, desc="Evaluating"):
        # Support both .bmp and .jpg extensions
        img_path = None
        for ext in [".bmp", ".jpg", ".png", ".jpeg"]:
            p = os.path.join(img_dir, img_id + ext)
            if os.path.exists(p):
                img_path = p
                break

        if img_path is None:
            errors += 1
            continue

        gt_text = gt[img_id]

        try:
            pred_parts = list(ocr.predict(img_path))
            pred_texts = []
            for r in pred_parts:
                pred_texts.extend(r.get("rec_texts", []))
            pred_text = "".join(t for t in pred_texts if t)
        except Exception as e:
            pred_text = ""
            errors += 1

        dist = edit_distance(gt_text, pred_text)
        total_edit_dist += dist
        total_chars += len(gt_text)
        if pred_text == gt_text:
            exact_matches += 1

        results_log.append({
            "id": img_id,
            "gt": gt_text,
            "pred": pred_text,
            "dist": dist,
            "gt_len": len(gt_text),
        })

    # Summary
    cer = total_edit_dist / total_chars if total_chars > 0 else 1.0
    char_acc = 1.0 - cer
    exact_rate = exact_matches / len(img_ids) if img_ids else 0.0

    print("\n" + "=" * 60)
    print(f"  EVALUATION RESULTS ({split} set, {len(img_ids)} samples)")
    print("=" * 60)
    print(f"  Character Error Rate (CER):   {cer * 100:.2f}%")
    print(f"  Character Accuracy:           {char_acc * 100:.2f}%")
    print(f"  Exact Match Rate:             {exact_rate * 100:.2f}%")
    print(f"  Total characters (GT):        {total_chars}")
    print(f"  Total edit distance:          {total_edit_dist}")
    print(f"  Errors (skipped):             {errors}")
    print("=" * 60)

    # Show worst 5 and best 5
    results_log.sort(key=lambda x: x["dist"] / max(x["gt_len"], 1), reverse=True)
    print("\nTop 5 worst predictions:")
    for r in results_log[:5]:
        print(f"  [{r['id']}] GT: {r['gt'][:40]} | PRED: {r['pred'][:40]} | dist={r['dist']}")

    results_log_correct = [r for r in results_log if r["dist"] == 0]
    print(f"\nSample correct predictions ({min(5, len(results_log_correct))} shown):")
    for r in results_log_correct[:5]:
        print(f"  [{r['id']}] {r['gt']}")

    return {"cer": cer, "char_acc": char_acc, "exact_rate": exact_rate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="/Users/huydinh/Desktop/ComerData")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--max_samples", type=int, default=200,
                        help="Number of samples to evaluate (None = all)")
    parser.add_argument("--lang", default="japan")
    args = parser.parse_args()

    run_evaluation(args.data_dir, args.split, args.max_samples, args.lang)

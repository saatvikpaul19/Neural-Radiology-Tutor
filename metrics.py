
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def compute_multilabel_metrics(y_true, y_prob, threshold=0.5):
    """
    y_true: [N,L] 0/1
    y_prob: [N,L] logits or probs
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_prob.max() > 1.0 or y_prob.min() < 0.0:
        y_prob = 1 / (1 + np.exp(-y_prob))

    y_pred = (y_prob >= threshold).astype(int)

    aucs = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            try:
                aucs.append(roc_auc_score(y_true[:, j], y_prob[:, j]))
            except ValueError:
                pass
    macro_auc = float(np.mean(aucs)) if aucs else 0.0

    micro_f1 = f1_score(y_true.ravel(), y_pred.ravel())
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    micro_prec, micro_rec, _, _ = precision_recall_fscore_support(
        y_true.ravel(), y_pred.ravel(), average="binary"
    )

    return {
        "macro_auc": macro_auc,
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
        "micro_precision": float(micro_prec),
        "micro_recall": float(micro_rec),
    }


def compute_bleu(references, hypotheses):
    smoothie = SmoothingFunction().method4
    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_tok = ref.split()
        hyp_tok = hyp.split()
        if not hyp_tok:
            scores.append(0.0)
        else:
            scores.append(sentence_bleu([ref_tok], hyp_tok,
                                        smoothing_function=smoothie))
    return float(np.mean(scores)) if scores else 0.0


def _lcs(a, b):
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m):
        for j in range(n):
            if a[i] == b[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])
    return dp[m][n]


def compute_rouge_l(references, hypotheses):
    scores = []
    for ref, hyp in zip(references, hypotheses):
        ref_tok = ref.split()
        hyp_tok = hyp.split()
        if not ref_tok or not hyp_tok:
            scores.append(0.0)
            continue
        lcs_len = _lcs(ref_tok, hyp_tok)
        prec = lcs_len / len(hyp_tok)
        rec = lcs_len / len(ref_tok)
        if prec + rec == 0:
            scores.append(0.0)
        else:
            scores.append(2 * prec * rec / (prec + rec))
    return float(np.mean(scores)) if scores else 0.0

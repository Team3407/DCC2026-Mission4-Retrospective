"""Macro-F1 exactly as the PDF defines it: per-class F1 over binarised call labels, then plain mean."""
import numpy as np

SYMPTOMS = ["고열", "구토", "두통", "복통", "어지러움", "열상", "오심", "전신쇠약", "호흡곤란"]


def binarize(list_of_sets, classes):
    """라벨 집합 목록을 클래스 순서에 따른 0/1 행렬로 변환한다.
    반환 배열의 모양은 [샘플 수, 클래스 수]이며 자료형은 int8이다."""
    y = np.zeros((len(list_of_sets), len(classes)), np.int8)
    for i, s in enumerate(list_of_sets):
        for j, c in enumerate(classes):
            if c in s:
                y[i, j] = 1
    return y


def macro_f1(y_true, y_pred, per_class=False):
    """클래스별 F1의 산술평균인 Macro-F1을 계산한다.
    per_class가 참이면 평균과 클래스별 점수를 함께 반환하며, 분모가 0인 클래스의 F1은 0으로 둔다."""
    tp = (y_true & y_pred).sum(0)
    fp = ((1 - y_true) & y_pred).sum(0)
    fn = (y_true & (1 - y_pred)).sum(0)
    f1 = np.where(2 * tp + fp + fn == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1))
    return (f1.mean(), f1) if per_class else f1.mean()


def demo():
    """Macro-F1을 무작위 사례와 문제 PDF 예제로 검증해 결과를 출력한다."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    for _ in range(20):
        yt = rng.integers(0, 2, (50, 9)).astype(np.int8)
        yp = rng.integers(0, 2, (50, 9)).astype(np.int8)
        assert abs(macro_f1(yt, yp) - f1_score(yt, yp, average="macro", zero_division=0)) < 1e-9

    # The worked example from the problem PDF p.10 (4 calls, 3 symptom classes).
    # Note C3: an empty truth AND an empty prediction is a legal row.
    classes = ["화상", "골절", "기타"]
    true = [{"화상", "기타"}, {"골절"}, set(), {"화상"}]
    pred = [{"화상", "골절"}, {"골절"}, set(), {"기타"}]
    m, f1 = macro_f1(binarize(true, classes), binarize(pred, classes), per_class=True)
    assert np.allclose(f1, [2 / 3, 2 / 3, 0.0], atol=5e-3), f1   # PDF: 0.67, 0.67, 0.00
    assert abs(m - 0.44) < 5e-3, m                               # PDF: 0.44
    assert macro_f1(np.zeros((2, 2), np.int8), np.zeros((2, 2), np.int8)) == 0.0
    print(f"metric ok: PDF p.10 example reproduced (macro {m:.4f}), matches sklearn on 20 random cases")


if __name__ == "__main__":
    demo()

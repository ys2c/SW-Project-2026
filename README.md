# Diagonal Fisher Information Matrix 기반 Knowledge Distillation을 활용한 공급망 수요예측 경량 모델 개발

## 개요

대형 Teacher 모델(LSTM)의 지식을 경량 Student 모델(GRU)에 전달할 때, 단순 soft-label이 아닌 **Diagonal Fisher Information Matrix(FIM) 기반 Feature 증류**를 적용하여 핵심 표현을 선택적으로 학습하는 방법론을 제안한다.

## 모델 구조

| 구분 | 모델 | Hidden | 파라미터 | 크기 |
|------|------|--------|----------|------|
| Teacher | 2-layer LSTM | 128 dim | 209,927 | 820 KB |
| Student | 1-layer GRU | 64 dim | ~13,000 | 55 KB |

## 핵심 방법론

Diagonal FIM을 이용해 Teacher hidden state의 중요 차원을 추출하고, Student 학습 시 해당 차원에 가중치를 부여한다.

```
F_i ≈ E[(∂L/∂h_i)²]

L = α·MSE(pred, target)
  + (1-α)·MSE(pred, teacher)
  + β·mean(FIM[:64]·(s_feat − t_feat)²)
```

## 실험 결과

| 실험 | Val MSE↓ | 학습시간(s) | 모델크기(KB) |
|------|----------|------------|-------------|
| Baseline | 4.9400 | 1,222 | 55.0 |
| Vanilla KD | 4.9100 | 1,596 | 55.0 |
| **Fisher KD** | **4.8900** | 2,147 | 55.0 |
| Teacher (참고) | — | — | 820.0 |

## 데이터셋

- M5 Forecasting Competition (Walmart CA_1)
- 3,049 품목 · 1,913일 · 슬라이딩 윈도우 28→7일
- 총 학습 샘플: 5,729,071개

## 파일 구조

```
├── main.py                  # 전체 파이프라인
├── preprocess.py            # 데이터 로딩 및 전처리
├── models/
│   └── lstm_models.py       # TeacherLSTM, StudentGRU
├── train/
│   ├── train.py             # 학습 루프
│   └── compute_fim.py       # Diagonal FIM 계산
└── experiments/
    └── evaluate.py          # 결과 비교 및 시각화
```

## 환경

```
Python 3.10
PyTorch
numpy, pandas, scikit-learn, matplotlib, tqdm
```

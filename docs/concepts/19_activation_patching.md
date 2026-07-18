# Unit #6.3 — 개입 실험: logit lens · activation patching · attention knockout (개념 · 완전판)

> 로드맵 유닛 #6.3의 개념 본문. 읽고 이해하는 문서. 수식은 LaTeX로 표기한다.
> 표기: 행렬곱은 인접 표기(예: $QK^\top$), $^\top$ = 전치, $\sum_k$ = k에 대한 합.
> 선수: #6 유도헤드(attention 패턴, QK/OV 회로), #2a FFN(key-value memory 관점), #1 역전파(계산그래프 직관).

---

## 0. 이 유닛에서 답할 질문

#6에서 유도헤드가 형성되는 걸 attention 히트맵으로 "봤다". 그런데 이건 **상관(correlation)** 관찰이다 — "이 헤드가 이 토큰에 주목하더라"는 사실이, "이 헤드가 최종 예측에 실제로 인과적 기여를 했다"를 보장하지 않는다.

이 유닛의 질문: **"이 예측에 실제로 어떤 컴포넌트(레이어·위치·헤드)가 인과적으로 기여했는가?"** — 관찰이 아니라 **개입(intervention)**으로 답한다. 그리고 그 개입 실험은 #6.5에서 "그 컴포넌트 안의 어떤 의미 단위(feature)가 기여했는가"로 이어지는 다리다.

---

## 1. 왜 attention 패턴만으로는 부족한가 (상관 vs 인과)

### 직관
attention weight가 높다고 정보가 실제로 전달됐다는 보장이 없다. attention이 실제로 residual stream에 넘기는 값은 weight뿐 아니라 value 벡터에도 달려 있다:

$$
\text{Attn\_output}_i = \sum_j \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)_{ij} V_j
$$

- weight(softmax 항)가 0.9로 높아도 $V_j$가 거의 0 벡터면 실제로 전달되는 정보는 거의 없다.
- 반대로 weight가 0.1로 낮아도 $V_j$가 residual stream의 지배적 방향이면 결과에 큰 영향을 줄 수 있다.

### 숫자 예제
헤드 두 개를 비교하자(스칼라로 단순화, $d_k=1$ 취급):

- 헤드 A: $\text{weight}=0.9,\ V=0.01$ → 기여 $= 0.9 \times 0.01 = 0.009$
- 헤드 B: $\text{weight}=0.1,\ V=5.0$ → 기여 $= 0.1 \times 5.0 = 0.5$

attention 히트맵만 보면 헤드 A가 "더 중요해 보이지만", 실제 residual stream에 넘어가는 기여는 헤드 B가 훨씬 크다. 히트맵은 헤드 A를 더 밝게 칠하고 헤드 B는 어둡게 칠할 텐데, 이게 오독을 만든다.

### 왜
"correlation is not causation"의 mech-interp 버전이다. attention 시각화는 **모델이 어디를 보는지**는 알려주지만 **그게 예측에 얼마나 영향을 주는지**는 알려주지 않는다. 인과 기여를 알려면 실제로 그 값을 바꿔보고 결과가 바뀌는지 관찰해야 한다 — 이게 이 유닛 전체의 방법론이다.

---

## 2. 배경: residual stream = 정보가 누적되는 고속도로

디코더 블록은 각 레이어가 residual stream에 **더하는(additive)** 구조다:

$$
x_{l+1} = x_l + \text{Attn}_l(x_l) + \text{FFN}_l\big(x_l + \text{Attn}_l(x_l)\big)
$$

> 참고: 위 식은 개념 전달을 위해 LayerNorm을 생략한 단순화된 표기다. 실제 pre-LN 블록은 $x_{l+1} = x_l + \text{Attn}_l(\text{LN}(x_l)) + \text{FFN}_l\big(\text{LN}(x_l + \text{Attn}_l(\text{LN}(x_l)))\big)$ 처럼 각 서브레이어 입력 앞에 LayerNorm이 적용된다.

- 각 레이어는 residual stream을 **읽어서(query)** 계산하고, 결과를 **더해서(write)** 다음 레이어로 넘긴다.
- 최종 unembedding은 $\text{logits} = W_U \, \text{LN}_{\text{final}}(x_L)$ — 즉 최종 레이어의 residual만 unembed한다.

하지만 residual stream이 누적식(additive)이라는 성질 때문에, **중간 레이어의 residual도 이미 부분적으로 "정답 방향"을 가리키고 있을 수 있다**. 이게 다음 절 logit lens의 근거다.

---

## 3. Logit Lens — 예측이 층을 지나며 어떻게 형성되는가

### 직관
최종 레이어에서만 unembed하지 말고, **중간 레이어 l의 residual $x_l$에도 똑같이 unembed를 적용**해서 "만약 여기서 예측을 멈췄다면 모델이 뭐라고 답했을까"를 층마다 본다.

### 평문 수식

$$
\text{logits}_l = W_U \, \text{LN}_{\text{final}}(x_l), \qquad l = 0, 1, \dots, L
$$

$$
\text{prob}_l = \text{softmax}(\text{logits}_l)
$$

$$
\text{rank}_l(\text{token}) = \text{prob}_l\text{에서 token의 확률 순위}
$$

(위 세 식 모두 모든 중간 레이어 $l$에 동일하게 적용한다.)

$\text{LN}_{\text{final}}$과 $W_U$는 원래 최종 레이어 전용으로 학습된 것을 **중간 레이어에 재사용**한다는 점이 이 방법의 핵심 트릭이자 한계다.

### 숫자 예제
"The capital of France is ___" 를 미니GPT(12층 가정)에 넣고 각 층에서 "Paris" 토큰의 순위를 본다고 하자:

- layer 0 (임베딩 직후): $\text{rank}(\text{Paris}) = 500$위
- layer 4: $\text{rank}(\text{Paris}) = 50$위
- layer 8: $\text{rank}(\text{Paris}) = 3$위
- layer 11 (최종): $\text{rank}(\text{Paris}) = 1$위

순위가 층을 지나며 단조적으로 좋아지는 궤적을 관찰할 수 있다. 유도헤드 과제([A][B]...[A]→[B])에서는 유도헤드가 자리한 레이어를 지나는 순간 정답 토큰의 logit이 **급격히** 뛰는 패턴이 나타난다 — #6의 "loss 곡선 phase change"가 개별 예측 단위에서는 "logit lens 궤적의 급상승"으로 보인다.

### 왜, 그리고 한계 (hand-waving 없이)
- 왜 작동하나: residual stream이 누적식이라, 후반 레이어들이 "이미 어느 정도 맞는 방향"을 조금씩 더 정렬시켜 가는 구조이기 때문이다.
- 정직한 한계: 중간 레이어 residual의 스케일·분포 통계(평균·분산)는 $\text{LN}_{\text{final}}$이 원래 맞추기로 학습된 최종 레이어 통계와 다르다. 그래서 logit lens가 뽑아내는 "확률"은 **정량적으로 정확한 확률이 아니라 방향성 진단 도구**로 써야 한다. (Tuned lens처럼 레이어별로 별도의 affine 변환을 학습해 이 왜곡을 보정하는 개선판도 있다 — 이 문서에서는 원조 logit lens까지만 다룬다.)

---

## 4. Activation Patching / Causal Tracing — 진짜 개입

### 배경 설정
두 번의 실행을 준비한다:
- **clean run**: 모델이 정답을 맞히는 정상 입력. 모든 레이어·위치의 activation을 캐시해 둔다.
- **corrupted run**: 정답을 못 맞히게 입력의 일부를 바꾼 실행(예: 핵심 토큰 하나를 다른 토큰으로 교체).

### 평문 수식
$L_{\text{clean}}$ = 정답 토큰의 logit (clean run, 높음 — 정답을 맞힘)
$L_{\text{corrupt}}$ = 정답 토큰의 logit (corrupt run, 낮음 — 정답을 못 맞힘)

```
patch(layer=l, position=p):
    corrupt run을 다시 돌리되, activation[l, p]만 clean run에서 캐시해둔 값으로 교체
    → L_patch = 그 결과로 나온 정답 토큰 logit
```

인과 기여도(정규화된 회복율):

$$
\text{effect}(l, p) = \frac{L_{\text{patch}} - L_{\text{corrupt}}}{L_{\text{clean}} - L_{\text{corrupt}}}
$$

$\text{effect} = 0$이면 그 (레이어, 위치)는 회복에 아무 기여도 안 한 것이고, $\text{effect} = 1$이면 그 지점 하나만 clean으로 되돌려도 정답을 완전히 회복한다는 뜻이다.

### 왜 이게 "인과적"인가
이건 관찰이 아니라 **개입**이다. Pearl의 do-연산자 관점에서 보면 "이 activation을 clean 값으로 $\text{do}(\cdot)$했을 때 출력이 바뀌는가"를 직접 실험하는 것이다. attention 히트맵은 "무엇을 봤는가"라는 사실을 관찰할 뿐이지만, patching은 "이 값을 강제로 바꾸면 결과가 바뀌는가"를 실제로 실행해서 확인한다 — 그래서 상관이 아니라 인과다.

### 두 방향: denoising vs noising
- **denoising** (corrupt → clean 방향으로 패치, 위 수식이 이 방향): "이 부분만 정상이면 충분한가?"를 묻는다 (충분성, sufficiency).
- **noising** (반대로 clean run을 돌리다 특정 지점만 corrupt 값으로 바꿔 얼마나 무너지는지 보는 방향): "이 부분이 없으면 안 되는가?"를 묻는다 (필요성, necessity).
두 방향 모두 같은 도구(activation swap)를 쓰지만 묻는 질문이 다르므로, 결과 해석 시 어느 방향인지 명시해야 한다.

### 숫자 예제
유도헤드 과제 `[A][B] ... [A] → [B]`에서:
- clean run: `... A B ... A →` 다음에 `B`를 정확히 예측 ($L_{\text{clean}}$ 높음)
- corrupt run: 두 번째 `A`의 토큰 identity를 다른 토큰 `X`로 바꿔 넣음 → 예측 실패 ($L_{\text{corrupt}}$ 낮음)
- Layer 1의 "이전 토큰 헤드(prev-token head)"가 있는 위치의 activation을 clean 값으로 patch → $\text{effect} \approx 0.9$ (거의 완전 회복)
- Layer 0의 토큰 임베딩만 patch → $\text{effect} \approx 0.1$ (거의 회복 안 됨)

→ "회로가 (거의) Layer 1에 있다"는 것이 **관찰이 아니라 실험적 증거**로 확인된다. 이런 값들을 (layer × position) 격자 전체에 대해 계산하면 **인과 기여 히트맵**이 나온다 — #6.3의 핵심 산출물.

### 참고 계보
이 기법은 GPT류 모델에서 사실 연상(factual association)의 위치를 찾는 데 쓰인 "causal tracing"(Meng et al., ROME) 및 이전의 Vig et al. 인과 매개 분석에서 이름을 얻었다. 이름은 다르지만 방법은 동일: clean/corrupt 두 실행 사이 activation swap.

---

## 5. Attention Knockout (ablation) — patching의 특수 케이스

### 직관
특정 attention head의 출력을 아예 죽이고(0으로, 또는 평균값으로 강제하고) 결과가 얼마나 나빠지는지 본다. 이건 activation patching의 특수 케이스다 — 교체 대상이 "다른 실행의 clean activation"이 아니라 "0" 또는 "평균값"일 뿐이다.

### 두 방식과 왜 하나를 고르는지
- zero ablation: $\text{head\_output} \leftarrow 0$
- mean ablation: $\text{head\_output} \leftarrow$ (그 위치에서 head_output의 데이터셋 평균)

- zero ablation은 "그 activation이 아예 존재하지 않는" 상태를 만든다 — 이건 모델이 학습 중 한 번도 본 적 없는 분포 밖(off-distribution) 입력이라, 하위 회로에 의도치 않은 부작용을 줄 수 있다.
- mean ablation은 "이 head가 (이 위치에서) 평소에 하는 일이 없다면"에 더 가까운, 분포 내(on-distribution)에 머무르는 개입이다. 그래서 많은 실험에서 mean ablation을 기본으로 쓴다.

### 숫자 예제
유도헤드로 식별된 head를 knockout:
```
knockout 전: induction task 정확도 95%
그 head를 mean-ablate: 정확도 20%     ← 인과적으로 필요
무작위 다른 head를 mean-ablate: 정확도 93%   ← 인과적 기여 거의 없음
```
attention 히트맵에서 "그 head가 정답 위치에 강하게 주목한다"는 관찰과, 이 knockout 결과가 일치하면 그때 비로소 "관찰(상관)이 인과로 확인됐다"고 말할 수 있다. 만약 히트맵상 강하게 주목하는데 knockout해도 정확도가 안 떨어진다면 — §1에서 본 것처럼 그 attention은 "보고만 있을 뿐 쓰이지 않는" 가짜 신호일 수 있다.

---

## 6. 전체 파이프라인 정리

```
#6 attention 시각화 (상관: 무엇을 보는가)
      ↓
logit lens (진단: 예측이 층을 지나며 언제·얼마나 형성되는가)
      ↓
activation patching / knockout (인과: 어느 레이어·위치·헤드가 실제로 필요/충분한가)
      ↓
#6.5 SAE (그 인과적 컴포넌트 "내부"의 어떤 의미 단위(feature)가 기여했는가)
```
이 유닛이 다리인 이유: #6은 "회로가 있는 것 같다"는 가설을 attention 패턴으로 세웠고, #6.3은 그 가설을 **개입으로 검증**한다. 그런데 patching이 알려주는 건 "이 레이어의 이 위치"라는 굵은 단위까지다 — 그 안에서 정확히 어떤 방향(feature)이 움직였는지는 #6.5의 SAE가 답한다.

---

## 7. 심화 연결점

- **#6 유도헤드**: patching의 실습 대상 회로. §4의 숫자 예제 자체가 #6에서 형성 확인한 prev-token head + induction head 조합을 인과적으로 재검증하는 것.
- **#2a FFN**: patching은 attention뿐 아니라 FFN 서브레이어의 activation에도 동일하게 적용된다. FFN을 key-value memory로 보는 관점(Geva et al.)에서 "이 FFN 뉴런이 이 예측에 필요한가"를 patching으로 검증할 수 있다.
- **#6.5 중첩·SAE**: patching으로 찾은 "인과적으로 중요한 레이어·위치"의 activation을 SAE로 분해하면, 정확히 어떤 의미 특징이 그 인과적 기여를 만들었는지까지 내려갈 수 있다.
- **#1 역전파**: patching은 순전파를 여러 번 돌려 activation을 바꿔 끼우는 실험이지 gradient 계산이 아니다 — "역전파(어떻게 학습되는가)"와 "patching(학습된 후 무엇이 쓰이는가)"을 혼동하지 말 것.

---

## 8. T4 실습 메모

patching 자체는 순전파를 여러 번 반복하는 것뿐이라 미니GPT 규모에서는 T4에 부담이 크지 않다. 다만:
- forward hook으로 모든 레이어·위치의 activation을 한꺼번에 캐시하면 (layer × position × d_model) 크기가 쌓여 불필요하게 메모리를 먹는다 → **patch할 (layer, position) 후보를 미리 좁혀서** 그 지점만 캐시하거나, 필요할 때마다 다시 forward하는 방식으로 메모리를 아낀다.
- 활성값을 대량으로 디스크에 쌓아야 하는 본격적인 수집은 #6.5(SAE)에서 필요하다 — 그때 스트리밍/디스크 캐시 전략을 쓴다.

---

## 9. 자가 점검 (말로 설명해볼 것)

1. attention weight가 높은데도 실제 기여가 작을 수 있는 이유를 §1의 수식으로 설명할 수 있는가?
2. logit lens가 "정확한 확률"이 아니라 "방향성 진단"으로만 써야 하는 이유는?
3. $\text{effect}(l,p) = \dfrac{L_{\text{patch}} - L_{\text{corrupt}}}{L_{\text{clean}} - L_{\text{corrupt}}}$에서 분모와 분자가 각각 무엇을 정규화하는가?
4. denoising과 noising 개입이 각각 무엇을 묻는지(충분성 vs 필요성) 구분할 수 있는가?
5. zero ablation 대신 mean ablation을 쓰는 이유는?
6. "attention 패턴을 보는 것"과 "patching"의 차이를 한 문장(상관 vs 인과)으로 설명할 수 있는가?

---

## 10. 한 줄 요약

attention 히트맵은 "모델이 어디를 보는가"라는 **상관**만 보여주므로, logit lens로 예측이 층을 지나며 언제 형성되는지 진단하고, activation patching/attention knockout으로 clean·corrupt 실행 사이 activation을 실제로 바꿔 끼워 **인과적으로 필요·충분한 컴포넌트**를 실험으로 확정한다 — 이게 #6(회로 관찰)과 #6.5(특징 분해)를 잇는 다리다.

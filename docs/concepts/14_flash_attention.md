# Unit #2e — Flash Attention (IO-aware attention) (개념 · 완전판)

> 로드맵 유닛 #2e의 개념 본문. 읽고 이해하는 문서. 수식은 LaTeX로 표기한다.
> 표기: 행렬곱은 인접 표기(juxtaposition), $N$ = 시퀀스 길이, $d$ = head당 차원, $m$ = 러닝 최댓값, $l$ = 러닝 정규화합.
> 선수: #2(attention 수식), #2.7(logsumexp 수치안정화, gradient checkpointing, fp16/bf16과 T4 세대 제약).

---

## 0. 이 유닛에서 답할 질문

#2에서 attention의 *수학*(MHA→GQA→MLA)을 봤다. 여기서 볼 건 수학이 아니라 **엔지니어링**이다: **같은 수식인데 왜 구현 방식만 바꾸면 메모리 사용량이 확 줄어드는가? Flash Attention은 FLOPs(연산량)를 줄이는가, 아니면 다른 무엇을 줄이는가?** 그리고 **왜 하필 무료 Colab의 T4에서는 이 최적화가 그대로 작동하지 않는가**?

---

## 1. 문제 제기 — naive attention이 $O(N^2)$ *메모리*를 쓰는 이유

#2의 수식을 다시 보자:

$$S = \frac{QK^\top}{\sqrt{d_k}} \qquad (N,N)\ \text{— attention score 행렬}$$

$$P = \text{softmax}(S) \qquad (N,N)\ \text{— 행 방향 정규화}$$

$$O = PV \qquad (N,d)\ \text{— 출력}$$

naive 구현은 $S$(그리고 softmax 이후의 $P$)를 **$N \times N$ 크기 그대로 GPU 메모리(HBM)에 통째로 만든다.** 문제는 시퀀스 길이 $N$이 늘면 이 행렬이 **제곱으로** 커진다는 것.

**숫자 예제**: $N=4096$, fp16(2byte), 헤드 1개·배치 1개 기준

$$S_{\text{크기}} = 4096 \times 4096 \times 2\,\text{byte} = 33{,}554{,}432\ \text{byte} \approx 32\ \text{MB} \quad (\text{헤드 1개, 배치 1개})$$

실전에는 head 수(예 12)와 batch(예 8)가 곱해진다:

$$32\ \text{MB} \times 12 \times 8 \approx 3\ \text{GB}$$

그런데 시퀀스 길이를 8배(32,768)로 늘리면 $S$는 $N^2$ 이므로 **64배**로 폭증한다($3\text{GB} \times 64 \approx 192\text{GB}$ — 웬만한 GPU 메모리를 이미 넘는다). **이게 긴 컨텍스트 학습/추론의 실질적인 하드 리밋**이다 — attention의 FLOPs 자체도 $O(N^2 d)$로 늘지만, 그보다 먼저 **$S$를 메모리에 올리는 것 자체가 물리적으로 안 되는 지점**에 도달한다.

---

## 2. GPU 메모리 계층 — HBM vs SRAM

GPU 메모리는 계층 구조다:
- **HBM(High Bandwidth Memory)**: GPU의 "메인 메모리"에 해당. 수십 GB 단위로 크지만, **온칩(on-chip) 메모리에 비하면 상대적으로 느리다**(대역폭이 유한).
- **SRAM(온칩 메모리, 공유 메모리/레지스터 수준)**: 훨씬 빠르지만 수십 MB 단위로 아주 작다.

naive attention은 $S$, $P$를 HBM에 **썼다가 다시 읽는다**($QK^\top$로 HBM에 씀 → softmax를 위해 다시 읽음 → 결과를 다시 씀 → $PV$를 위해 다시 읽음). Flash Attention 논문의 핵심 관찰은: **naive attention의 실제 병목은 FLOPs(순수 연산량)가 아니라 이 "HBM에 쓰고 다시 읽는" 메모리 이동(memory I/O)이다.** 즉 naive attention은 **compute-bound가 아니라 memory-bound** 연산이다 — GPU의 연산 유닛은 놀고, HBM 대역폭 때문에 기다리는 시간이 대부분을 차지한다.

---

## 3. 해결책 — 타일링(tiling) + online softmax

### 3-1. 타일링: N×N을 통째로 만들지 않는다

$Q, K, V$를 작은 블록(타일) 단위로 쪼개 **SRAM에 올려서** 그 블록끼리만 attention을 계산한다. 즉 전체 $S$ 행렬을 한 번에 만드는 대신, $K,V$의 블록을 하나씩 SRAM으로 가져와 $Q$ 블록과의 부분 attention을 계산하고, **그 결과를 누적**해나간다. 이러면 언제나 SRAM에 올라가 있는 건 작은 블록뿐이고, $N \times N$ 전체가 HBM을 오가는 일이 없다.

### 3-2. 문제: softmax는 원래 "행 전체"를 봐야 정규화할 수 있다

softmax의 분모(정규화 상수)는 그 행의 **모든** 원소의 exp 합이다:

$$\text{softmax}(S)_{i,j} = \frac{\exp(S_{i,j})}{\sum_{j'} \exp(S_{i,j'})}$$

블록 단위로 쪼개 처리하면, 지금 처리 중인 블록만으로는 아직 "그 행 전체의 합"을 모른다 — 뒤에 올 블록에 더 큰 값이 있으면 안정화용 최댓값(#2.7의 logsumexp 트릭에서 쓰는 $m$)도 바뀔 수 있다. 이걸 **online(streaming) softmax**로 해결한다.

### 3-3. Online softmax — 러닝 통계 m, l

#2.7에서 이미 다룬 logsumexp 안정화 트릭을 기억하자: $\log \sum_i \exp(x_i) = m + \log \sum_i \exp(x_i - m)$ ($m$ = 최댓값, 오버플로 방지). Flash Attention은 이 트릭을 **한 번에 계산하는 대신 블록이 들어올 때마다 점진적으로 갱신**한다.

두 개의 러닝 통계를 유지한다: $m$(지금까지 본 값 중 최댓값), $l$(그 $m$ 기준으로 안정화된 지금까지의 exp 합), 그리고 $O$(그 기준으로 안정화된, 지금까지의 가중 $V$ 누적값).

새 블록(로컬 최댓값 $m_{\text{blk}}$, 로컬 exp합 $l_{\text{blk}}$, 로컬 가중 $V$ $\text{acc}_{\text{blk}} = \exp(S_{\text{blk}} - m_{\text{blk}})\,V_{\text{blk}}$)이 들어올 때:

$$m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}}) \qquad \text{(최댓값 갱신)}$$

$$l_{\text{new}} = l_{\text{old}} \, e^{\,m_{\text{old}} - m_{\text{new}}} + l_{\text{blk}} \, e^{\,m_{\text{blk}} - m_{\text{new}}} \qquad \text{(정규화합 갱신, 기준 } m\text{이 바뀌었으니 재조정)}$$

$$O_{\text{new}} = O_{\text{old}} \, e^{\,m_{\text{old}} - m_{\text{new}}} + \text{acc}_{\text{blk}} \, e^{\,m_{\text{blk}} - m_{\text{new}}} \qquad \text{(출력 누적값도 같은 기준으로 재조정)}$$

- $\exp(m_{\text{old}} - m_{\text{new}})$가 하는 일: 기준 최댓값이 $m_{\text{old}}$에서 $m_{\text{new}}$로 바뀌었으니, **이전까지 쌓아둔 값들을 새 기준에 맞게 다시 스케일링**한다(이게 없으면 서로 다른 기준으로 정규화된 값을 그냥 더하는 오류가 생긴다).
- 모든 블록을 다 처리한 뒤 $O_{\text{final}} / l_{\text{final}}$이 **전체 시퀀스에 대한 정확한 $\text{softmax}(S)V$ 결과와 수학적으로 완전히 동일**하다. **근사가 아니다** — 같은 값을 다른 순서(전체를 한 번에 vs 블록별로 누적)로 계산했을 뿐이다.

이게 왜 #2.7과 이어지는가: #2.7의 logsumexp는 "한 번에 전체를 보고" 안정화하는 정적(static) 버전이고, 여기 online softmax는 그걸 "블록이 하나씩 들어올 때마다" 갱신하는 **증분(incremental) 버전**이다. 같은 아이디어(최댓값 기준으로 재조정해 오버플로를 막는다)를 스트리밍 상황에 맞게 확장한 것.

---

## 4. 트레이드오프 — 저장 대신 재계산

Flash Attention은 순전파에서 $S$, $P$($N \times N$ 크기)를 저장하지 않는다. 그런데 역전파는 원래 이 $P$를 다시 써야 gradient를 계산할 수 있다(#1의 계산그래프 관점: 각 노드는 순전파 때의 자기 입력/출력을 gradient 계산에 쓴다). Flash Attention은 이걸 어떻게 해결하는가 — **저장 대신 재계산(recompute)**한다.

순전파 때는 $S$, $P$ 전체를 버리고 **작은 통계($m$, $l$, 크기 $O(N)$)만** 저장해둔다. 역전파 시, 필요한 블록에 대해 순전파의 그 블록 계산을 **다시 실행**해 $P$ 블록을 재생성한 뒤 gradient를 구한다. 즉:

- 메모리: $O(N^2)$ 저장 → $O(N)$ 저장($m, l$ 통계) + 필요시 재계산
- FLOPs: 오히려 약간 증가할 수 있음(역전파에서 일부 순전파 연산을 다시 함)

**이게 #2.7의 gradient checkpointing과 같은 철학이다**: "모든 중간값을 저장해두고 역전파 때 바로 쓸 것인가, 아니면 일부만 저장하고 필요할 때 다시 계산할 것인가"라는 메모리-재계산 트레이드오프를 attention 내부에 국소적으로 적용한 것이 Flash Attention이다.

### 핵심 결론 — FLOPs가 아니라 메모리 *이동*을 줄인다

정리하면:
- **FLOPs(순수 연산 횟수)**: naive와 비슷하거나(역전파 재계산 때문에) 오히려 살짝 늘 수도 있다.
- **메모리 사용량**: $O(N^2)$ → $O(N)$으로 줄어든다.
- **HBM 접근 횟수(memory I/O)**: 이게 진짜로 극적으로 줄어드는 것 — $S$, $P$를 HBM에 쓰고 다시 읽는 과정 자체가 사라지고, 타일 단위로 SRAM에서만 오간다.

**"Flash Attention은 FLOPs를 줄이는가, 메모리 이동을 줄이는가?"에 대한 정확한 답: FLOPs가 아니라 메모리 이동(HBM I/O)을 줄인다.** §2에서 확인했듯 naive attention의 진짜 병목이 연산량이 아니라 메모리 이동이었으므로, 이걸 줄이는 것만으로 실제 wall-clock 속도가 크게 빨라진다 — "같은 수학, 같은(또는 더 많은) FLOPs인데 왜 더 빠른가"의 답이 여기 있다.

---

## 5. ★T4 주의 — 왜 T4에서는 flash 백엔드가 안 도는가

PyTorch의 `scaled_dot_product_attention`(SDPA)은 내부적으로 여러 백엔드 중 하나를 골라 실행한다(대표적으로 FLASH_ATTENTION 백엔드, EFFICIENT_ATTENTION/**mem-efficient** 백엔드, MATH(순수 naive) 백엔드).

**FlashAttention 커널(SDPA의 FLASH 백엔드)은 Ampere(sm80)+ 세대 GPU 전용**이다 — 특정 세대의 텐서코어 명령어와 공유메모리(SRAM) 활용 방식에 최적화돼 있기 때문이다. T4는 **Turing 세대(sm75)**라 이 커널이 아예 실행되지 않는다. `sdpa_kernel([SDPBackend.FLASH_ATTENTION])`처럼 FLASH 백엔드를 강제로 지정하면, T4에서는 그 백엔드를 쓸 수 없다는 런타임 에러가 발생한다.

**이건 #2.7에서 이미 본 것과 같은 계열의 제약이다**: T4가 `is_bf16_supported()`에서 True를 반환하지만 실제로는 native bf16 텐서코어가 없어(에뮬레이션 경로) 속도 이점이 없었던 것과 마찬가지로, 여기서도 **"소프트웨어적으로는 지원 목록에 있어 보여도, 그 세대 하드웨어에 맞춰 최적화된 커널이 없으면 그 최적화의 효과를 못 받는다"**는 같은 원인(GPU 세대별 하드웨어 명령어 차이)에서 나온 현상이다.

실전 대응: FLASH 백엔드가 안 되면 PyTorch는 조용히 **mem-efficient 백엔드**로 폴백한다. mem-efficient 백엔드도 §3의 타일링·온라인 정규화와 같은 계열의 아이디어(중간 $N \times N$ 행렬을 통째로 만들지 않음)를 쓰므로, T4에서도 **메모리 절감 효과는 얻을 수 있다** — 다만 Ampere+ 전용 텐서코어 명령에 맞춰 짜인 FLASH 커널만큼의 속도 최적화는 아니다.

**학습 포인트로 재구성**: 로드맵 부록 B의 프로토콜(예측 → 실행 → reconcile) 그대로 —
```
1. 예측: "SDPA에 FLASH_ATTENTION을 강제하면 T4에서도 그냥 될 것이다"
2. 실행: sdpa_kernel([SDPBackend.FLASH_ATTENTION])로 강제 후 실행 → 런타임 에러 재현
3. Reconcile: 왜 실패했는가 → sm 버전(sm75 vs sm80+) 확인 → "하드웨어 세대 제약"이라는 원인으로 수렴
4. 대안 확인: mem-efficient 백엔드로 같은 실험을 다시 돌려 메모리 절감 곡선(시퀀스 길이별)을 관찰
```

---

## 6. 심화 연결점 (다음 유닛)

- **logsumexp·수치안정화, gradient checkpointing, bf16/fp16과 T4 세대 제약**: §3의 online softmax, §4의 재계산 트레이드오프, §5의 세대 제약 모두 #2.7에서 처음 다룬 개념의 응용/재등장 → #2.7.
- **attention의 수학적 변형(MHA/GQA/MLA)**: Flash Attention은 *구현* 최적화이고 #2는 *수식* 변형이다 — 둘은 독립적으로 결합 가능(예: GQA 구조에 Flash Attention 커널을 적용) → #2.
- **KV 캐시와의 역할 구분**: KV 캐시(#2c)는 decode 단계의 **재계산**을 없애는 최적화, Flash Attention은 prefill/학습에서 긴 시퀀스의 **메모리 이동**을 줄이는 최적화 — 서로 다른 단계, 다른 자원을 겨냥한다. (decode 단계는 쿼리가 1개뿐이라 애초에 $N \times N$ 행렬 문제가 크지 않다 — Flash Attention의 이득은 주로 prefill과 학습의 긴 시퀀스에서 나온다.)
- **긴 컨텍스트와 스케일링**: §1에서 본 $O(N^2)$ 메모리 한계를 완화하는 것이 결국 더 긴 컨텍스트로 학습/추론할 수 있게 하는 시스템적 전제조건 → #4(스케일링 법칙), #3.2(RoPE의 긴 컨텍스트 외삽 문제)와 함께 "긴 시퀀스를 다루는 여러 축"을 이룬다.

---

## 7. 자가 점검 (말로 설명해볼 것)

1. naive attention에서 `S`, `P` 행렬을 HBM에 저장하는 것이 왜 병목인지, "compute-bound vs memory-bound"라는 용어로 설명.
2. online softmax의 $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{blk}})$ 갱신에서, $\exp(m_{\text{old}} - m_{\text{new}})$ 재조정이 왜 필요한지 설명.
3. Flash Attention이 역전파에서 "저장 대신 재계산"을 택한 이유와, 이게 #2.7 gradient checkpointing과 어떤 점에서 같은 발상인지 설명.
4. "Flash Attention은 FLOPs를 줄이는가, 메모리 이동을 줄이는가?"에 정확히 답하기.
5. T4(sm75)에서 FLASH 백엔드가 안 되는 이유를, #2.7의 bf16 미지원 사례와 비교해 "같은 원인(세대별 하드웨어 명령어)"이라는 말로 설명.
6. KV 캐시(#2c)와 Flash Attention이 각각 어느 단계(prefill/학습 vs decode)의 어떤 문제(메모리 이동 vs 재계산)를 겨냥하는지 구분해서 설명.

---

## 8. 한 줄 요약

Attention의 진짜 병목은 연산량이 아니라 $N \times N$ 행렬을 HBM에 썼다 읽는 메모리 이동이며, Flash Attention은 타일링과 online softmax(러닝 통계 $m$, $l$)로 그 행렬을 통째로 만들지 않고, 역전파는 저장 대신 재계산으로 대체해 메모리를 $O(N^2)$에서 $O(N)$으로 줄인다 — 단 이 최적화된 커널은 Ampere(sm80)+ 전용이라 T4(sm75)에서는 mem-efficient 백엔드로 조용히 폴백된다.

---

### 부록 A. SDPA 백엔드 선택 개념 코드

```
# 기본(자동): PyTorch가 하드웨어와 입력 조건에 맞춰 최적 백엔드를 알아서 고름
out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)

# 특정 백엔드 강제 (디버깅/실험용)
with torch.nn.attention.sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
    out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    # T4(sm75)에서는 여기서 런타임 에러 — FLASH 백엔드가 이 GPU를 지원하지 않음

with torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
    out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    # T4에서도 정상 동작 — mem-efficient 백엔드, §3와 같은 계열의 타일링 아이디어 사용
```
실습 산출물은 이 세 경로(자동/FLASH 강제/mem-efficient 강제)를 시퀀스 길이별로 돌려 **naive(MATH) 대비 메모리·속도 곡선**을 그리고, FLASH 강제 시의 실패를 직접 재현하는 것이다.

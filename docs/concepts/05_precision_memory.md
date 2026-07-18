# Unit #2.7 — 수치 정밀도와 메모리

> 로드맵 유닛 #2.7의 개념 본문. 읽고 이해하는 문서. 수식은 LaTeX로 표기한다.
> 표기: 행렬곱은 인접 표기, $\odot$ = 원소별 곱, $e^x$ = 지수함수, $\log$ = 자연로그, $\sum_k$ = $k$에 대한 합, $m$ = 최댓값(max).
> 선수: #1(softmax·cross-entropy 정의), #3(Adam의 $\epsilon$, $\hat{v}$ — 정밀도 문제와 직접 얽힘).
> **환경**: 실습은 무료 Colab **T4**(Turing, sm_75) 기준. 이 유닛의 결론 다수가 T4의 하드웨어 세대 제약에 좌우된다.

---

## 0. 이 유닛에서 답할 질문

지금까지 만든 학습 루프를 실제 GPU에서 돌리면 왜 **NaN**이 뜨거나(수치가 터짐) **OOM**(메모리 부족)이 나는가? 부동소수점 표현(fp32/fp16/bf16/fp8)이 정확히 뭘 희생해서 뭘 얻는지, softmax·cross-entropy를 안전하게 계산하는 **logsumexp 트릭**, fp16으로 속도를 얻으면서 정밀도 손실을 막는 **mixed precision + loss scaling**, 메모리가 모자랄 때 쓰는 두 가지 트레이드오프 — **gradient accumulation**(시간을 더 써서 배치를 키움)과 **gradient checkpointing**(재계산으로 activation 메모리를 아낌) — 을 끝까지 판다. 그리고 T4에서 무엇이 되고 무엇이 안 되는지 정확히 구분한다.

---

## 1. 부동소수점 표현 — 지수부와 가수부의 트레이드오프

부동소수점 하나는 $\text{부호(sign)} + \text{지수부(exponent)} + \text{가수부(mantissa)}$ 세 부분으로 나뉜다. 직관적으로:

$$
\text{값} \approx (-1)^{\text{sign}} \times 1.\text{가수부(2진수)} \times 2^{\text{지수부} - \text{bias}}
$$

- **지수부 비트 수** → 표현 가능한 **범위(range)**: 얼마나 크거나 작은 값까지 표현하나(0에 얼마나 가깝게 언더플로 없이, 얼마나 크게 오버플로 없이 갈 수 있나).
- **가수부 비트 수** → 표현 가능한 **정밀도(precision)**: 같은 크기대에서 얼마나 촘촘하게 값을 구분하나(유효숫자 몇 자리).

**이 둘은 총 비트 수가 고정이면 트레이드오프 관계다** — 지수부를 늘리면 가수부가 줄고, 그 반대도 마찬가지.

| 포맷 | 총 비트 | 부호 | 지수부 | 가수부 | 대략적 표현 범위 | 대략적 정밀도(유효 십진수 자리) |
|---|---|---|---|---|---|---|
| fp32 | 32 | 1 | 8 | 23 | $\sim 1.2\times10^{-38} \sim 3.4\times10^{38}$ | $\sim 7$자리 |
| fp16 | 16 | 1 | 5 | 10 | $\sim 6.1\times10^{-5}$(정규) / $\sim 6\times10^{-8}$(비정규) $\sim 65504$ | $\sim 3\sim4$자리 |
| bf16 | 16 | 1 | 8 | 7 | fp32와 동일($\sim 1\times10^{-38}\sim 3\times10^{38}$) | $\sim 2\sim3$자리 |
| fp8 (E4M3) | 8 | 1 | 4 | 3 | $\sim 2^{-6} \sim 448$ | $\sim 1$자리 |
| fp8 (E5M2) | 8 | 1 | 5 | 2 | $\sim 2^{-14} \sim 57344$ | $<1$자리 |

(수치는 근사치. 정확한 min/max는 구현·비정규수 처리에 따라 조금씩 다르다.)

**핵심 관찰**: bf16은 fp16과 같은 16비트인데 **지수부를 fp32와 똑같이 8비트** 가져가고 그 대가로 가수부를 7비트로 깎았다. 즉 **bf16 = fp32와 같은 범위, fp16과 같은 저장 공간, 대신 정밀도(자릿수)는 더 낮음.**

**숫자 예제 — 표현 한계 체감**:
- $10^{-6}$(작은 gradient 값 하나)을 fp16으로 표현하려 하면? fp16의 정규수 최솟값은 약 $6.1\times10^{-5}$다. $10^{-6}$은 이보다 작아 **비정규수(subnormal, $\sim5.96\times10^{-8}$까지 가능하지만 정밀도가 더 깎임)** 영역이거나 그마저 못 미치면 그냥 **0으로 언더플로**된다. bf16은 지수부가 fp32와 같아서 $10^{-6}$을 정규수로 문제없이 표현 — 다만 유효숫자가 2~3자리뿐이라 $1.234\times10^{-6}$과 $1.24\times10^{-6}$을 구별 못 할 수 있다.
- `100000`(즉 $10^5$, fp16 최댓값 65504를 넘음)을 fp16에 넣으면 **오버플로 → inf**. bf16이나 fp32는 문제없다.

**왜 bf16이 fp16보다 학습에 "안전"한가(자가점검용 핵심 문장)**: 학습 중 gradient·활성값의 크기는 레이어·스텝에 따라 몇 자릿수씩 요동친다. fp16은 가수부가 넉넉해 정밀도는 좋지만 **지수부가 좁아 그 요동의 범위를 못 버티고 쉽게 overflow(→inf→NaN)나 underflow(→0)** 된다. bf16은 정밀도는 낮아도(반올림 오차는 커짐) **fp32와 같은 넓은 범위를 가져서 극단값에 의한 발산(NaN)이 훨씬 덜 일어난다** — "정밀도 손실은 학습이 어느 정도 견디지만, 범위 초과로 인한 NaN은 학습을 통째로 망가뜨린다"는 게 실무적으로 bf16을 선호하는 이유다.

**fp8은 왜 T4에서 개념으로만 다루나**: fp8(E4M3/E5M2)은 Ada Lovelace(RTX 40 시리즈)/Hopper(H100) 세대의 **네이티브 fp8 텐서 코어**가 있어야 실제 가속을 받는다. T4(Turing, sm_75)는 이 하드웨어 자체가 없어 fp8 행렬곱을 가속할 방법이 없다 — 이 유닛에서는 "지수부 4/가수부 3 vs 지수부 5/가수부 2의 트레이드오프"라는 개념만 이해하고 실습은 fp32/fp16/bf16 비교에 한정한다.

---

## 2. logsumexp 트릭 — softmax·cross-entropy 오버플로 막기

### 문제 상황

#1 §2에서 $\text{softmax}(z)_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$를 정의했다. 만약 $z = [1000, 1001, 999]$처럼 값이 크면?

$$
e^{1000} \approx \text{(fp32로도 표현 불가능할 만큼 큰 수, 오버플로} \to \text{inf)}
$$

$e^{1000}$이 $\text{inf}$가 되면 $\text{inf}/\text{inf}$는 $\text{NaN}$. **로짓(logit) 값이 절댓값으로 크기만 해도 (부호 무관) 소프트맥스가 그냥 깨진다.**

### 트릭: 최댓값을 빼고 나중에 되돌린다

$$
\log \sum_k e^{x_k} = m + \log \sum_k e^{x_k - m} \qquad (m = \max_k(x_k))
$$

**증명**: $\sum_k e^{x_k} = \sum_k e^{m} \cdot e^{x_k - m} = e^{m} \sum_k e^{x_k - m}$. 양변에 $\log$를 씌우면

$$
\log \sum_k e^{x_k} = \log(e^{m}) + \log\left(\sum_k e^{x_k-m}\right) = m + \log \sum_k e^{x_k - m}
$$

수학적으로 원래 식과 완전히 동일한 값이다 — **근사가 아니라 항등식**.

**왜 이게 안전한가**: $m$이 최댓값이므로 모든 $x_k - m \le 0$이다. 따라서 $e^{x_k-m}$은 항상 $(0, 1]$ 구간 → 오버플로 불가능. 그리고 $k=\text{argmax}$인 항은 $x_k-m=0$이라 $e^0=1$이 항상 포함되므로 $\sum_k e^{x_k-m} \ge 1$ → $\log(\cdot)$ 인자가 항상 $1$ 이상이라 $\log(0)=-\infty$로 가는 언더플로도 없다. **위아래 양쪽 다 안전한 구간에 갇힌다.**

**안정화된 softmax**: 같은 트릭을 그대로 적용:

$$
\text{softmax}(x)_k = \frac{e^{x_k - m}}{\sum_j e^{x_j - m}}
$$

분자·분모에 $e^{-m}$을 똑같이 곱한 것뿐이라 값은 원래 softmax와 동일. 분자는 $(0,1]$, 분모는 $[1, N]$($N$=원소 개수) 범위로 항상 안전.

**안정화된 cross-entropy**: $L = -\log(\text{softmax}(z)_y) = -\left(z_y - m - \log\sum_j e^{z_j-m}\right) = \text{logsumexp}(z) - z_y$. 즉 **softmax를 명시적으로 계산할 필요도 없이** $\text{logsumexp}(z) - z_y$ 한 번으로 cross-entropy가 나온다 — PyTorch의 `F.cross_entropy`가 내부적으로 이 형태를 쓰는 이유.

**숫자 예제 — 오버플로 재현과 해결**:

$z = [1000, 1001, 999]$ (fp32)

**[나쁜 방법]** $e^{1000}, e^{1001}, e^{999} \to$ 전부 fp32 표현 범위($\sim 3.4\times10^{38}$, $e^{\sim 88}$이 한계) 초과 $\to \text{inf}$

$$
\text{softmax} = \text{inf}/\text{inf} = \text{NaN}
$$

**[logsumexp 방법]** $m = 1001$

$$
\begin{aligned}
x - m &= [-1, 0, -2] \\
e^{x-m} &= [0.368,\ 1.0,\ 0.135] \quad \text{(전부 안전한 범위)}\\
\sum &= 1.503\\
\text{logsumexp}(z) &= 1001 + \log(1.503) = 1001 + 0.408 = 1001.408\\
\text{softmax} &= \left[\tfrac{0.368}{1.503}, \tfrac{1.0}{1.503}, \tfrac{0.135}{1.503}\right] = [0.245,\ 0.665,\ 0.090] \quad \text{(정상 결과)}
\end{aligned}
$$

---

## 3. Mixed Precision + Loss Scaling

### 왜 섞어 쓰나 (mixed precision)

T4는 fp16 **텐서 코어**가 있어 fp16 행렬곱이 fp32보다 훨씬 빠르다(§0 환경 메모: T4는 fp16 가속 O). 그래서 forward/backward의 무거운 행렬곱은 fp16으로 돌리고, 정밀도가 중요한 파라미터의 "진짜 값"(master weights)은 fp32로 별도 보관해 누적 오차를 막는다 — 이게 mixed precision의 기본 구조: **fp16으로 빠르게 계산하고, fp32로 정확하게 누적한다.**

### 문제: fp16 gradient 언더플로

학습 중 많은 gradient 값은 매우 작다(예 $10^{-7}$ 수준). §1 표에서 fp16의 정규수 최솟값은 $\sim 6.1\times10^{-5}$다. $10^{-7}$은 이보다 한참 작아 fp16에 담으면 **0으로 언더플로**된다 — 그 파라미터는 사실상 gradient가 0인 것처럼 처리되어 학습이 안 된다("죽은 gradient").

### 해결: Loss Scaling

역전파를 시작하기 전에 **손실 값 자체를 큰 상수 $S$(예 1024, 65536)로 곱한다**:

$$
L_{\text{scaled}} = S \cdot L
$$

연쇄법칙(chain rule)은 선형이므로, 역전파로 흘러가는 모든 gradient도 정확히 $S$배가 된다(#1 §7의 delta 전파가 전부 곱셈·행렬곱의 연쇄이므로):

$$
\text{grad}_{\text{scaled}} = S \cdot \text{grad}_{\text{true}}
$$

작던 gradient $10^{-7}$도 $S=65536$을 곱하면 $\sim 6.55\times10^{-3}$이 되어 fp16 표현 범위 안으로 들어온다 — 언더플로 회피. optimizer step 직전에 다시 $S$로 나눠 원래 스케일로 되돌린다($\text{grad}_{\text{true}} = \text{grad}_{\text{scaled}} / S$, 이 나눗셈은 보통 fp32에서 수행):

`optimizer.step()`에 넘기는 값 $= \text{grad}_{\text{scaled}} / S$

**동적 손실 스케일링(dynamic loss scaling)**: $S$를 고정하지 않고 자동 조절한다.
- gradient에 $\text{inf}$/$\text{NaN}$이 검출되면(오버플로 발생, $S$가 너무 컸다는 신호) → 그 스텝은 **건너뛰고(step 안 함)** $S$를 절반으로 줄임.
- 일정 스텝 수(예 2000스텝) 동안 오버플로가 없었으면 → $S$를 두 배로 키움(더 작은 gradient까지 살릴 여지를 계속 탐색).
- 이게 PyTorch AMP `GradScaler`의 핵심 알고리즘.

**숫자 예제**: gradient 참값 $3\times10^{-6}$. fp16에 그대로 넣으면 정규수 최솟값($6.1\times10^{-5}$) 아래라 비정규수 영역으로 밀려 정밀도가 크게 깎이거나(비정규수는 유효 정밀도가 점점 나빠짐) 더 작으면 0. $S=1024$를 곱하면 $3\times10^{-6} \times 1024 \approx 3.07\times10^{-3}$ — fp16 정규수 영역에서 정밀도 10비트 그대로 표현 가능. 역전파 후 $/1024$로 되돌려 fp32 master gradient에 정확히 반영.

### bf16을 쓰면 loss scaling이 덜 필요한 이유

bf16은 fp32와 같은 넓은 지수부 범위를 갖고 있어(§1) 애초에 gradient 언더플로/오버플로가 fp16만큼 심각하지 않다 — 그래서 bf16 mixed precision에서는 loss scaling을 생략하거나 훨씬 단순화하는 경우가 많다. **다만 T4는 bf16 텐서 코어가 없으므로(아래 §4) 이 이점을 속도 면에서 누릴 수 없다** — T4의 실전 선택은 결국 fp16 + loss scaling이다.

---

## 4. T4 하드웨어 제약 — 정확히 이해하고 넘어가야 할 부분

- **fp16**: T4(Turing, sm_75)는 fp16 **네이티브 텐서 코어**를 갖고 있다 — mixed precision의 속도 이점을 실제로 받는다.
- **bf16**: `torch.cuda.is_bf16_supported()`는 T4에서 `True`를 반환하지만, 이는 "연산이 실행은 된다"는 뜻이지 "빠르다"는 뜻이 아니다. T4에는 bf16 전용 텐서 코어가 없어 bf16 행렬곱은 **텐서 코어를 못 타고 일반 FP32 연산 경로로 처리**되어 fp16 텐서 코어 대비 느리다(별도의 소프트웨어 emulation이 아니라, 그냥 그 데이터타입에 맞는 가속 하드웨어 경로가 없어서 더 느린 일반 경로를 타는 것). **결론: T4에서 속도가 목적인 mixed precision은 fp16 + loss scaling이 정답이고, bf16은 범위는 넓지만 T4에선 속도 이점이 없다.**
- **fp8**: T4는 애초에 fp8 텐서 코어 자체가 없다(Ada/Hopper 전용) — T4에서 fp8은 실행조차 의미 있는 속도로 되지 않는, 순수히 개념 학습 대상.
- **Flash Attention과의 연결(#2e)**: 같은 이유로 FlashAttention 커널(SDPA의 FLASH 백엔드)도 Ampere(sm80)+ 전용이라 T4에서는 mem-efficient/math 백엔드로 폴백한다 — **"이 세대(Turing/sm75)에는 최신 텐서 코어/커널이 없다"는 동일한 제약이 여러 곳에서 반복되어 나타나는 것**이지, 이 유닛만의 특수 사정이 아니다.

---

## 5. Gradient Accumulation — 시간으로 메모리를 사는 트레이드오프

### 문제

목표로 하는 유효 배치 크기(effective batch size) $B_{\text{eff}}$가 GPU 메모리에 한 번에 안 들어갈 때가 있다(activation 메모리가 배치 크기에 비례해서 커지므로). T4의 제한된 VRAM($\sim 16\,\text{GB}$)에서 특히 자주 부딪힌다.

### 해법

$B_{\text{eff}}$를 한 번에 처리하는 대신, 메모리에 들어가는 작은 `micro_batch`로 `accumulation_steps`번 나눠 forward/backward만 반복하고, **`optimizer.step()`은 마지막에 한 번만** 호출한다:

```
optimizer.zero_grad()
for i in 1 .. accumulation_steps:
    micro_batch_i의 loss 계산
    loss_i = loss_i / accumulation_steps        # 평균을 맞추기 위한 핵심 나눗셈
    loss_i.backward()                            # .grad에 계속 누적(더해짐)
optimizer.step()                                  # 여기서 한 번만 파라미터 갱신
```

**왜 `accumulation_steps`로 나눠야 하는가**: 원래 손실은 배치 평균(#1 §3: $L=\frac{1}{N}\sum(\text{예제별 손실})$)이다. `accumulation_steps`개의 micro-batch 각각의 평균 손실을 그대로 다 더해서 backward하면, 누적된 gradient는 "micro-batch별 평균의 합"이 되어 **전체 유효 배치 평균보다 `accumulation_steps`배 크게** 나온다. 미리 각 micro-batch loss를 `accumulation_steps`로 나눠줘야 최종 누적 gradient가 $B_{\text{eff}}$ 전체에 대한 평균 gradient와 정확히 같아진다.

### 트레이드오프의 성격

메모리는 절약되지만(한 번에 `micro_batch`만큼만 activation을 들고 있으면 됨), **연산량 자체는 줄지 않고 순차적으로 나눠 하는 것뿐이라 wall-clock 시간은 그대로거나 오히려 약간 늘어난다**(forward/backward 오버헤드가 반복 횟수만큼 늘어남) — "메모리를 아끼는 대신 시간을 더 쓴다"는 순수한 시간↔메모리 트레이드오프다. 뒤에 나올 gradient checkpointing과는 트레이드오프의 축이 다르다는 점에 주의(체크포인팅은 "메모리를 아끼려고 재계산으로 연산량 자체를 늘림", accumulation은 "연산량은 그대로, 그걸 나눠서 순차 처리").

---

## 6. Gradient Checkpointing — 메모리 대 재계산

### 문제

역전파(#1 §7)는 각 층의 **순전파 중간값(activation)**을 알아야 그 층의 국소 미분을 계산할 수 있다. 그래서 기본적으로 forward pass 동안 모든 층의 activation을 backward 때까지 메모리에 들고 있어야 한다 — 층이 깊을수록($L$개 층) activation 메모리가 $O(L)$로 계속 쌓인다. T4처럼 메모리가 제한적인 환경에서 깊은 모델(또는 긴 시퀀스로 activation이 큰 모델)을 학습하면 이게 바로 OOM의 주범이다.

### 해법

**모든 층의 activation을 저장하지 않고, 일부 "체크포인트" 지점의 activation만 저장한다.** backward 시 체크포인트 사이 구간이 필요해지면, 그 구간의 forward를 **그 자리에서 다시 계산(재계산)**해 필요한 activation을 만들어내고, 그 구간의 backward가 끝나면 다시 버린다.

```
[일반 방식]     forward: 전체 activation 저장(메모리 O(L))
                backward: 저장된 값 재사용

[checkpointing] forward: 체크포인트 지점의 activation만 저장(메모리 O(sqrt(L)) 근처, 배치 방식에 따라 다름)
                backward: 필요한 구간마다 forward를 다시 실행해 activation을 그때그때 재생성 → backward 계산 → 버림
```

최종적으로 나오는 **gradient 값은 완전히 동일**하다(같은 수학을 하는 것이므로) — 달라지는 건 "언제 그 activation을 갖고 있느냐"뿐이다. 체크포인트를 층 전체에 걸쳐 대략 $\sqrt{L}$ 간격으로 배치하면 메모리가 $O(L)$에서 $O(\sqrt{L})$ 수준으로 줄어드는 대신, forward를 한 번 더(구간별로) 도는 만큼 전체 연산 시간이 대략 **30% 안팎 늘어난다**(정확한 비율은 어디에 체크포인트를 두느냐에 따라 다름).

**§5(accumulation)와의 차이 정리**: accumulation은 "같은 총 연산량을 시간축으로 나눠서" 메모리를 아끼고, checkpointing은 "저장 대신 재계산을 한 번 더 해서" 메모리를 아낀다 — 둘 다 "메모리 ↔ 시간" 트레이드오프이지만 발생하는 지점(배치 분할 vs activation 저장)이 다르고, **동시에 같이 쓸 수 있다**(대형 모델 학습에서 흔한 조합).

---

## 7. 심화 연결점

- **#1(backprop)**: §6의 gradient checkpointing이 절약/재계산하는 대상이 바로 #1 §7에서 역전파가 필요로 하는 그 activation들이다.
- **#3(옵티마이저)**: Adam의 $\epsilon$(§4 부록 C, 기본 $10^{-8}$)는 fp16 환경에서 $\hat{v}$가 작을 때 나눗셈 안정성에 영향을 준다 — mixed precision에선 $\epsilon$을 $10^{-6}\sim10^{-4}$로 키우는 실무 관행이 이 유닛의 언더플로 논의와 직결된다.
- **#2.5(정규화·초기화)**: LayerNorm/RMSNorm 내부에도 분산 계산 후 $\sqrt{\text{var}+\epsilon}$ 나눗셈이 있어 여기서도 §2의 수치 안정화 원리(0으로 나누기 방지, 극단값 방지)가 그대로 적용된다.
- **#2e(Flash Attention)**: online softmax가 이 유닛의 logsumexp 트릭을 "블록 단위로, 중간 결과를 그때그때 갱신하며" 확장한 버전이다 — 러닝 $m$(최댓값)과 $\ell$(정규화 합)을 블록마다 갱신하는 게 §2의 아이디어를 스트리밍으로 일반화한 것.
- **#5(그로킹)**: 그로킹 실험은 수만 epoch를 도는데, 이 정도 장기 학습에서 fp16 NaN이나 메모리 누적 문제가 누적되면 재현이 안 되므로 이 유닛의 안정화 기법이 실전 필수 전제.
- **#4.5(양자화)**: 이 유닛이 *학습 중* 정밀도를 다뤘다면, #4.5는 *학습이 끝난 뒤* 추론용으로 정밀도를 더 극단적으로(int8 등) 깎는 이야기 — 다루는 대상(가중치·활성값)과 목적(학습 안정성 vs 추론 효율)이 다르다는 것을 구분.

---

## 8. 자가 점검 (말로 설명해볼 것)

1. bf16이 fp16보다 학습에 "안전"하다고 하는 이유를 지수부/가수부 관점에서 한 문장으로.
2. logsumexp 트릭에서 $m$(최댓값)을 빼는 것이 왜 오버플로도 언더플로도 막아주는가?
3. loss scaling에서 손실에 $S$를 곱했다가 gradient를 다시 $S$로 나누는 이유는? 이게 최종 gradient 값을 바꾸는가?
4. T4에서 `is_bf16_supported()`가 True인데도 왜 실전 mixed precision엔 fp16을 쓰는가?
5. gradient accumulation과 gradient checkpointing은 둘 다 "메모리를 아낀다"는 점에서 비슷해 보이는데, 정확히 무엇을 대가로 치르는지 서로 어떻게 다른가?
6. fp8이 T4에서 왜 실습 대상이 아니라 개념 대상인가?

---

## 9. 한 줄 요약

부동소수점은 지수부(범위)와 가수부(정밀도)를 맞바꾸는 표현이고(fp16=정밀도↑범위↓, bf16=범위↑정밀도↓), softmax/cross-entropy는 `logsumexp` 항등식으로 최댓값을 빼야 오버플로·언더플로 없이 안전해지며, fp16 mixed precision은 loss scaling으로 작은 gradient의 언더플로를 막고, gradient accumulation은 시간을 더 써서 큰 배치를 흉내내고, gradient checkpointing은 재계산을 더 해서 activation 메모리를 아낀다 — 그리고 T4(Turing)에서는 fp16만 진짜 가속되고 bf16은 범위만 넓을 뿐 느리며 fp8은 아예 하드웨어가 없다.

---

## 10. 부록

### 부록 A. NaN 재현 데모의 설계 (실습 연결)

로드맵 실습 산출물 중 "softmax 오버플로 데모(안정화 전후)"는 다음 절차로 재현한다:
1. 의도적으로 큰 로짓(예 $z = [500, 800, 300]$)을 만들어 naive softmax($e^z$를 직접 계산 후 정규화)를 fp32로 실행 → $\text{inf}$/$\text{NaN}$ 확인.
2. 같은 $z$에 §2의 logsumexp 트릭을 적용한 안정화 softmax로 재계산 → 정상적인 확률 분포가 나옴을 확인.
3. 두 결과를 나란히 표로 비교해 "같은 수학인데 계산 순서만 바꿔서 수치적으로 완전히 다른 결과(파탄 vs 정상)가 나온다"는 것을 눈으로 본다.

### 부록 B. 정밀도별 비교표 설계 (실습 연결)

로드맵 실습 산출물 "정밀도별 메모리/스텝시간/최종손실 비교표"는 같은 미니 모델·같은 데이터로 다음 조합을 각각 학습해 기록하는 형태로 구성한다:

| 정밀도 설정 | 예상 스텝 시간(T4) | 예상 메모리 | 안정성 |
|---|---|---|---|
| fp32 전체 | 가장 느림 | 가장 큼 | 가장 안정 |
| fp16 mixed + loss scaling | 빠름(텐서 코어) | 절감 | loss scaling 없으면 NaN 위험 |
| bf16 mixed | fp32 수준(텐서 코어 없음, FP32 경로) | fp16과 비슷 | fp16보다 안정(범위 넓음), 대신 T4에서 안 빠름 |

실제 수치(스텝 시간 ms, 메모리 MB)는 실습에서 직접 측정해 채워 넣는 것이 이 유닛의 핵심 산출물이다 — 표의 정성적 순서(빠름/느림, 큼/작음)만 이 문서에서 보장하고, 절대 수치는 "예측 후 실행해서 확인"(로드맵 부록 B 학습 프로토콜)한다.

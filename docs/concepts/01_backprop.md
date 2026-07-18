# Unit #1 — 신경망 기초와 역전파 (개념 · 완전판)

> 로드맵 유닛 #1의 개념 본문. 읽고 이해하는 문서. 수식은 모두 LaTeX로 예쁘게 표기한다.
> 표기: 행렬곱은 인접곱(예: $Wx$)으로, 원소별 곱은 $\odot$, 전치는 $^\top$, 활성화 함수는 $\sigma$, $\sigma'$는 그 미분, $\sum_k$는 k에 대한 합으로 쓴다.
> 선수: 벡터·행렬 곱, 편미분의 뜻(어떤 값을 조금 바꾸면 결과가 얼마나 변하나).

---

## 0. 이 유닛에서 답할 질문
"신경망은 어떻게 **스스로 학습**하는가?" — 데이터를 보고 가중치를 어떻게 고쳐 나가는가.
뼈대: **순전파(예측) → 손실(얼마나 틀렸나) → 역전파(각 가중치의 책임 계산) → 갱신(조금 고침)**. 하나씩 판다.

---

## 1. 뉴런 = 가중합 + 활성화

**(1) 가중합 (선형 부분)**

$$
z = w_1 x_1 + w_2 x_2 + \cdots + b
$$

- $w$(가중치): 그 입력을 얼마나 중요하게 볼지. 크면 중요, 0이면 무시, 음수면 반대로.
- $b$(편향): 입력이 0이어도 깔고 가는 기본값(저울의 영점).

숫자 예: $w_1=2,\ w_2=-1,\ b=0.5$, 입력 $x_1=3,\ x_2=4$

$$
z = 2 \cdot 3 + (-1) \cdot 4 + 0.5 = 2.5
$$

**(2) 활성화 (비선형 부분)**

$$
a = \sigma(z)
$$

### 왜 비선형이 반드시 필요한가 (핵심)
$\sigma$가 없으면 층을 쌓아도

$$
W_2 (W_1 x) = (W_2 W_1) x = W' x
$$

**아무리 깊어도 선형모델 하나로 붕괴**한다. 곡선 결정경계(XOR, 두 나선)를 못 만든다. 비선형이 "깊이의 의미"를 만든다.

### 대표 활성화 함수와 미분 (역전파에서 씀)
- Sigmoid: $\sigma(z) = \dfrac{1}{1+e^{-z}}$, $\sigma'(z) = \sigma(z)(1-\sigma(z))$
- Tanh: $\sigma(z) = \tanh(z)$, $\sigma'(z) = 1 - \tanh(z)^2$
- ReLU: $\sigma(z) = \max(0, z)$, $\sigma'(z) = 1$ if $z>0$ else $0$

---

## 2. 층 쌓기 = 2층 MLP 순전파

입력 x → 은닉층 → 출력층. §1을 두 번:

$$
\begin{aligned}
z_1 &= W_1 x + b_1 &&\text{은닉층 가중합 } (W_1: \text{hid}\times\text{in},\ x: \text{in})\\
a_1 &= \sigma(z_1) &&\text{은닉층 활성화 } (a_1: \text{hid})\\
z_2 &= W_2 a_1 + b_2 &&\text{출력층 가중합 } (W_2: \text{out}\times\text{hid})\\
\hat{y} &= \text{softmax}(z_2) &&\text{확률로 변환 } (\hat{y}: \text{out})
\end{aligned}
$$

$\text{softmax}$는 출력 벡터를 "합이 1인 확률"로:

$$
\text{softmax}(z)_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
$$

---

## 3. 미니배치와 벡터화 (실제 학습의 모양)

위는 예제 1개(x가 벡터) 기준이다. 실제로는 여러 예제를 **한 행렬로 묶어** 한 번에 처리한다.
- 배치 크기 N. 입력 $X$는 (in x N) — 열 하나가 예제 하나.
- 그러면 $Z_1 = W_1 X + b_1$ 한 방에 N개 예제의 가중합이 나온다(GPU가 행렬곱을 좋아하는 이유).
- **손실은 배치 평균**: $L = \dfrac{1}{N}\sum(\text{예제별 손실})$.
- 따라서 gradient도 **배치에 대해 평균**된 값이다: $\dfrac{dL}{dW} = \dfrac{1}{N}\sum\left(\text{예제별 } \dfrac{dL}{dW}\right)$.

핵심 직관: "벡터화 = for 루프를 행렬곱으로 바꿔 GPU 병렬로 태우는 것". 수학은 예제 1개와 같고, 축(batch axis) 하나가 더 붙을 뿐.

---

## 4. 손실 함수 = 얼마나 틀렸나

분류에선 **cross-entropy**:

$$
L = -\sum_k y_k \log(\hat{y}_k)
$$

- $y$: 정답 원-핫(클래스 1이 정답이면 [0,1,0]).
- 정답 클래스 확률이 1에 가까우면 $L\to 0$, 0에 가까우면 $L\to\infty$. **"자신 있게 틀리면 크게 벌준다."**
- (회귀면 대신 $\text{MSE} = \text{mean}((\hat{y} - y)^2)$.)

**미리 알아둘 결론** (§7에서 씀): softmax+cross-entropy 조합의 미분은 기적처럼 깔끔:

$$
\frac{dL}{dz_2} = \hat{y} - y \quad (\text{"예측 - 정답"})
$$

---

## 5. 학습 = Gradient Descent (경사하강)

$L$은 파라미터 $\theta = \{W_1,b_1,W_2,b_2\}$의 함수. $L$을 낮추고 싶다.

**gradient $\nabla_\theta L$의 뜻**: $\theta$를 조금 움직였을 때 $L$이 **가장 빨리 커지는 방향**. 1차 테일러:

$$
L(\theta + d) \approx L(\theta) + \nabla_\theta L \cdot d
$$

$L$을 최대한 줄이려면 $\nabla_\theta L \cdot d$를 가장 음수로 → $d$를 $\nabla_\theta L$의 **정반대**로. 그래서:

$$
\theta \leftarrow \theta - \eta \nabla_\theta L
$$

- $\eta$(학습률) = 보폭. 작으면 굼벵이, 크면 최소점을 건너뛰어 진동/발산.
- **"왜 반대 방향?" = 증가 최대 방향의 반대가 감소 최대 방향이라서.**

---

## 6. SGD vs 배치 vs 미니배치 (gradient를 어느 데이터로 재나)

gradient를 계산할 때 데이터를 얼마나 쓰느냐:
- **배치(Full-batch) GD**: 전체 데이터로 gradient 1번 → 정확하지만 한 스텝이 무겁다.
- **SGD(확률적)**: 예제 1개로 gradient → 노이즈 크지만 빠르고, 노이즈가 오히려 지역최소 탈출에 도움.
- **미니배치**: N개(예 32~256)로 → 둘의 절충. **실전 표준.**

"확률적(stochastic)"의 뜻 = 매 스텝 데이터 일부만 보므로 gradient가 **참값의 노이즈 낀 추정치**라는 것. 이 노이즈가 학습 동역학에 중요(→ #5 그로킹, #3 최적화와 연결).

---

## 7. 역전파(Backpropagation) — 이 유닛의 심장

### 7-1. 계산 그래프로 보기
순전파는 노드(연산)와 엣지(값)로 이어진 그래프다:
```
x --W1--> z1 --sigma--> a1 --W2--> z2 --softmax,CE--> L
```
각 노드는 자기 **국소 미분**(입력 대비 출력의 미분)만 안다. 역전파 = 이 국소 미분들을 **출력에서 입력 방향으로 연쇄법칙으로 곱해 내려가는 것**. (이 그래프 관점이 #1.5 micrograd의 뼈대다.)

### 7-2. 핵심 도구: 오차신호 $\delta$
각 층의 가중합 z에 대한 손실 민감도:

$$
\delta_{L2} = \frac{dL}{dz_2} \quad (\text{출력층 오차신호})
$$

$$
\delta_{L1} = \frac{dL}{dz_1} \quad (\text{은닉층 오차신호})
$$

직관: **"이 층의 가중합 z가 최종 손실에 얼마나 책임 있나."** 층마다 $\delta$만 알면 그 층 gradient가 다 나온다.

### 7-3. 출력층 (뒤 → 앞) + 유도
softmax+CE라서:

$$
\delta_{L2} = \hat{y} - y
$$

파라미터 gradient를 **왜 이렇게 되는지** 유도하자. $z_2 = W_2 a_1 + b_2$, 원소로 쓰면 $z_2[i] = \sum_j W_2[i,j]\, a_1[j] + b_2[i]$. 그러면

$$
\frac{dL}{dW_2[i,j]} = \frac{dL}{dz_2[i]}\cdot\frac{dz_2[i]}{dW_2[i,j]} = \delta_{L2}[i]\cdot a_1[j]
$$

이건 벡터 두 개의 **바깥곱(outer product)**이고, 행렬로 쓰면:

$$
\frac{dL}{dW_2} = \delta_{L2}\, a_1^\top \quad ((\text{out}\times 1)(1\times\text{hid}) = \text{out}\times\text{hid} \leftarrow W_2\text{와 같은 모양})
$$

$$
\frac{dL}{db_2} = \delta_{L2}
$$

**"왜 전치($^\top$)가 나오나"의 답**: gradient는 $W_2$와 같은 모양(out x hid)이어야 하고, 그걸 만들려면 (out) 벡터와 (hid) 벡터의 바깥곱 $= \delta\, a_1^\top$가 유일하게 아귀가 맞는다.

### 7-4. 은닉층으로 $\delta$ 흘려보내기 + 유도
$\dfrac{dL}{dz_1}$을 연쇄법칙으로. $z_1 \to a_1 \to z_2 \to L$ 경로:

$$
\frac{dL}{da_1[j]} = \sum_i \frac{dL}{dz_2[i]}\cdot\frac{dz_2[i]}{da_1[j]} = \sum_i \delta_{L2}[i]\, W_2[i,j] = (W_2^\top \delta_{L2})[j]
$$

그다음 $a_1 = \sigma(z_1)$이므로 $\dfrac{da_1[j]}{dz_1[j]} = \sigma'(z_1[j])$ (원소별). 합치면:

$$
\delta_{L1} = (W_2^\top \delta_{L2}) \odot \sigma'(z_1)
$$

두 동작으로 읽기:
1. $W_2^\top \delta_{L2}$ : 출력 오차를 가중치의 전치로 **뒤로 끌어옴**(각 은닉뉴런의 기여 몫).
2. $\odot\, \sigma'(z_1)$ : 그 뉴런이 얼마나 "반응 중"이었는지로 **게이팅**. (ReLU 죽은 뉴런 $z\le 0$은 $\sigma'=0$ → gradient 차단.)

은닉층 파라미터:

$$
\frac{dL}{dW_1} = \delta_{L1}\, x^\top
$$

$$
\frac{dL}{db_1} = \delta_{L1}
$$

### 7-5. 패턴 = 모든 층이 같은 꼴

$$
\frac{dL}{dW_{\text{그 층}}} = \delta_{\text{그 층}}\, (\text{그 층의 입력})^\top
$$

역전파 = $\delta$를 **출력 → 입력**으로 재귀적으로 굴리는 것뿐.

### 7-6. 전체 알고리즘
```
[순전파]  z1 -> a1 -> z2 -> yhat -> L
[역전파]  delta_L2 = yhat - y
          dL/dW2 = delta_L2 @ a1^T ;  dL/db2 = delta_L2
          delta_L1 = (W2^T @ delta_L2) * sigma'(z1)
          dL/dW1 = delta_L1 @ x^T  ;  dL/db1 = delta_L1
[갱신]    각 파라미터 <- 파라미터 - eta * (그 gradient)
```
(배치면 $\dfrac{dL}{dW}$들은 배치에 대해 평균/합.)

### 7-7. 왜 "역"방향이 효율적인가
파라미터마다 따로 수치미분하면 파라미터 수 P에 대해 순전파 P번 → $O(P^2)$.
역전파는 **순전파 1번 + 역전파 1번 = $O(P)$**. 딥러닝이 현실적으로 학습 가능한 근본 이유.

---

## 8. 가중치 초기화 — 0으로 하면 안 되는 이유 (대칭성)

모든 가중치를 0(또는 같은 값)으로 두면: 같은 층의 모든 뉴런이 **완전히 똑같은 순전파·똑같은 gradient**를 받아 **영원히 같은 값으로 함께 움직인다**(대칭이 안 깨짐). 뉴런이 여러 개여도 사실상 1개와 같아짐.
→ 그래서 **작은 무작위 값**으로 초기화해 대칭을 깬다. "얼마나 작게/어떻게"가 학습 안정성을 좌우 → 정식 취급은 #2.5(Xavier/He 초기화).

---

## 9. Gradient Checking (역전파가 맞는지 검증)
수치미분과 비교:

$$
\text{수치 gradient} \approx \frac{L(\theta+\epsilon) - L(\theta-\epsilon)}{2\epsilon} \quad (\epsilon \text{ 예: } 10^{-5})
$$

이 값과 역전파의 해석적 gradient가 거의 같으면(상대오차 $\sim 10^{-7}$) 구현이 맞다. → #1 실습 산출물 = 이 비교표.

---

## 10. 심화 연결점 (다음 유닛)
- **Vanishing/Exploding gradient**: 깊으면 $\delta$가 뒤로 갈수록 $\sigma'$·$W^\top$가 계속 곱해져 0으로 사라지거나 폭발 → #2.5.
- **자동미분**: §7-1의 계산그래프+$\delta$ 재귀를 자동화한 게 PyTorch `.backward()` → #1.5 micrograd에서 직접 구현.
- **최적화 개선**: 순수 SGD의 한계(느림·진동) → 모멘텀·Adam·스케줄 → #3.

---

## 11. (선택 심화) 보편근사정리
은닉층이 충분히 넓은 2층 MLP는 임의의 연속함수를 원하는 정확도로 근사할 수 있다(Universal Approximation). "왜 이 단순한 구조가 복잡한 걸 표현하나"의 이론적 근거. 단 "표현 가능"과 "학습으로 실제 도달 가능"은 다른 문제(그래서 최적화·데이터·깊이가 중요).

---

## 12. 자가 점검 (말로 설명해볼 것)
1. 비선형 활성화가 없으면 왜 깊은 신경망이 무의미해지나?
2. gradient의 "반대" 방향으로 이동하는 이유는? (한 문장)
3. $\dfrac{dL}{dW_2} = \delta_{L2}\, a_1^\top$ 에서 전치($^\top$)와 바깥곱이 왜 나오나?
4. $\delta_{L1} = (W_2^\top \delta_{L2}) \odot \sigma'(z_1)$ 의 두 부분은 각각 무슨 일을 하나?
5. 가중치를 전부 0으로 초기화하면 왜 안 되나?
6. 역전파는 왜 파라미터별 수치미분보다 빠른가?

---

## 13. 한 줄 요약
순전파로 예측하고, 손실로 틀린 정도를 재고, **역전파로 각 가중치의 책임(gradient)을 계산그래프 위에서 뒤→앞으로 재귀 계산**해, 그 반대 방향으로 조금씩 고친다. 이게 신경망 학습의 전부다.

---

### 부록 A. $\dfrac{dL}{dz_2} = \hat{y} - y$ 유도 (선택 심화)
softmax $\hat{y}_k = \dfrac{e^{z_k}}{\sum_j e^{z_j}}$, cross-entropy $L = -\sum_k y_k \log(\hat{y}_k)$.
$\dfrac{dL}{dz_i}$를 전개하면 softmax 미분항($\dfrac{d\hat{y}_k}{dz_i} = \hat{y}_i(\delta_{ik} - \hat{y}_k)$)과 로그 미분이 상쇄되어

$$
\frac{dL}{dz_i} = \hat{y}_i - y_i
$$

만 남는다(정답 원-핫이라 $\sum_k y_k = 1$인 게 핵심). 손으로 한 번 전개하면 각인된다 — #1.5 직전에 해보면 좋다.

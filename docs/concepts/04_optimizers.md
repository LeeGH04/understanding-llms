# Unit #3 — 옵티마이저: SGD → Momentum → Adam → AdamW (+ Warmup·Cosine 스케줄)

> 로드맵 유닛 #3의 개념 본문. 읽고 이해하는 문서. 수식은 LaTeX로 표기한다.
> 표기: 행렬곱은 인접 표기(구분자 없이 나란히 씀), $\odot$ = 원소별 곱(element-wise), $^\top$ = 전치, $\sqrt{\cdot}$ = 제곱근, $\sum_k$ = $k$에 대한 합, $\text{grad}_L$ = $L$의 gradient.
> 선수: #1(backprop — gradient가 어디서 오는가), #2.5(초기화·정규화 — 옵티마이저가 만나는 손실면의 모양을 결정).

---

## 0. 이 유닛에서 답할 질문

같은 손실 함수, 같은 gradient인데 **"그 gradient로 어떻게 갱신하느냐"만 바꿔도** 왜 수렴 속도와 최종 성능이 이렇게 달라지는가? 순수 SGD의 두 가지 한계(진동, 노이즈) → 관성으로 완화하는 **Momentum** → 파라미터마다 다른 학습률을 자동으로 매기는 **Adam** → weight decay를 gradient에서 떼어낸 **AdamW** → 학습률 자체를 스텝에 따라 바꾸는 **warmup+cosine 스케줄**까지, 왜 이 순서로 진화했는지 하나씩 유도한다.

---

## 1. 출발점 — 순수 SGD의 두 가지 문제

#1 §5~§6에서 본 규칙:

$$
\theta \leftarrow \theta - \eta \cdot \text{grad}_L
$$

**문제 1 — 방향별 곡률이 다르면 지그재그친다.**
손실면이 타원형(한 방향은 가파르고 한 방향은 완만)이라고 하자:

$$
L(w_1, w_2) = w_1^2 + 10 w_2^2
$$

$w_2$ 방향의 곡률(2차 미분 20)이 $w_1$ 방향(2차 미분 2)보다 10배 가파르다. gradient는 $\text{grad}_L = (2w_1, 20w_2)$. 같은 $\eta$를 두 방향에 다 쓰면 — $w_2$ 방향은 한 스텝에 너무 크게 튀어 반대편으로 넘어갔다 돌아왔다(진동)를 반복하고, $w_1$ 방향은 굼벵이처럼 느리다. **$\eta$를 키우면 $w_2$가 발산하고, $\eta$를 줄이면 $w_1$이 거의 안 움직인다** — 하나의 스칼라 학습률로는 두 요구를 동시에 만족 못 시킨다.

**문제 2 — 미니배치 노이즈.**
#1 §6에서 본 것처럼 미니배치 gradient는 참값의 노이즈 낀 추정치다. 매 스텝 방향이 흔들리면 파라미터가 뚜렷한 하강 경로 없이 갈지자로 표류한다.

두 문제의 공통 처방: **"이번 스텝의 gradient 하나만 보고 판단하지 말고, 과거의 누적된 정보를 같이 쓰자."** 이 아이디어가 Momentum과 Adam 둘 다의 뿌리다.

---

## 2. Momentum — 관성

**직관**: 마찰 없는 골짜기를 굴러 내려가는 공. 매 순간의 경사(gradient)뿐 아니라 지금까지 쌓아온 속도(velocity)도 함께 작용한다. 진동하는 방향(공이 좌우로 자주 방향을 바꾸는 방향)은 속도가 서로 상쇄되어 줄어들고, 일관되게 한쪽으로 미는 방향은 속도가 계속 더해져 가속된다.

**수식**:

$$
\begin{aligned}
v_t &= \beta \cdot v_{t-1} + \text{grad}_L(\theta_{t-1}) \\
\theta_t &= \theta_{t-1} - \eta \cdot v_t
\end{aligned}
$$

$\beta$(보통 0.9)는 과거 속도를 얼마나 유지할지. $v_0 = 0$에서 시작.

**$v_t$가 gradient의 지수이동평균(EMA)이라는 것 확인**: 재귀식을 풀어 펼치면

$$
v_t = \text{grad}_t + \beta \cdot \text{grad}_{t-1} + \beta^2 \cdot \text{grad}_{t-2} + \cdots + \beta^t \cdot \text{grad}_0
$$

최근 gradient는 가중치 1(정확히는 $\beta^0$), $t$스텝 전 gradient는 가중치 $\beta^t$로 지수적으로 감쇠. $\beta=0.9$면 10스텝 전 gradient의 가중치는 $0.9^{10} \approx 0.35$, 50스텝 전은 $0.9^{50} \approx 0.005$로 사실상 무시됨 — "최근 몇 스텝의 가중 평균"이라는 뜻이다.

**숫자 예제**: $\beta=0.9$, 연속된 gradient가 $g_1=1, g_2=-1, g_3=1, g_4=-1$(부호가 계속 바뀌는 진동 축)이라 하자.

$$
\begin{aligned}
v_1 &= 0.9 \cdot 0 + 1 = 1 \\
v_2 &= 0.9 \cdot 1 + (-1) = -0.1 \\
v_3 &= 0.9 \cdot (-0.1) + 1 = 0.91 \\
v_4 &= 0.9 \cdot 0.91 + (-1) = -0.181
\end{aligned}
$$

가공되지 않은 gradient는 매번 $\pm 1$로 요동치지만, 진동 축에서는 부호 상쇄로 크기가 억제되어 유계로 머문다(일관 축의 $1 \to 1.9 \to 2.71 \to 3.44$ 누적 증폭과 대비) — 부호가 반대인 항끼리 상쇄되기 때문이다. **진동 축에서 유효 스텝 크기가 줄어든다.** 반대로 gradient가 계속 같은 부호($g=1,1,1,1$)면

$$
v_1=1,\quad v_2=1.9,\quad v_3=2.71,\quad v_4=3.44,\ \ldots
$$

로 계속 커진다 — **일관된 축에서는 가속**. 이게 "관성"의 정체다.

**왜 §1의 두 문제를 완화하는가**: 진동(문제1)은 부호가 자주 바뀌는 성분이므로 EMA가 상쇄시켜 죽이고, 노이즈(문제2)도 EMA가 여러 스텝을 평균 내어 스무딩한다.

(참고: Nesterov Momentum은 $\theta - \eta\beta v_{t-1}$ 지점에서 미리 gradient를 재서 "한 발 앞서 보고 보정"하는 변형이지만, 이 유닛의 핵심 갈래는 아니므로 개념만 언급하고 넘어간다.)

---

## 3. 적응적 학습률로 가는 길 — AdaGrad → RMSProp

Momentum은 "방향"을 관성으로 다듬었지만, 여전히 **모든 파라미터가 같은 스칼라 $\eta$**를 공유한다. 그런데 파라미터마다 gradient의 크기·빈도가 전혀 다르다 — 예를 들어 임베딩 테이블의 희귀 단어 행은 gradient가 어쩌다 한 번 크게 튀고, 자주 쓰이는 파라미터는 매 스텝 자잘하게 계속 움직인다. **"파라미터별로 학습률을 다르게 주자"**는 아이디어가 필요하다.

**AdaGrad**: 각 파라미터의 gradient 제곱을 처음부터 누적:

$$
\begin{aligned}
G_t &= G_{t-1} + \text{grad}_t^2 \\
\theta_t &= \theta_{t-1} - \eta \cdot \frac{\text{grad}_t}{\sqrt{G_t} + \epsilon}
\end{aligned}
$$

gradient가 컸던(활발했던) 파라미터는 $G_t$가 커져서 나눗셈으로 학습률이 작아지고, gradient가 작았던 파라미터는 상대적으로 큰 학습률을 유지 — 파라미터별 적응의 첫 형태. **문제**: $G_t$는 계속 더하기만 해서 단조증가 → 학습이 오래될수록 모든 파라미터의 유효 학습률이 결국 0으로 죽는다.

**RMSProp**: 누적합 대신 **지수이동평균(EMA)**으로 바꿔 "옛날 정보는 잊는다":

$$
\begin{aligned}
v_t &= \beta_2 \cdot v_{t-1} + (1-\beta_2) \cdot \text{grad}_t^2 \\
\theta_t &= \theta_{t-1} - \eta \cdot \frac{\text{grad}_t}{\sqrt{v_t} + \epsilon}
\end{aligned}
$$

이제 $v_t$는 §2의 momentum과 같은 EMA 구조이지만 대상이 $\text{grad}$가 아니라 $\text{grad}^2$(2차 모멘트, uncentered second moment — 평균을 뺀 분산이 아니라 "제곱의 평균"이라는 점에 주의)다. 죽지 않고 최근 gradient 크기 수준에 계속 적응한다. **이것이 Adam의 $v_t$ 절반의 기원이다.**

---

## 4. Adam = Momentum(1차 모멘트) + RMSProp(2차 모멘트) + 편향보정

Adam(Adaptive Moment Estimation)은 §2의 $m_t$(gradient 자체의 EMA, 1차 모멘트)와 §3의 $v_t$(gradient 제곱의 EMA, 2차 모멘트)를 **동시에** 쓰고, 초기 스텝의 편향(bias)까지 보정한다.

**수식**:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\,\text{grad}_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\,\text{grad}_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^{t}} \\
\hat{v}_t &= \frac{v_t}{1-\beta_2^{t}} \\
\theta_t &= \theta_{t-1} - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
\end{aligned}
$$

($m_t$는 1차 모멘트로 gradient 평균 추정, $v_t$는 2차 모멘트로 gradient 제곱 평균 추정, $\hat{m}_t, \hat{v}_t$는 각각의 편향보정 값이다.)

기본값: $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$. shape 확인: $m_t, v_t, \hat{m}_t, \hat{v}_t$는 모두 $\theta$와 정확히 같은 shape인 **원소별(element-wise)** 연산 — 행렬곱이 아니라, 파라미터 하나하나가 각자 자기 자신의 $m, v$를 독립적으로 들고 있다.

### 왜 편향보정이 필요한가

$m_0=0, v_0=0$에서 시작하면 초반 몇 스텝은 EMA가 "0 쪽으로 당겨진" 편향 상태다. §2처럼 펼치면:

$$
m_t = (1-\beta_1) \sum_{k=1}^{t} \beta_1^{t-k} \cdot \text{grad}_k
$$

만약 모든 $\text{grad}_k$의 기댓값이 같은 값 $g$라면(정상 상태 근사),

$$
E[m_t] = (1-\beta_1) g \sum_{k=1}^{t} \beta_1^{t-k} = (1-\beta_1) g \cdot \frac{1-\beta_1^{t}}{1-\beta_1} = g\,(1-\beta_1^{t})
$$

즉 $E[m_t] = g(1-\beta_1^{t})$이지 $g$가 아니다 — $t$가 작을수록 $(1-\beta_1^{t})$가 0에 가까워 $m_t$가 참값 $g$보다 훨씬 작게 나온다(**편향**). 그래서 $(1-\beta_1^{t})$로 나눠 $\hat{m}_t = m_t/(1-\beta_1^{t})$ 하면 $E[\hat{m}_t] = g$로 보정된다. $v_t$도 동일 논리.

**숫자 예제**: $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$, 첫 스텝 $\text{grad}_1 = 1.0$이라 하자($m_0=v_0=0$).

$$
\begin{aligned}
m_1 &= 0.9 \cdot 0 + 0.1 \cdot 1.0 = 0.1 \\
v_1 &= 0.999 \cdot 0 + 0.001 \cdot 1.0^2 = 0.001
\end{aligned}
$$

$$
\begin{aligned}
\hat{m}_1 &= \frac{0.1}{1-0.9^{1}} = \frac{0.1}{0.1} = 1.0 \\
\hat{v}_1 &= \frac{0.001}{1-0.999^{1}} = \frac{0.001}{0.001} = 1.0
\end{aligned}
$$

$$
\text{update} = \eta \cdot \frac{\hat{m}_1}{\sqrt{\hat{v}_1}+\epsilon} = \eta \cdot \frac{1.0}{1.0+10^{-8}} \approx \eta
$$

보정 전 $m_1=0.1, v_1=0.001$만 썼다면 $0.1/\sqrt{0.001} \approx 3.16$ 배로 왜곡된 스텝이 나왔을 것이다. 편향보정 덕에 첫 스텝부터 "gradient 크기 그대로"의 정상적인 유효 스텝이 나온다 — **보정이 없으면 초기 스텝이 실제보다 작게(또는 $\hat{v}$ 쪽이 더 빨리 죽어 상대적으로 크게) 왜곡된다.**

### "파라미터별 적응 학습률"의 의미

$\sqrt{\hat{v}_t}$가 큰 파라미터(그동안 gradient가 크고 요동쳤던 파라미터)는 나눗셈으로 유효 학습률이 작아지고, $\sqrt{\hat{v}_t}$가 작은 파라미터(gradient가 작고 잔잔했던 파라미터, 예: 희귀 토큰 임베딩)는 상대적으로 큰 유효 학습률을 받는다. 결과적으로 **모든 파라미터가 "자기 자신의 최근 gradient 스케일"로 정규화된 스텝을 밟는다** — 이것이 "적응적(adaptive)"이라는 이름의 근거다.

---

## 5. AdamW — weight decay를 gradient에서 분리

### L2 정규화와 weight decay, SGD에서는 왜 같은가

손실에 L2 페널티를 더한다:

$$
L_{\text{reg}} = L + \frac{\lambda}{2} \sum \theta^2
$$

이걸 $\theta$로 미분하면 $\text{grad}_{L_{\text{reg}}} = \text{grad}_L + \lambda \theta$. 순수 SGD에 넣으면:

$$
\begin{aligned}
\theta &\leftarrow \theta - \eta(\text{grad}_L + \lambda \theta) = \theta - \eta\,\text{grad}_L - \eta\lambda\theta \\
&= (1-\eta\lambda)\theta - \eta\,\text{grad}_L
\end{aligned}
$$

매 스텝 $\theta$를 $(1-\eta\lambda)$ 배로 줄이는 것과 완전히 같다 — **순수 SGD에서는 "L2 정규화"와 "weight decay"가 수학적으로 동일한 연산**이다.

### Adam에서는 왜 달라지는가 — 여기가 핵심

L2 페널티를 그대로 Adam에 넣으면 $\text{grad}_L + \lambda \theta$ 전체가 $m_t, v_t$ 계산에 흡수된다. 문제는 $v_t$(2차 모멘트)가 **이 decay 항까지 포함해서** 스케일을 추정한다는 점이다: gradient가 원래 크고 요동치던 파라미터는 $\hat{v}$가 커서 decay 항 $\lambda\theta$까지 $\sqrt{\hat{v}}$로 나눠져 **실제로 적용되는 decay 크기가 파라미터마다 제멋대로 달라진다.** 원래 weight decay의 의도("모든 가중치를 균일하게 조금씩 줄여 과적합을 막는다")가 Adam의 적응적 스케일링에 의해 왜곡되는 것이다.

**AdamW의 해법**: decay 항을 $\text{grad}_L$ 계산·$m_t$·$v_t$ 추정에서 완전히 빼고, 최종 갱신식에 **별도의 독립적인 항**으로 직접 더한다:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)\,\text{grad}_L(\theta_{t-1}) \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)\,\text{grad}_L(\theta_{t-1})^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^{t}}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^{t}}
\end{aligned}
$$

(위 $m_t, v_t$는 decay 없는 순수 gradient만으로 계산된다.)

$$
\theta_t = \theta_{t-1} - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon} + \lambda \theta_{t-1} \right)
$$

$\lambda\theta_{t-1}$ 항은 $\sqrt{\hat{v}}$로 나눠지지 않는다 — **모든 파라미터가 똑같은 비율 $\eta\lambda$만큼 균일하게 줄어든다.** 이게 "decoupled"(분리된) weight decay라는 이름의 이유(Loshchilov & Hutter, 2019).

**핵심 차이 한 문장**: L2는 손실 함수 자체를 바꿔 gradient를 통해 *간접적으로* decay를 유도하므로 Adam의 적응적 스케일링에 왜곡되고, (AdamW의) weight decay는 gradient 경로와 무관하게 파라미터를 *직접* 균일하게 줄인다.

**숫자 예제로 왜곡 확인**: 두 파라미터 A($\hat{v}_A = 4$, gradient가 크고 요동)와 B($\hat{v}_B = 0.01$, gradient가 작고 안정)가 있고, 둘 다 현재 $\theta=1.0, \lambda=0.1, \eta=0.01$이라 하자.

*L2 방식* (decay가 $\hat{v}$에 흡수, 대략적 비교를 위해 decay 기여분만 따로 근사): decay 항 $\lambda\theta=0.1$이 $\sqrt{\hat{v}}$로 나눠짐 →

$$
\begin{aligned}
A&: \frac{0.1}{\sqrt{4}} = 0.05\\
B&: \frac{0.1}{\sqrt{0.01}} = 1.0
\end{aligned}
$$

같은 $\lambda$인데 실제 적용되는 decay 크기가 A와 B에서 **20배** 차이난다 — 의도한 "균일한 축소"가 전혀 아니다.

*AdamW 방식*: decay 항이 $\sqrt{\hat{v}}$와 무관하게 항상 $\eta\lambda\theta = 0.01 \cdot 0.1 \cdot 1.0 = 0.001$로 **A, B 동일**. 이게 원래 weight decay가 의도한 그림이다.

---

## 6. Warmup + Cosine 스케줄 — 왜 표준이 되었나

### Warmup이 필요한 이유

학습 초반 몇 스텝은 두 가지 이유로 불안정하다.
1. 파라미터가 랜덤 초기화 상태라 gradient 추정이 노이즈가 크고 신뢰도가 낮다.
2. Adam의 $\hat{v}_t$가 아직 안정화되지 않은 극초반(§4의 편향보정을 하더라도 표본 수 자체가 적어 추정 분산이 큼)에는 유효 학습률의 분산이 크다 — 처음부터 목표 학습률을 그대로 쓰면 몇몇 파라미터가 큰 스텝으로 튀어 발산하거나 손실이 초반에 스파이크를 찍을 위험이 있다.

그래서 처음 $T_{\text{warmup}}$ 스텝 동안 학습률을 0(또는 매우 작은 값)에서 목표값 $\eta_{\max}$까지 **서서히**(보통 선형으로) 올린다:

$$
\eta_t = \eta_{\max} \cdot \frac{t}{T_{\text{warmup}}} \quad \text{for } t \le T_{\text{warmup}}
$$

모델이 "일단 그럴듯한 방향"을 잡을 시간을 준 뒤에야 본격적인 학습률로 넘어가는 것이다.

### Cosine annealing이 필요한 이유

warmup 이후엔 학습률을 서서히 낮춰야 한다(초반의 큰 스텝으로 대략적인 영역을 찾았으면, 후반엔 세밀하게 정착해야 손실 최소점 근처에서 진동하지 않는다). 코사인 곡선을 쓴다:

$$
\eta_t = \eta_{\min} + 0.5(\eta_{\max}-\eta_{\min})\left(1+\cos\!\left(\pi \cdot \frac{t - T_{\text{warmup}}}{T - T_{\text{warmup}}}\right)\right)
$$

$t=T_{\text{warmup}}$일 때 $\cos(0)=1$ → $\eta=\eta_{\max}$, $t=T$(학습 끝)일 때 $\cos(\pi)=-1$ → $\eta=\eta_{\min}$. **왜 계단식(step decay)보다 코사인인가**: 코사인은 초·중반엔 감소가 완만해 탐색을 오래 유지하다가, 후반으로 갈수록 감소 기울기가 가팔라져 수렴 지점 근처에서 빠르게 세밀화된다 — 사람이 "몇 스텝에서 몇 배로 낮출지" 수동으로 변곡점을 튜닝해야 하는 계단식과 달리, **하나의 매끄러운 곡선으로 자동으로 그 역할을 한다.**

**숫자 예제**: $T=1000, T_{\text{warmup}}=100, \eta_{\max}=10^{-3}, \eta_{\min}=0$.

$$
\begin{aligned}
t=0 &: \eta = 10^{-3} \cdot \tfrac{0}{100} = 0\\
t=50 &: \eta = 10^{-3} \cdot \tfrac{50}{100} = 5.0\times10^{-4}\\
t=100 &: \eta = 10^{-3}\ (\text{warmup 종료, 피크}) = 1.0\times10^{-3}\\
t=300 &: \cos\!\left(\tfrac{\pi \cdot 200}{900}\right)=\cos(0.698)\approx 0.766 \ \to\ \eta \approx 0.5\times10^{-3}(1+0.766) = 8.83\times10^{-4}\\
t=600 &: \cos\!\left(\tfrac{\pi \cdot 500}{900}\right)=\cos(1.745)\approx -0.174 \ \to\ \eta \approx 0.5\times10^{-3}(1-0.174) = 4.13\times10^{-4}\\
t=1000 &: \cos\!\left(\tfrac{\pi \cdot 900}{900}\right)=\cos(\pi)=-1 \ \to\ \eta = 0
\end{aligned}
$$

학습률-스텝 곡선을 그리면 0→(선형 상승)→피크→(코사인 하강)→0의 완만한 "언덕" 모양이 나온다.

---

## 7. 심화 연결점

- **#1(backprop)**: 여기서 다룬 모든 옵티마이저의 입력은 결국 #1에서 유도한 $\text{grad}_L$이다. 옵티마이저는 "그 gradient로 무엇을 하느냐"만 바꾼다.
- **#2.5(정규화·초기화·잔차)**: 좋은 초기화·정규화가 없으면 옵티마이저가 아무리 좋아도 gradient 자체가 소실/폭발해 무의미하다 — 옵티마이저 비교 실험 전에 반드시 먼저 잡아야 하는 전제.
- **#2.7(수치 정밀도·메모리)**: fp16 mixed precision에서 Adam의 $\epsilon$과 $\hat{v}$가 작은 값일 때 fp16 표현 범위 하한 근처에서 언더플로에 취약하다 — 그래서 $\epsilon$을 fp16 환경에선 더 크게 잡거나 $v_t$를 fp32로 유지하는 실무적 트릭이 있다.
- **#5(이중하강·그로킹)**: 그로킹은 weight decay(AdamW의 $\lambda$)·학습률·시드에 극도로 민감하다 — AdamW 없이는(또는 decay가 0이면) 그로킹이 아예 관찰되지 않는 경우가 흔하다.
- **#4(스케일링 법칙)**: 모델 크기별 스케일링 곡선을 깨끗이 뽑으려면 학습률 스케줄(warmup 길이, cosine 총 스텝 수)을 모델 크기와 무관하게 **통제 변수로 고정**해야 한다 — 스케줄이 다르면 어느 게 "크기 효과"고 어느 게 "스케줄 효과"인지 구분 불가.

---

## 8. 자가 점검 (말로 설명해볼 것)

1. SGD가 방향별 곡률이 다른 손실면에서 왜 지그재그치는가? Momentum은 이걸 어떻게 완화하는가?
2. Adam의 $\hat{v}$(2차 모멘트, 편향보정 후)이 하는 일을 한 문장으로.
3. Adam에서 편향보정($1-\beta_1^{t}$로 나누기)이 없으면 초기 스텝에 어떤 문제가 생기는가?
4. AdamW가 L2 정규화와 정확히 뭐가 다른가? SGD에서는 왜 둘이 같은데 Adam에서는 왜 달라지는가?
5. warmup이 없으면 학습 초반에 어떤 위험이 있는가?
6. 왜 계단식 학습률 감소 대신 cosine을 표준으로 쓰는가?

---

## 9. 한 줄 요약

Momentum은 gradient의 지수이동평균으로 "관성"을 주고, Adam은 여기에 gradient 제곱의 지수이동평균(RMSProp 계열)까지 더해 **파라미터마다 다른 적응 학습률**을 자동으로 매기며(편향보정으로 초기 왜곡을 잡고), AdamW는 weight decay를 이 적응적 스케일링에서 **분리**해 모든 파라미터를 균일하게 줄이고, warmup+cosine 스케줄은 학습률 자체를 "천천히 올렸다 매끄럽게 내리는" 곡선으로 관리해 초반 불안정과 후반 세밀 수렴을 동시에 잡는다.

---

## 10. 부록

### 부록 A. Adam 편향보정 완전 유도

$\text{grad}_k$의 참값(정상 상태 기댓값)을 $g$로 근사하고 $m_t = (1-\beta_1)\sum_{k=1}^{t}\beta_1^{t-k}\,\text{grad}_k$에 기댓값을 씌우면:

$$
E[m_t] = (1-\beta_1) g \sum_{k=1}^{t} \beta_1^{t-k}
$$

등비수열 합 $\sum_{k=1}^{t}\beta_1^{t-k} = \sum_{j=0}^{t-1}\beta_1^{j} = \dfrac{1-\beta_1^{t}}{1-\beta_1}$ ($j=t-k$로 치환, $j$는 0부터 $t-1$까지)를 대입하면:

$$
E[m_t] = (1-\beta_1) g \cdot \frac{1-\beta_1^{t}}{1-\beta_1} = g\,(1-\beta_1^{t})
$$

따라서 $\hat{m}_t = m_t/(1-\beta_1^{t})$로 나누면 $E[\hat{m}_t] = g$로 편향이 정확히 상쇄된다. $v_t$도 $\text{grad}_k^2$의 참값을 $v$로 두면 완전히 같은 유도로 $E[\hat{v}_t] = v$.

### 부록 B. AdamW 전체 알고리즘 (pseudocode)

```
입력: theta_0, eta, beta1=0.9, beta2=0.999, eps=1e-8, lambda(decay), T
m_0 = 0, v_0 = 0
for t = 1 .. T:
    grad_t = compute_grad_L(theta_{t-1})          # decay 없는 순수 손실 gradient
    m_t = beta1*m_{t-1} + (1-beta1)*grad_t
    v_t = beta2*v_{t-1} + (1-beta2)*grad_t^2
    m_hat_t = m_t / (1 - beta1^t)
    v_hat_t = v_t / (1 - beta2^t)
    eta_t = schedule(t)                            # warmup+cosine 등
    theta_t = theta_{t-1} - eta_t * ( m_hat_t/(sqrt(v_hat_t)+eps) + lambda*theta_{t-1} )
```

### 부록 C. 자주 쓰는 기본값

```
beta1 = 0.9
beta2 = 0.999            # 0.95도 대형 LLM 학습에서 종종 사용(2차 모멘트를 더 빨리 잊음)
eps   = 1e-8              # fp16/mixed precision에선 1e-6~1e-4로 키우기도 함(#2.7)
lambda(weight decay) = 0.01 ~ 0.1  (모델·데이터 규모에 따라 sweep)
```

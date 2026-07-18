# Unit #7 — 강화학습 정렬: RLHF · PPO · DPO · 추론모델 RL (개념 · 완전판)

> 로드맵 유닛 #7의 개념 본문. 읽고 이해하는 문서. 수식은 LaTeX로 표기한다.
> 표기: 행렬곱은 인접 표기, $\odot$ = 원소별 곱, $\mathbb{E}[\cdot]$ = 기댓값, $\mathrm{KL}(p \,\Vert\, q)$ = $p$와 $q$의 쿨백-라이블러 발산, $\pi$ = 정책(policy, 언어모델), $\pi_{\text{ref}}$ = 참조 정책(보통 SFT 직후 모델), $x$ = 프롬프트, $y$ = 응답, $\sigma$ = 로지스틱 함수, $\sum_y$ = 응답 공간에 대한 합.
> 선수: #6b LoRA/QLoRA(자원 절감 없이는 이 유닛의 일부 실험이 T4에서 불가능), #1 역전파·gradient, #3 Adam.

---

## 0. 이 유닛에서 답할 질문
사전학습(그리고 SFT)된 언어모델은 "다음 토큰을 그럴듯하게 잇는 것"을 배웠을 뿐, "사람이 선호하는 응답"을 배운 게 아니다. 이 간극을 어떻게 강화학습으로 메우는가(RLHF)? 정책이 보상을 최대화하도록 밀어붙이면서도 원본에서 너무 벗어나지 않게 막는 **KL 제약**은 왜 필수인가? PPO의 **클리핑**은 정확히 무엇을 방지하는가? DPO는 어떻게 보상모델도 RL 루프도 없이 **같은 최적해**에 도달하는가(닫힌형 유도로 확인) — 그리고 최근 추론모델들이 쓰는 **검증가능 보상 RL(GRPO 계열)**은 기존 RLHF와 무엇이 다른가?

---

## 1. 왜 "다음 토큰 예측"만으론 부족한가

사전학습(#2b 미니GPT)의 목적함수는 $-\log P(\text{다음 토큰} \mid \text{이전 토큰들})$ — 학습 코퍼스에 있는 텍스트의 통계를 재현하는 것이다. 그런데 우리가 원하는 건 "이 프롬프트에 대해 사람이 유용하고 정직하고 안전하다고 평가할 응답"이다. 이 목표는:
- 학습 코퍼스에 명시적 레이블로 존재하지 않는다(코퍼스는 "좋은 응답 vs 나쁜 응답" 쌍이 아니라 그냥 텍스트다).
- **미분 가능한 손실로 직접 표현하기 어렵다** — "이 응답이 얼마나 좋은가"는 사람의 판단이지 코퍼스 안의 다음 토큰이 아니다.

RLHF(Reinforcement Learning from Human Feedback)의 해법: 사람의 판단을 **보상모델**로 흉내 낸 다음, 그 보상을 최대화하도록 정책(언어모델)을 강화학습으로 조정한다.

---

## 2. RLHF 파이프라인 — 3단계

```
1) SFT (Supervised Fine-Tuning)
   사람이 쓴 (프롬프트, 좋은 응답) 쌍으로 지도학습 파인튜닝
   → 이후 모든 단계의 시작점이자 "너무 벗어나면 안 되는 기준점" pi_ref

2) 보상모델(Reward Model, RM) 학습
   같은 프롬프트에 대한 응답 두 개(y_w = 더 선호됨, y_l = 덜 선호됨)를
   사람이 비교 평가한 데이터로, "더 선호되는 쪽에 더 높은 점수"를 주는
   스칼라 함수 r(x,y)를 학습

3) RL로 정책 파인튜닝
   pi_ref에서 시작해, r(x,y)를 최대화하되 pi_ref에서 너무 멀어지지 않도록
   KL 제약을 걸고 정책을 업데이트 (PPO가 표준적으로 쓰인 방법)
```

이 문서는 2)와 3)을 판다. (1) SFT는 #2b의 지도학습과 동일한 손실 구조다.

---

## 3. 보상모델 — Bradley-Terry로 "선호"를 점수로 바꾸기

사람은 절대 점수(예: "이 응답은 7.3점")를 매기기 어렵지만 **상대 비교**("A가 B보다 낫다")는 훨씬 잘한다. 그래서 데이터는 비교쌍 $(x, y_w, y_l)$(w=win, l=lose) 형태다. 이걸 점수 함수로 바꾸는 표준 모델이 **Bradley-Terry 모델**:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)
$$

직관: 두 응답의 보상 점수 차이가 클수록 "w가 이길 확률"이 1에 가까워진다($\sigma$가 큰 양수에서 1, 큰 음수에서 0). 보상모델은 이 확률을 사람의 실제 선택과 맞추도록 **음의 로그가능도**로 학습된다:

$$
L_{\text{RM}} = -\mathbb{E}_{(x,y_w,y_l)\sim D}\Big[ \log \sigma\big(r(x,y_w) - r(x,y_l)\big) \Big]
$$

$r$은 보통 사전학습/SFT 모델과 같은 Transformer 백본에 스칼라 출력 head를 붙인 것이다. 이 손실은 $r(x,y_w)$이 $r(x,y_l)$보다 크도록만 밀어붙인다 — **절대 스케일은 정해지지 않는다**($r$에 상수를 더해도 차이는 불변). 이 성질이 나중에 §7 DPO 유도에서 중요해진다.

---

## 4. RL 목적함수 — 보상 최대화 + KL 제약

보상모델이 있으면 이제 정책을 "보상을 최대화하도록" 학습시키면 될 것 같다:

$$
\max_{\pi} \ \mathbb{E}_{x\sim D,\, y\sim \pi(\cdot\mid x)} \big[ r(x,y) \big]
$$

하지만 이것만 쓰면 실패한다. 이유(**reward hacking / over-optimization**):
- 보상모델 $r$은 사람의 진짜 선호를 **근사**한 것일 뿐이고, 학습 분포 밖의 입력에서는 부정확하다.
- 정책이 $r$을 그대로 최대화하도록 자유롭게 움직이면, $r$이 (잘못) 높은 점수를 주는 **이상한 응답**(같은 문구 반복, 부자연스러운 아첨, 문법이 깨졌지만 RM이 못 잡아내는 패턴)으로 수렴해버릴 수 있다 — "시험 문제(RM)는 잘 풀지만 진짜 목표(사람 선호)는 못 만족"하는 Goodhart's Law 현상.
- 게다가 $\pi_{\text{ref}}$가 갖고 있던 언어 능력·다양성·안전성을 급격히 잃어버릴(mode collapse) 위험도 있다.

그래서 **원본($\pi_{\text{ref}}$)에서 너무 벗어나지 못하게** 페널티를 건다:

$$
\max_{\pi} \ \mathbb{E}_{x\sim D,\, y\sim \pi(\cdot\mid x)} \big[ r(x,y) \big] - \beta \, \mathrm{KL}\big( \pi(\cdot\mid x) \,\Vert\, \pi_{\text{ref}}(\cdot\mid x) \big)
$$

$$
\mathrm{KL}\big(\pi \,\Vert\, \pi_{\text{ref}}\big) = \sum_y \pi(y\mid x) \log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)}
$$

두 분포가 같으면 0, 정책이 참조에서 멀어질수록 커진다. $\beta$는 "보상을 얼마나 밀어붙일지 vs 원본을 얼마나 지킬지"의 트레이드오프 다이얼. **KL이 하는 일은 정확히 "정규화(regularization)"** — 오버피팅 방지의 RL판이다.

---

## 5. 닫힌형 최적해 — DPO 유도의 발판 (이 유닛에서 가장 중요한 수식)

놀랍게도 위 목적함수는 $\pi$에 대해 정확한 닫힌형(closed-form) 해를 갖는다. 각 $x$마다 독립적으로 풀리는 문제이므로 $x$를 고정하고 본다. 목적함수(부호를 바꿔 최소화 형태로):

$$
\begin{aligned}
\text{maximize}_{\pi} \quad & \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi_{\text{ref}}(y)} \\
\text{subject to} \quad & \sum_y \pi(y) = 1,\quad \pi(y) \ge 0
\end{aligned}
$$

라그랑주 승수 $\lambda$로 등식 제약을 풀어 미분:

$$
\begin{aligned}
\frac{\partial}{\partial \pi(y)}\left[ \pi(y)\, r(y) - \beta\, \pi(y) \log\frac{\pi(y)}{\pi_{\text{ref}}(y)} - \lambda\Big(\sum_y \pi(y) - 1\Big) \right] &= 0 \\[4pt]
\Rightarrow\quad r(y) - \beta \log\frac{\pi(y)}{\pi_{\text{ref}}(y)} - \beta - \lambda &= 0 \\
\Rightarrow\quad \log\frac{\pi(y)}{\pi_{\text{ref}}(y)} &= \frac{r(y)}{\beta} - 1 - \frac{\lambda}{\beta} \\
\Rightarrow\quad \pi(y) &= \pi_{\text{ref}}(y)\, \exp\!\left(\frac{r(y)}{\beta}\right) \exp\!\left(-1 - \frac{\lambda}{\beta}\right)
\end{aligned}
$$

마지막 $\exp(-1-\lambda/\beta)$ 항은 $y$에 무관한 상수이므로, 정규화 조건 $\sum_y \pi(y) = 1$로 그 값을 정하면:

$$
\pi^*(y\mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y\mid x)\, \exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

$$
Z(x) = \sum_y \pi_{\text{ref}}(y\mid x)\, \exp\!\left(\frac{r(x,y)}{\beta}\right) \quad (\text{"분배함수", partition function})
$$

**직관**: 최적 정책은 참조 정책 $\pi_{\text{ref}}$에 "보상이 높은 응답 쪽으로 지수적으로 기울인 재가중치(reweighting)"를 곱한 것이다. $\beta$가 크면(KL 페널티 강함) $\exp(r/\beta)$가 완만해져 $\pi^*$가 $\pi_{\text{ref}}$에 가깝고, $\beta$가 작으면 보상이 큰 소수의 $y$에 확률이 집중된다(원본에서 크게 벗어남). $\beta \to 0$이면 argmax 보상 응답에 확률이 전부 쏠리는 극단, $\beta \to \infty$면 $\pi^* = \pi_{\text{ref}}$.

이 식이 §7에서 DPO를 유도하는 유일한 재료다.

---

## 6. PPO — 이 닫힌형 해를 "실제로" 어떻게 구하는가

문제는 §5의 $\pi^*$를 **직접 계산할 수 없다**는 것 — $Z(x)$가 응답 공간 전체에 대한 합이라 지수적으로 크다(자연어 응답 공간). 그래서 실무 RLHF는 $\pi^*$를 닫힌형으로 구하는 대신, **정책 경사(policy gradient)로 그 목적함수를 반복적으로 최적화**한다. PPO(Proximal Policy Optimization)가 표준으로 쓰인 알고리즘이다.

### 6-1. Policy Gradient 기초 (REINFORCE)
목적함수 $J(\theta) = \mathbb{E}_{y\sim\pi_\theta}[R(y)]$의 gradient(보상이 $\pi_\theta$에 미분 불가능한 함수여도 되는 트릭):

$$
\nabla J(\theta) = \mathbb{E}_{y\sim\pi_\theta}\big[ R(y)\, \nabla \log \pi_\theta(y) \big]
$$

직관: 보상이 높았던 샘플의 로그확률은 올리고, 낮았던 샘플은 내리되, **그 폭을 보상 크기에 비례**시킨다. 이게 REINFORCE의 핵심이며 모든 policy gradient 기법의 뿌리다.

### 6-2. 어드밴티지(Advantage)와 분산 감소
$R(y)$를 그대로 쓰면 gradient 추정의 분산이 크다(보상의 절대값 스케일이 흔들리면 credit assignment이 왜곡됨). 그래서 베이스라인(가치함수 $V(x)$, 상태의 기대 보상)을 빼서 **어드밴티지** $A = R - V(x)$를 쓴다 — "이 응답이 평균보다 얼마나 더 좋았나"만 남긴다. 이 $V(x)$를 추정하는 별도 신경망이 **가치모델(value model)**이며, PPO가 4개 모델을 필요로 하는 이유 중 하나다(§8).

### 6-3. 중요도 비율과 클리핑 — PPO의 핵심
현재 정책 $\pi_\theta$로 매 스텝 새로 샘플링하면 비효율적이라, PPO는 **이전 정책 $\pi_{\theta_{\text{old}}}$로 뽑은 샘플을 여러 번 재사용**하면서 중요도 샘플링(importance sampling)으로 보정한다:

$$
\rho_t(\theta) = \frac{\pi_\theta(y_t\mid x)}{\pi_{\theta_{\text{old}}}(y_t\mid x)} \quad (\text{"확률비", } 1\text{이면 정책 변화 없음})
$$

$$
L_{\text{grad}} = \mathbb{E}\big[ \rho_t(\theta)\, A_t \big]
$$

문제: $\pi_\theta$가 $\pi_{\theta_{\text{old}}}$에서 너무 멀어지면($\rho_t$가 1에서 크게 벗어나면) 이 중요도 샘플링 추정치의 분산이 폭발하고, 한 번의 큰 업데이트가 정책을 회복 불가능하게 망칠 수 있다(신뢰 영역 밖으로 나감). PPO의 해법은 **클리핑된 대리 목적함수**:

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}\Big[ \min\big( \rho_t A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, A_t \big) \Big]
$$

$\epsilon$(보통 $0.1$–$0.2$)로 $\rho_t$를 $[1-\epsilon, 1+\epsilon]$ 범위로 잘라, **한 스텝에서 정책이 너무 크게 움직이는 걸 억제**한다. $\min$을 취하는 이유: $A_t > 0$(좋은 행동)일 때 $\rho_t$가 커져도 클리핑된 값 이상으로는 보상받지 못하게 해 과도한 확률 증가를 막고, $A_t < 0$(나쁜 행동)일 때도 대칭적으로 과도한 확률 감소를 막는다. **TRPO(신뢰 영역을 KKT 조건으로 엄밀히 푸는 이전 방법)와 같은 효과를 훨씬 값싼 클리핑 연산으로 근사**한 것이 PPO의 실용적 기여다.

### 6-4. §4의 KL 페널티는 어디로 갔나
실무 RLHF-PPO에서는 §4의 $\beta \cdot \mathrm{KL}$ 항을 **토큰별 보상에 직접 섞어 넣는다**:

$$
\text{reward}_t = \big(\text{RM이 전체 응답에 준 최종 점수, 마지막 토큰에서만}\big) - \beta \Big( \log \pi_\theta(y_t \mid \cdot) - \log \pi_{\text{ref}}(y_t \mid \cdot) \Big)
$$

즉 매 토큰마다 "지금 정책이 참조 정책에서 얼마나 벗어난 확률을 냈는가"를 로그확률 비율로 근사해 페널티로 빼주고, 이 조정된 보상으로 §6-2의 어드밴티지를 계산한다. 이렇게 하면 KL 제약이 **RL 루프 안에 자연스럽게 녹아든다** — 별도의 제약 최적화가 아니라 그냥 "보상의 일부"가 된다.

---

## 7. DPO — RL 루프 없이 같은 최적해로 직접 가기

### 7-1. 핵심 통찰: 보상을 정책으로 "역산"
§5의 닫힌형 해를 $r(x,y)$에 대해 거꾸로 풀면:

$$
\begin{aligned}
\pi^*(y\mid x) &= \pi_{\text{ref}}(y\mid x)\, \exp\!\left(\frac{r(x,y)}{\beta}\right) \Big/ Z(x) \\[4pt]
\Rightarrow\quad \exp\!\left(\frac{r(x,y)}{\beta}\right) &= \frac{\pi^*(y\mid x)\, Z(x)}{\pi_{\text{ref}}(y\mid x)} \\
\Rightarrow\quad r(x,y) &= \beta \log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x)
\end{aligned}
$$

**이게 DPO(Direct Preference Optimization, Rafailov et al. 2023)의 출발점**: "보상"은 곧 "최적 정책과 참조 정책의 로그확률비를 $\beta$로 스케일한 것 + $Z(x)$ 보정항"으로 다시 쓸 수 있다는 뜻이다. 즉 보상모델을 따로 학습할 필요 없이, **정책 자체가 암묵적으로 보상함수를 정의**한다.

### 7-2. Bradley-Terry에 대입 — $Z(x)$가 사라지는 마법
§3의 Bradley-Terry 선호 모델에 이 $r(x,y)$를 대입하자:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)
$$

$r(x,y_w) - r(x,y_l)$를 계산하면:

$$
\begin{aligned}
r(x,y_w) - r(x,y_l) &= \left[ \beta \log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} + \beta \log Z(x) \right] - \left[ \beta \log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} + \beta \log Z(x) \right] \\
&= \beta \log\frac{\pi^*(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta \log\frac{\pi^*(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\end{aligned}
$$

**$\beta \log Z(x)$ 항이 정확히 상쇄된다** — 같은 프롬프트 $x$에 대한 두 응답을 비교하는 것이라 $Z(x)$가 양쪽에 똑같이 붙어 빼면 없어진다. 이게 §3 끝에서 짚었던 "Bradley-Terry는 절대 스케일이 아니라 차이만 본다"는 성질이 결정적으로 쓰이는 지점이다. 그 결과 **다루기 불가능했던 $Z(x)$(응답 전체에 대한 합)가 완전히 사라지고**, 선호 확률이 오직 두 정책의 로그확률비 차이로만 표현된다.

### 7-3. DPO 손실
이 선호 확률을 관측된 선호 데이터 $(x, y_w, y_l)$에 대한 음의 로그가능도로 최적화하면:

$$
L_{\text{DPO}}(\pi_\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x,y_w,y_l)\sim D}\left[ \log \sigma\!\left( \beta \left( \log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)} \right) \right) \right]
$$

학습 대상은 **정책 $\pi_\theta$ 하나뿐**이다. 필요한 건 $\pi_\theta$와 $\pi_{\text{ref}}$의 로그확률(둘 다 forward pass로 바로 계산 가능, 응답 시퀀스의 토큰별 로그확률 합) — **보상모델도, 샘플링 롤아웃도, 어드밴티지 추정도, 클리핑도 없다.** DPO는 이 손실을 **표준 지도학습처럼 SGD/Adam으로 한 번에** 최적화한다(§5의 강화학습 문제를 우회해 그 해가 만족하는 조건을 지도학습 손실로 바꿔치기한 것).

### 7-4. 왜 이게 "같은 것"을 학습하는가
$L_{\text{DPO}}$의 전역 최솟값에서 $\pi_\theta$가 만족하는 조건은 정확히 §5의 $\pi^*(y\mid x) = \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)/Z(x)$이다(유도가 그 방향으로 구성됐으므로). 즉 DPO로 학습한 정책은 **"어떤 암묵적 보상함수에 대해 RLHF-PPO가 도달했을 최적 정책"과 이론적으로 동일한 형태**에 도달하도록 설계되어 있다. 차이는 그 최적해에 도달하는 **경로**뿐이다: PPO는 명시적 보상모델 + RL 롤아웃으로 반복 근사, DPO는 닫힌형 관계를 이용해 지도학습 손실 하나로 직행.

---

## 8. PPO vs DPO — 안정성/복잡도

| 항목 | PPO | DPO |
|---|---|---|
| 필요한 모델 수 | 정책 + 참조 + 보상모델 + 가치모델 = **4개** 동시 상주 | 정책 + 참조 = **2개** (참조는 gradient 불필요, forward만) |
| 학습 데이터 | 보상모델 학습용 선호쌍 + RL 단계의 온라인 롤아웃(정책이 직접 생성) | 선호쌍만(오프라인, 정책이 응답을 새로 생성할 필요 없음) |
| 알고리즘 성격 | 강화학습(온라인, 샘플링·어드밴티지·클리핑) | 지도학습(오프라인, 로그확률비 손실 하나) |
| 안정성 | 하이퍼파라미터(클리핑 $\epsilon$, KL 계수, GAE $\lambda$ 등)에 민감, reward hacking·붕괴 위험 관리 필요 | 상대적으로 안정적(표준 분류 손실과 유사한 형태) |
| 구현 복잡도 | 높음(롤아웃 파이프라인, 보상모델 서빙, 가치모델 학습 동시 관리) | 낮음(기존 SFT 학습 루프에 손실 함수만 교체 수준) |
| 표현력의 한계 | 온라인 샘플링이라 정책이 실제로 생성하는 분포에서 직접 배움 | 오프라인 데이터 분포에 갇힘 — 선호쌍이 정책이 실제로 낼 법한 응답과 다르면 괴리 가능 |
| 최근 위상 | 여전히 최고 성능을 노리는 대형 랩에서 사용(온라인 신호의 이점) | 구현 단순성 덕에 오픈소스/중소 규모 정렬에서 사실상 표준으로 확산 |

핵심 한 문장: **PPO는 "온라인으로 시행착오하며 배우는 RL"이고, DPO는 "그 RL의 수학적 최적해 조건을 지도학습 손실로 바꿔치기해 오프라인으로 직행하는 것"**이다.

---

## 9. 추론모델의 RL — 검증가능 보상과 GRPO 계열

최근(OpenAI o1급, DeepSeek-R1 등) 추론모델들은 RLHF와 다른 축의 RL을 쓴다. 핵심 차이는 **보상의 출처**다.

- **RLHF의 보상**: 학습된 보상모델 $r_\phi(x,y)$ — 사람 선호를 흉내 낸 **근사치**이며 노이즈와 reward hacking 위험이 있다(§4).
- **검증가능 보상(RLVR, Reinforcement Learning from Verifiable Rewards)**: 수학 문제의 정답, 코드가 테스트를 통과하는지, 정형 논리 검증 등 **규칙 기반으로 정확하게 채점 가능한** 과제에서는, 학습된 보상모델 대신 **결정론적 채점기**(정답과 문자열/수치 비교, 코드 실행 결과 확인)를 보상으로 쓴다. $\text{reward} = 1$(정답) 또는 $0$(오답) — 노이즈도 reward hacking도 원천적으로 훨씬 적다(채점기 자체를 속이는 형태의 새로운 hacking은 남아있지만, "그럴듯해 보이지만 틀린 답에 학습된 RM이 속는" 문제는 사라진다).

이 설정에서 **GRPO(Group Relative Policy Optimization, DeepSeekMath 2024)** 계열이 각광받는 이유는 §6-2의 가치모델(value model)을 없앨 수 있기 때문이다. 같은 프롬프트 $x$에 대해 정책이 $G$개의 응답 $\{y_1, \ldots, y_G\}$을 샘플링하고, 각 응답의 보상 $r_i$(검증가능 보상, $0$/$1$ 또는 연속값)를 채점한 뒤, 그룹 내 상대적 어드밴티지를 계산한다:

$$
A_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G)}
$$

**직관**: "같은 문제를 여러 번 풀어본 그룹 안에서, 평균보다 잘 푼 시도는 밀어주고 못 푼 시도는 눌러준다" — 그룹 평균이 곧 베이스라인 역할을 해 **별도로 학습되는 가치함수가 필요 없다**. 나머지(중요도 비율, 클리핑, KL 페널티 항)는 PPO와 동일한 구조를 유지한다. 결과적으로 상주해야 하는 모델이 "정책 + 참조(+ 필요시 보상모델)"로 줄어 PPO 대비 메모리·구현 부담이 가벼워진다.

---

## 10. PPO / DPO / GRPO 한눈에

| | PPO (RLHF) | DPO | GRPO (검증가능 보상) |
|---|---|---|---|
| 보상 출처 | 학습된 보상모델 | 없음(정책 자체가 암묵적 보상) | 규칙 기반 채점기(정답/테스트 통과 여부) |
| 가치모델 | 필요 | 불필요 | 불필요(그룹 평균이 베이스라인) |
| 온라인 샘플링 | 필요 | 불필요 | 필요(그룹 샘플링) |
| 상주 모델 수 | 4 | 2 | 2~3 |
| 적합한 과제 | 개방형 대화·스타일·안전성 등 "선호"가 채점기로 정의 안 되는 과제 | 위와 동일하되 오프라인 선호쌍이 이미 있을 때 | 정답이 검증 가능한 수학/코드/논리 과제 |

---

## 11. T4 실습 범위 — 무엇을 하고 무엇을 안 하는가

실제 LM(수억~수십억 파라미터) 기준 PPO는 **정책 + 참조 + 보상모델 + 가치모델 4개가 동시에 GPU에 상주**해야 한다(§6-2, §6-4). 각 모델이 최소 수GB라면 4개 합만으로 T4(16GB)를 넘기기 쉽고, 여기에 활성값·롤아웃 버퍼까지 더하면 T4에서 실제 LM PPO는 **현실적으로 불가능**하다.

로드맵의 실습 범위는 그래서 명확히 좁힌다:
- **토이 밴딧 / 작은 선호 데이터셋**에서 PPO와 DPO의 원리를 재현한다(수백~수천 상태·행동 정도의 소규모 문제, 또는 #2b 미니GPT 규모의 아주 작은 언어모델).
- 실제 LM에 4모델 PPO를 올리는 시도는 하지 않는다 — 원리 이해가 목표지 실전 스케일 재현이 목표가 아니다.
- **#6b(LoRA/QLoRA)를 먼저** 익혀두면, 미니GPT 정도 규모에서라도 "정책은 베이스+LoRA on, 참조는 같은 베이스+LoRA off"로 사실상 모델 1개 분량 메모리로 정책·참조를 함께 표현할 수 있어 T4에서 원리 실습이 한결 수월해진다.

---

## 12. 자가 점검
1. RLHF에서 KL 제약이 없으면 어떤 구체적 실패(reward hacking, mode collapse)가 왜 일어나는가?
2. §5의 $\pi^*(y\mid x) = \pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)/Z(x)$에서 $\beta$를 $0$에 가깝게, 무한대에 가깝게 보내면 각각 어떻게 되는가?
3. PPO의 클리핑 $\operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)$이 방지하는 구체적 실패 모드는 무엇인가?
4. DPO 유도에서 $\beta \log Z(x)$ 항이 왜, 그리고 어떤 조건 덕분에 사라지는가? (힌트: 같은 $x$, Bradley-Terry의 "차이"만 보는 성질)
5. GRPO가 가치모델을 없앨 수 있는 이유를 그룹 상대 어드밴티지 계산으로 설명하라.
6. 검증가능 보상(RLVR)이 학습된 보상모델보다 reward hacking에 강한 이유와, 그럼에도 남아있는 위험은 무엇인가?

---

## 13. 한 줄 요약
RLHF는 사람의 선호를 보상모델로 근사한 뒤 그 보상을 최대화하되 KL로 원본에서 벗어나지 못하게 정책을 조정하며, 이 제약 있는 목적함수는 정확한 닫힌형 해($\pi_{\text{ref}}$를 보상으로 지수 재가중)를 갖는다 — PPO는 이 해를 온라인 샘플링과 클리핑으로 근사하고, DPO는 같은 닫힌형 해를 거꾸로 이용해 보상모델도 RL 루프도 없이 선호쌍 하나로 직접 최적화하며, 최근 추론모델은 이 보상 자체를 학습된 근사치 대신 규칙 기반 검증가능 보상으로 바꾸고(GRPO) 그룹 평균을 베이스라인 삼아 가치모델마저 없앤다.

---

### 부록 A. RLHF-PPO 전체 파이프라인 한 장 요약 (선택 심화)
```
[1] SFT 모델 학습                     → pi_ref (이후 고정)
[2] 선호쌍(x,y_w,y_l) 수집 → RM 학습    → r_phi(x,y)  (Bradley-Terry NLL, §3)
[3] PPO 루프 (pi_ref에서 시작):
    for step:
        pi_theta로 응답 y 샘플링 (온라인 롤아웃)
        reward_t = [마지막 토큰에 r_phi(x,y)] - beta*(logpi_theta - logpi_ref)  (§6-4)
        V(x)로 어드밴티지 A_t 추정 (GAE 등, §6-2)
        rho_t = pi_theta/pi_theta_old 계산
        L_CLIP = E[min(rho_t*A_t, clip(rho_t,1-eps,1+eps)*A_t)]  로 pi_theta 갱신 (§6-3)
        V도 별도 회귀 손실로 갱신
```
DPO는 이 전체를 `[2]`의 선호쌍 데이터 하나로 대체하고 `[3]`을 지도학습 한 스텝으로 압축한다(§7).

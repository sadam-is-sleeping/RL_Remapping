# 강화학습 프로젝트

## 프로젝트 개요

> 강화학습을 이용하여 문제를 해결해본다.

- 문제를 정의하고 최적화 목표를 구성
- State, Action, Reward를 정의
- 어떤 강화학습 방법을 써서 문제를 해결할지 결정
- Python으로 강화학습 알고리즘을 구현하고 실험을 수행
- 실험 결과를 토대로 보고서 작성

## 프로젝트 주제 선정

권장도에 따른 순서:

1. 새로운 데이터를 이용하여 강화학습 프레임워크를 디자인하고 Agent를 학습
   - 본인의 연구 및 현업과 관련된 데이터
   - 흥미 있는 데이터 및 환경
2. 강화학습 논문의 결과를 재연
   - [https://spinningup.openai.com/en/latest/spinningup/keypapers.html](https://spinningup.openai.com/en/latest/spinningup/keypapers.html)
   - Search for papers with keyword (reinforcement learning) in recent AI conferences (ICLR, ICML, NeuRIPS, AAAI, etc.)
   - 논문에서 커버되지 않은 파라미터 등을 이용해서 재현 실험
3. `gymnasium`에 있는 문제를 해결
   - [https://gymnasium.farama.org](https://gymnasium.farama.org)
   - [https://seohong.me/projects/ogbench](https://seohong.me/projects/ogbench) (offline goal-conditioned RL)
   - 튜토리얼을 따라하지 말고 자신만의 방법으로 문제 해결

## 프로젝트 제출 방법

- GitHub에 프로젝트 코드 게시
- GitHub README에 실행 방법 등 설명을 작성
- Deep Learning을 이용하여 모델을 학습시킨 경우, 학습된 모델을 저장하여 다운로드할 수 있도록 하고 README에 링크 표시

## 프로젝트 보고서 내용

- 프로젝트 주제 및 목표
- 환경 및 데이터셋 설명
  - 데이터 pre-processing 등
- State, action, reward 설계 설명
- 강화학습 알고리즘 및 hyperparameter 등 설명
- 실험 셋업
  - 실험 환경
  - Evaluation metric
- 실험 결과
  - 그래프, 테이블 등 시각화 기법 사용
  - 여러 알고리즘에 대한 비교, 서로 다른 hyperparameter 에서의 결과 비교 등 다양한 설정에서의 실험을 통해 성능에 대한 신뢰도를 높임
  - random number generator seed 변경을 통한 실험 및 신뢰구간 작성
- 토의 및 결론
  - 실험 결과에 대한 생각
  - 보완 및 개선사항

## 프로젝트 평가 기준

평가자: 교수, ChatGPT, Claude, Gemini

- 문제 정의 및 환경 구현 (25)
- 알고리즘 구현 및 실험 설계 (30)
- 결과 분석 및 해석 (30)
- 보고서 및 코드 완성도, GitHub README 작성 (15)

## 프로젝트 주의사항

- 표절 주의
  - 인터넷에 있는 코드를 그대로 사용하면 표절률이 높게 나옴
  - 인터넷 또는 동료를 통해 설계/구현에 대한 아이디어를 얻을 수는 있어도, 코드는 직접 구현하여 표절이 되지 않도록 함
- AI 코딩
  - AI 코더의 도움을 받는 것은 가능함
  - AI로 한 코딩은 잘못된 디테일이 포함되어 있는 경우가 많으므로 반드시 코 드를 직접 보고 검증하여야 함
- 주제 선정에 대하여
  - 반드시 어려운 문제를 도전해야만 좋은 프로젝트가 되는 것은 아니며, 작은 문제라도 잘 정의하고 명확하게 해결하는 것이 중요
  - 잘 알려진 문제 또는 이미 발표된 논문에 대해서도 다양한 RL 알고리즘 적 용 및 hyperparameter 변경 등을 통해 새로운 결과를 얻을 수 있음
  - 논문의 경우 자신의 목표에 가장 잘 나온 결과만을 발표하는 경우가 많음

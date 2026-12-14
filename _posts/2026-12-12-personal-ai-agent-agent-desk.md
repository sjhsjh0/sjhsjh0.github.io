---
layout: single
title: "Personal AI Agent란? 지식관리와 Agent Desk 사례"
categories: AI
date: 2026-12-12 01:40:00 +0900
permalink: /ai/personal-ai-agent-agent-desk/
tags: [Personal-AI-Agent, Agent-Desk, 지식관리]
toc: true
toc_sticky: true
author_profile: false
published: true
---

금요일 저녁에 갈 식당을 찾아 달라고 하면 챗봇은 몇 곳을 추천한다. 예약까지 맡기면 할 일이 달라진다. 빈자리를 확인하고, 내가 고른 식당에 실제로 예약을 넣어야 한다. 어느 정보까지 읽어도 되는지, 어느 단계에서 내 확인을 받아야 하는지도 정해 둬야 한다.

Meta의 Muse를 써 본 CNN 기자는 금요일 저녁 식당을 예약하고 이사 일정도 짰다. Facebook Marketplace에서 판매자에게 연락하는 일은 끝내지 못했다. Muse가 직접 메시지를 보낼 수 없다고 답했기 때문이다. [CNN 기자의 사용기](https://tech.yahoo.com/ai/meta-ai/articles/meta-says-muse-ai-agent-110029419.html)

## Muse는 어디까지 일을 맡을까?

이사는 할 일을 정리해 순서를 짜면 계획이 나온다. 식당은 예약이 실제로 잡혀야 한 건이 끝난다. Marketplace에서는 판매자를 찾아도 메시지를 보내지 못하면 연락이 닿지 않는다. 이 글에서는 내 기준을 기억하고 연결된 도구로 일을 이어가는 서비스를 Personal AI Agent라고 부른다.

Meta는 2026년 12월 10일 Muse를 한국에 출시했다. 공식 소개에선 Instagram에 저장한 맛집으로 주말 일정을 짜거나, 연결한 DM의 답장 초안을 쓰는 예를 들었다. 여행용 **Spaces**에는 항공편, 숙소, 일정을 한 화면에 모을 수 있다. 다만 출시 때 예고한 Instagram DM 대화나 게시물 바로 보내기를 당일부터 모두 쓸 수 있었다고 볼 수는 없다. CNN 기자가 예약을 해 본 곳도 미국이다. 한국에서의 예약·결제 범위와는 구분해 읽어야 한다. [Meta 한국 출시 안내](https://about.fb.com/ko/news/2026/12/meta-muse-launch-in-korea/amp/)

Muse는 클라우드 가상 머신에서 돌아가므로 앱을 닫은 뒤에도 맡긴 일을 계속할 수 있다. Meta가 소개한 설정에선 메일을 읽는 권한과 보내는 권한을 따로 줄 수 있다. 일정에 필요한 정보를 찾아 달라는 요청에 내 이름으로 메일을 보낼 권한까지 줄 필요는 없다. [Muse의 보안 설계](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse)

## 대화형 AI에서 Personal AI Agent까지

[ChatGPT](https://openai.com/index/chatgpt/)가 널리 알린 건 자연어로 질문하고 답을 받는 방식이었다. 이후 함수 호출과 [MCP](https://www.anthropic.com/news/model-context-protocol) 같은 연결 방식이 생기면서 모델이 외부 데이터를 읽거나 앱의 기능을 호출할 수 있게 됐다. [브라우저와 터미널을 쓰는 에이전트](https://openai.com/index/introducing-chatgpt-agent/)는 자료를 찾고 비교해 초안을 만드는 것처럼 여러 단계를 한 번에 맡는다.

브라우저를 쓸 수 있는지 봤다면 한 가지를 더 묻고 싶다. **오늘 맡긴 일을 내일 어떤 기록을 읽고 이어갈까?** 연결된 앱이 많아도 지난번에 어디까지 했는지 모르면 내가 다시 설명해야 한다. 반대로 내 기준을 잘 기억하더라도 예약이나 발송 권한이 없으면 사람에게 넘겨야 한다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp" alt="대화형 AI에서 도구 연결을 거쳐 여러 단계의 작업을 실행하는 에이전트로 발전하는 과정" loading="lazy"></a>
  <figcaption>대화형 AI, 도구 연결, 작업 실행의 세 단계.</figcaption>
</figure>

## 서비스마다 무엇을 맡기기 좋을까?

각 서비스의 공식 안내에서 두 가지를 봤다. 어디에서 부탁을 받는지, 어떤 일을 이어가기 좋은지다. 일곱 서비스를 같은 조건에서 직접 시험한 성능 비교는 아니다.

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/muse.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Muse <small>· Meta</small></h3>

Instagram에 저장한 장소로 주말 계획을 짜거나, 흩어진 여행 정보와 할 일을 Spaces에 모을 때 어울린다. [공식 안내](https://about.fb.com/ko/news/2026/12/meta-muse-launch-in-korea/amp/)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/dots.svg" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Dots <small>· OpenAI</small></h3>

ChatGPT에서 요청하고 상황에 따라 Slack이나 Teams에서도 이어간다. 전용 클라우드 컴퓨터와 연결 앱을 쓸 수 있다. 아래 Agent Desk 사례에서는 조사한 내용을 작업으로 넘기고 결과를 검수하는 흐름을 살펴본다. [공식 안내](https://openai.com/index/introducing-dots/)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/duet.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Claude Duet <small>· Anthropic</small></h3>

Claude에서 쓰던 메모리·스킬·연결 앱을 가져온다. 아침에는 메일과 일정에서 먼저 확인할 일을 골라 보여준다. 새 대화를 열 때마다 무슨 일이 있는지 처음부터 설명하는 수고를 덜어 준다. [공식 안내](https://claude.com/resources/articles/claude-duet)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/pickle.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Pickle <small>· Pickle</small></h3>

채팅하다가 통화로 바꿔도 같은 대화에서 이어간다. 기억한 내용은 Bubbles에서 확인하거나 고칠 수 있다. 웹에서 끝내지 못한 예약이나 문의는 전화로 이어갈 수 있다고 안내한다. [공식 안내](https://pickle.com/help/start/what-is-pickle)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/cue.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Cue <small>· Manus</small></h3>

에이전트에 별도 전화번호와 이메일, 작업 환경을 붙인다. 내 메일함에 답장 초안을 쓰는 데 그치지 않고, 에이전트 자체 연락처로 응답을 받아 다음 일을 이어갈 때 어울린다. [공식 안내](https://cue.im/)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/vooy.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Vooy <small>· Vooy Korea</small></h3>

평소 쓰는 메신저에서 항공권을 찾아 비교하거나 취향에 맞는 후보를 고른다. 새 도구를 배울 필요 없이 익숙한 채널에서 부탁하기 좋다. [공식 안내](https://vooy.com/ko)

<h3><img src="/assets/images/personal-ai-agent-agent-desk/services/grok-bot.webp" alt="" width="44" height="44" loading="lazy" style="vertical-align:middle; margin-right:10px; border-radius:8px"> Grok Bot <small>· SpaceXAI</small></h3>

여러 Bot에 업무를 나눠 맡기거나, 한 번 보여 준 작업 절차를 저장해 다음번에 반복할 수 있다. 개인 생활의 부탁을 한곳에 모으기보다 여러 업무를 나눠 진행하는 쪽에 가깝다. [공식 안내](https://x.ai/bot)

*서비스 표식: 각 서비스 운영사의 공식 소개 또는 App Store 등록 이미지. 서비스 제공 지역·연동 앱·실행 권한은 계정에 따라 다를 수 있다.*

## 대화창 뒤에서 일은 어떻게 진행될까?

“매주 금요일에 시험해 볼 만한 AI 도구가 있으면 알려줘”라고 맡겼다고 하자. 정해 둔 시각이 오면 에이전트는 지난주에 소개한 항목과 내가 정한 기준부터 읽는다. 새 자료의 원문을 확인하고, 이미 소개한 도구는 빼고, 아직 검증하지 못한 점은 남긴다. 결과를 채팅으로 알려주는 일, 카드에 기록하는 일, 공개 글을 발행하는 일에는 각각 다른 권한이 필요하다.

이 흐름을 따라가면 네 가지를 확인하게 된다. **어디서 요청을 받는가, 무슨 기록을 읽는가, 어디서 실행하는가, 누가 승인하고 결과는 어디에 남기는가.** 자체 운영형이라면 내 PC나 서버에 실행 환경을 꾸린다. 서비스형이라면 제공사가 운영하는 클라우드가 서버 역할을 맡기도 한다. 같은 서비스 안에서도 클라우드에서 끝나는 일과 내 PC를 켜 둬야 하는 일이 나뉜다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp" alt="요청 접수, 맥락 조회, 다음 작업 결정, 권한 범위에서 실행, 결과 전달" loading="lazy"></a>
  <figcaption>Personal AI Agent의 작업 흐름. 권한과 승인 확인은 전 과정에 적용된다.</figcaption>
</figure>

## Agent Desk: 아이디어를 작업으로 이어가는 사례

도구를 시험하다 다른 일로 넘어가면, 왜 그 도구를 골랐고 어디까지 확인했는지가 채팅 여러 곳에 흩어졌다. 내가 Personal AI Agent로 먼저 풀고 싶었던 문제다. 그래서 작업 관리 플러그인 **Agent Desk**에서는 카드에 확인할 질문 하나와 판정 기준부터 적는다.

가령 도면 이미지를 편집 가능한 형식으로 바꾼다고 하자. 변환한 선을 화면에서 움직일 수 있어도, 그 선이 어느 장비에 연결되는지까지 데이터로 남았는지는 별도로 봐야 한다. 두 기준을 카드에 나눠 적으면 다음에 다른 도구를 시험할 때도 검증 기준을 다시 정할 필요가 없다.

개발이 필요하면 DOTS가 범위와 검증 기준을 적고 승인을 받는다. 화면은 Frontend Agent, API와 데이터는 Backend Agent에 맡긴다. 화면 문구만 바꾸면 Backend Agent는 부르지 않는다. 구현에 참여하지 않은 QA Agent가 결과를 확인한다. 기준에 못 미치면 어떤 조건에서 문제가 났는지 구현 담당에게 알린다. 고친 버전이 검수를 통과해도 운영에 반영하려면 별도 승인이 필요하다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp"><img src="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp" alt="DOTS 조율 역할, Frontend Agent, Backend Agent, 독립 QA Agent의 역할 분담" loading="lazy"></a>
  <figcaption>Agent Desk의 역할 분담. 작업 범위에 따라 필요한 역할만 배정한다.</figcaption>
</figure>

## 아이디어 카드와 지식 위키는 어떻게 다른가?

무슨 변환기를 어디까지 시험했고 다음에 무엇을 할지는 카드에 적는다. 형상·태그·연결 관계를 따로 확인한다는 기준은 다른 도면이나 도구에도 쓸 수 있으니 위키에 남긴다. 대화에서 빠진 기록을 발견하면 먼저 어느 카드에 어떤 문장을 넣을지 보여 준다. 승인한 내용만 반영한다.

기록이 남았다고 일이 끝난 건 아니다. [Slack 연결 시험](/ai/slack-ai-agents/)에선 Muse가 시험 글이 아니라 그 글을 찾으라는 지시문을 먼저 읽고 멈췄다. 그래서 ‘연결됨’과 별개로, 원래 요청을 읽었는지, 그 요청에 대한 결과가 돌아왔는지, 나중에 그 결과를 다시 확인할 수 있는지를 나눠 본다.

처음부터 일곱 서비스에 가입하거나 일을 여러 역할로 나눌 필요는 없다. 자주 놓치는 일 하나를 골라 보자. 다음번에 무엇을 읽고 시작할지, 어느 행동에서 내 확인을 받을지부터 정하면 된다. 나는 새 도구를 붙일 때 이 두 가지부터 본다.

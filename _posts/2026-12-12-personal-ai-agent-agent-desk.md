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

“이 논문을 요약해줘”는 답을 받으면 끝난다. “이 분야에서 직접 시험해 볼 만한 연구가 나오면 알려줘”라고 부탁하면, 다음번에도 어떤 자료를 골라야 하는지와 지난번에 어디까지 봤는지 알아야 한다. 이 글에서는 이렇게 한 사람의 기준과 기록을 바탕으로 일을 이어가는 에이전트를 Personal AI Agent라고 부른다.

## 대화형 AI에서 Personal AI Agent까지

[ChatGPT](https://openai.com/index/chatgpt/)는 대화로 질문하고 답을 받는 방식을 널리 알렸다. 함수 호출과 [MCP](https://www.anthropic.com/news/model-context-protocol) 같은 연결 방식 덕분에 AI는 외부 앱의 데이터를 읽거나 기능을 호출할 수 있게 됐다. [브라우저나 터미널을 쓰는 에이전트](https://openai.com/index/introducing-chatgpt-agent/)는 자료를 찾아 비교하고 정리하는 일처럼 여러 단계가 필요한 작업도 맡을 수 있다. Personal AI Agent에서는 여기서 한 걸음 더 나아가, 어떤 기준으로 무엇을 했는지 남겨 다음번에도 그 작업을 이어간다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp" alt="대화형 AI에서 도구 연결을 거쳐 여러 단계의 작업을 실행하는 에이전트로 발전하는 과정" loading="lazy"></a>
  <figcaption>대화형 AI, 도구 연결, 작업 실행의 세 단계.</figcaption>
</figure>

## 대화창 뒤에서 일은 어떻게 진행될까?

요청이 들어오거나 정해둔 시간이 되면, 먼저 관련 대화와 작업 기록을 읽는다. 그 기록을 보고 이번에 할 일을 정한 뒤 허용된 앱과 도구만 쓴다. 예를 들어 자료를 읽을 수 있다고 해서 원본을 수정해도 되는 건 아니다. 별도 승인이 필요한 행동 앞에서는 멈춰서 묻고, 작업을 마치면 결과와 남은 일을 적는다.

자체 운영형은 내 PC나 서버에 실행 환경을 직접 꾸린다. 서비스형에서는 제공사가 관리하는 클라우드 환경이 서버 역할을 맡을 수 있다. 어느 쪽을 쓰든 **어떤 데이터를 읽고 쓸 수 있는지, 어떤 행동 전에 승인을 받아야 하는지**는 따로 정해야 한다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp" alt="요청 접수, 맥락 조회, 다음 작업 결정, 권한 범위에서 실행, 결과 전달" loading="lazy"></a>
  <figcaption>Personal AI Agent의 작업 흐름. 권한과 승인 확인은 전 과정에 적용된다.</figcaption>
</figure>

## Agent Desk: 아이디어를 작업으로 이어가는 사례

Agent Desk는 아이디어를 기록하고 다음 행동으로 이어가기 위한 개인 작업 관리 플러그인이다. 기본 단위는 **아이디어 카드**다. 예를 들어 ‘이미지를 편집 가능한 도면으로 바꾸는 도구를 시험해 보기’라는 카드에는 왜 시험하는지, 어떤 기준으로 결과를 볼지, 다음에 뭘 할지를 적어둔다.

개발이 필요하면 DOTS가 어디까지 만들고 무엇을 확인할지 정리한다. 사용자가 승인하면 화면은 Frontend Agent, API와 데이터는 Backend Agent에 맡긴다. 화면 문구만 고친다면 Backend Agent는 필요 없다. QA Agent는 직접 구현하지 않고 결과를 검사한다. 문제가 있으면 어떤 조건에서 실패했는지 구현 담당에게 전달하고, 고친 버전을 다시 확인한다. 검사에 통과해도 운영 반영은 별도로 승인받는다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp"><img src="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp" alt="DOTS 조율 역할, Frontend Agent, Backend Agent, 독립 QA Agent의 역할 분담" loading="lazy"></a>
  <figcaption>Agent Desk의 역할 분담. 작업 범위에 따라 필요한 역할만 배정한다.</figcaption>
</figure>

## 아이디어 카드와 지식 위키는 어떻게 다른가?

어떤 도구를 시험했고 다음에 뭘 해볼지는 카드에 적는다. 도면을 평가할 때 형상·태그·연결 관계를 따로 봐야 한다는 기준은 다른 도구를 시험할 때도 쓸 수 있으니 위키에 남긴다. 대화에서 카드에 빠진 내용을 찾으면, 바로 덧붙이지 않고 어떤 문장을 넣을지 먼저 보여준다. 사용자가 승인한 내용만 카드에 반영한다.

처음엔 반복해서 맡길 일 하나면 충분하다. 다음번에 무엇을 읽어야 같은 설명을 되풀이하지 않아도 되는지, 어디서 사람에게 다시 물어야 하는지부터 정해보자.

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

Personal AI Agent는 한 사람의 일에 맞춰, 이전에 정한 기준과 진행 상태를 바탕으로 다음 작업을 이어가는 AI 에이전트다. 예를 들어 “이 논문을 요약해줘”는 한 번에 끝나는 요청이다. “이 분야에서 직접 시험해 볼 만한 연구가 나오면 알려줘”는 다르다. 어떤 자료를 걸러야 하는지, 지난번에 무엇을 확인했는지, 언제 다시 살펴볼지를 알아야 한다.

## 대화형 AI에서 Personal AI Agent까지

[ChatGPT](https://openai.com/index/chatgpt/)는 대화로 질문하고 답을 받는 방식을 널리 알렸다. 함수 호출과 [MCP](https://www.anthropic.com/news/model-context-protocol) 같은 연결 방식이 생기면서 AI가 대화창 밖의 데이터와 기능도 사용할 수 있게 됐다. [브라우저나 터미널을 쓰는 에이전트](https://openai.com/index/introducing-chatgpt-agent/)는 자료를 찾고 정리하는 과정처럼 여러 단계가 필요한 작업을 맡을 수 있다. Personal AI Agent는 여기에 사용자의 기준과 작업 기록을 연결해, 한 번 시작한 일을 다음 대화에서도 이어갈 수 있게 한다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-evolution.webp" alt="대화형 AI에서 도구 연결을 거쳐 여러 단계의 작업을 실행하는 에이전트로 발전하는 과정" loading="lazy"></a>
  <figcaption>대화형 AI, 도구 연결, 작업 실행의 세 단계.</figcaption>
</figure>

## 대화창 뒤에서 일은 어떻게 진행될까?

먼저 요청을 받거나 정해둔 시각에 일을 시작한다. 관련 대화와 저장된 기록에서 필요한 맥락을 찾고, 다음에 할 일을 정한다. 그다음 사용자에게 허용받은 앱과 도구로 실행한다. 별도 승인이 필요한 일은 멈춰서 묻고, 끝나면 결과와 미해결 항목을 남긴다.

이를 어디에서 실행할지는 운영 방식에 달려 있다. 자체 운영형은 PC나 서버에 실행 환경을 직접 구성하고, 서비스형은 환경의 일부를 제공사가 관리한다. 어느 쪽을 쓰든 **어떤 데이터를 읽고 쓸 수 있는지, 어떤 행동 전에 승인을 받아야 하는지**는 따로 정해야 한다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp"><img src="/assets/images/personal-ai-agent-agent-desk/personal-ai-harness.webp" alt="요청 접수, 맥락 조회, 다음 작업 결정, 권한 범위에서 실행, 결과 전달" loading="lazy"></a>
  <figcaption>Personal AI Agent의 작업 흐름. 권한과 승인 확인은 전 과정에 적용된다.</figcaption>
</figure>

## Agent Desk: 아이디어를 작업으로 이어가는 사례

Agent Desk는 아이디어를 기록하고 다음 행동으로 이어가기 위한 개인 작업 관리 플러그인이다. 기본 단위는 **아이디어 카드**다. 예를 들어 ‘이미지를 편집 가능한 도면으로 바꾸는 도구를 시험해 보기’라는 카드에는 왜 시험하는지, 어떤 기준으로 결과를 볼지, 다음에 뭘 할지를 적어둔다.

개발이 필요하면 DOTS가 요청을 받고 작업 범위와 완료 기준을 정리한다. 사용자가 승인하면 화면 작업은 Frontend Agent, API와 데이터 작업은 Backend Agent가 맡는다. 작은 화면 수정이라면 Backend Agent를 굳이 부르지 않는다. QA Agent는 구현에 참여하지 않고 결과를 검사한다. 실패하면 조건을 기록해 구현 담당에게 돌려보내고, 수정된 커밋을 다시 확인한다. 검사를 통과해도 운영 반영은 별도 승인을 받는다.

<figure class="align-center">
  <a href="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp"><img src="/assets/images/personal-ai-agent-agent-desk/agent-desk-roles.webp" alt="DOTS 조율 역할, Frontend Agent, Backend Agent, 독립 QA Agent의 역할 분담" loading="lazy"></a>
  <figcaption>Agent Desk의 역할 분담. 작업 범위에 따라 필요한 역할만 배정한다.</figcaption>
</figure>

## 아이디어 카드와 지식 위키는 어떻게 다른가?

카드에는 **그 일을 어디서 이어갈지**, 위키에는 **다른 일에서도 다시 쓸 수 있는 것**을 남긴다. 어떤 변환 도구를 시험하고 있는지는 카드에 적고, 도면을 평가할 때 형상·태그·연결 관계를 따로 확인해야 한다는 기준은 위키에 정리할 수 있다. 대화에서 카드에 빠진 내용이 발견되면 바로 추가하지 않고, 먼저 초안을 만든 뒤 사용자가 확인한 것만 반영한다.

처음부터 여러 에이전트나 위키를 갖출 필요는 없다. 반복해서 맡기고 싶은 일 하나를 정하고, **다음 실행에서 읽을 기록과 사람이 승인할 행동**부터 정하면 된다.

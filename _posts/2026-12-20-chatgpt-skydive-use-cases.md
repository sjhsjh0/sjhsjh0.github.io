---
layout: single
title: "ChatGPT Skydive는 어디까지 일을 끝낼까?"
description: "엑셀 차트, 포토샵 합성, 카카오 주문 입력 사례로 살펴본 ChatGPT Skydive. 맡길 만한 일과 사람이 확인해야 할 순간을 나눠봤다."
categories: AI
date: 2026-12-20 00:42:00 +0900
permalink: /ai/chatgpt-skydive-use-cases/
toc: true
toc_sticky: true
author_profile: false
published: true
tags: [ChatGPT, Skydive, AI 에이전트, 업무 자동화]
---

“이 표를 차트로 바꿔줘.” 채팅창에서는 차트를 만드는 법을 설명해주는 요청이다. 엑셀이 열린 화면에서 같은 말을 하면 이야기가 달라진다. AI가 직접 범위를 잡고 차트를 만든다. 그때부터 궁금한 건 클릭이 얼마나 빠르냐가 아니다. 내가 보려던 데이터가 차트에 들어갔는지, 저장한 파일을 다시 열 수 있는지다.

Skydive는 ChatGPT 데스크톱 앱에서 화면을 보며 클릭하고 입력하는 기능이다. 직접 조작하지 않고 어디를 눌러야 할지 화면에 표시해줄 수도 있다. OpenAI는 macOS에 먼저 공개했고, 12월 18일자 발표 업데이트에서 Windows 지원을 알렸다. 아래는 직접 재현한 결과가 아니라 공개 시연과 사용 후기를 대조해 정리한 것이다. [OpenAI 발표](https://openai.com/index/meet-skydive/) · [Mac·Windows 사용 안내](https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows)

## 1. 엑셀: 만드는 일과 배우는 일을 나눠 맡긴다

Kevin Stratvert의 Mac 시연에서는 Skydive에 엑셀 차트를 만들게 한 뒤, 같은 차트의 모양을 다시 바꾸게 한다. PowerPoint에서는 반대로 무엇을 눌러야 하는지 단계별로 안내받는다. Gmail과 엑셀을 오가며 고객 견적 메일을 **초안**으로 만드는 과정도 담겼다. 이 영상에서 비교해볼 만한 건 차트 하나보다 두 가지 사용법이다. 익숙하고 반복적인 일은 맡기고, 처음 배우는 기능은 옆에서 안내만 받는다. [Kevin Stratvert의 원본 영상](https://www.youtube.com/watch?v=n6xVNRmRofw)

<figure style="margin:1.5rem 0;">
  <iframe src="https://www.youtube-nocookie.com/embed/n6xVNRmRofw?start=138" title="Kevin Stratvert의 ChatGPT Skydive Mac 시연: 엑셀 차트 만들기" width="640" height="360" style="display:block; width:100%; max-width:720px; height:auto; aspect-ratio:16/9; border:0;" loading="lazy" allow="encrypted-media; picture-in-picture; fullscreen" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
  <figcaption>Mac 시연. 엑셀 차트 만들기부터 재생한다. 재생이 안 되면 <a href="https://www.youtube.com/watch?v=n6xVNRmRofw&amp;t=138s">YouTube 원본에서 보기</a>.</figcaption>
</figure>

## 2. 포토샵: 완성 이미지만이 아니라 편집 파일도 남긴다

TechRadar의 Lance Ulanoff는 Mac에서 이미 열어둔 사진 세 장을 합치되 배터리 사진이 가장 돋보이게 해달라고 요청했다. 그의 기록에 따르면 Skydive는 사진을 자르고 합성한 뒤 결과 폴더에 PSD와 JPEG를 따로 저장했다. JPEG는 바로 쓸 수 있고, PSD는 사람이 다시 고칠 수 있다. 한 번 생성한 이미지를 보여주는 것과는 결과물이 다르다.

같은 후기에는 실패와 개입도 나온다. 메일을 조사할 땐 처음에 다른 계정을 열어 사람이 올바른 계정으로 방향을 잡아줬다. Getty Images에서 적절한 사진을 찾는 작업은 끝내 실패했다. 편집할 파일과 출력 형식이 이미 정해진 작업, 어디서 무엇을 찾아야 할지부터 판단해야 하는 작업을 같은 기준으로 보면 안 되는 이유다. [Lance Ulanoff의 사용 후기와 작업 화면](https://www.techradar.com/ai-platforms-assistants/chatgpt/i-gave-chatgpt-skydive-control-of-my-mac-and-used-photoshop-without-touching-my-keyboard-it-was-as-wild-as-it-sounds)

## 3. 매장 주문 입력: 연동이 없는 프로그램에도 시도해볼 수 있다

클리앙의 한 사용자는 카카오로 받은 발주 내용을 업종 전용 POS(매장 주문·결제 프로그램)에 Skydive가 옮겼다고 썼다. 여기서 환경을 구분해야 한다. **Windows용 Skydive를 직접 실행한 사례가 아니다.** Mac에서 Skydive를 실행하고 원격 접속으로 Windows의 POS 화면을 조작했다는 후기다. 주문이 몇 건이었는지, 빠뜨리거나 잘못 입력한 항목은 없었는지는 공개 글에서 확인되지 않는다.

그래도 눈여겨볼 이유가 있다. 전용 연동 기능이 없는 프로그램이라도 사람이 화면에서 하던 입력을 맡겨볼 수 있기 때문이다. 다만 실제 주문에서 첫 목표는 ‘등록까지 자동으로’가 아니다. 품목과 수량을 옮긴 뒤 원본과 대조하고, 등록 버튼 직전에 멈추게 하는 편이 낫다. [클리앙 원문](https://www.clien.net/service/board/park/19310051)

## 처음엔 답을 아는 엑셀 작업부터

처음 시험한다면 메일 발송이나 주문 등록보다 가상 견적표를 추천한다. 테스트용 엑셀 파일에 아래 세 줄을 넣고, 결과 금액을 미리 손으로 계산해둔다.

| 품목 | 수량 | 단가 |
| --- | ---: | ---: |
| A | 3 | 12,000원 |
| B | 2 | 8,500원 |
| C | 5 | 4,200원 |

> 현재 열린 테스트용 엑셀 파일에서 수량과 단가를 곱해 행별 금액을 계산하고, 합계 행에 SUM 수식을 넣어줘. 품목별 금액을 막대 차트로 만들고, 원본은 수정하지 말고 별도 파일로 저장해줘. 다른 앱은 열지 마.

기대 합계는 **74,000원**이다. 합계만 맞았다고 끝내지 말고, 수식이 들어갔는지, 차트가 A·B·C만 포함하고 합계 행은 제외했는지, 저장한 복사본이 다시 열리는지 본다. 몇 번 손을 댔는지도 적어두면 다음에 같은 일을 맡길지 판단하기 쉽다.

[ChatGPT가 나온 뒤 지난 4년을 돌아본 글](/ai/chat-gpt-4-years/)에서는 AI에 무엇을 맡길 수 있는지가 질문이었다. Skydive 사례를 보고 나니 그 질문을 한 줄 더 좁히고 싶다. **결과를 내가 금방 검산할 수 있는 일인가?** 그렇다면 몇 초 빠른 클릭보다, 바로 열어볼 수 있는 파일 하나가 더 설득력 있다.

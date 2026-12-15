---
layout: single
title: "블로그에 글을 올렸는데, 왜 구글에선 안 보일까?"
description: "MANUAL OVERRIDE 글 한 편으로 공개 게시, 사이트맵 등록, 구글 색인, 검색 노출을 구분해 확인했다."
categories: AI
date: 2026-12-16 00:19:26 +0900
permalink: /ai/post-published-but-not-on-google/
toc: true
toc_sticky: true
author_profile: false
published: true
header:
  teaser: /assets/images/google-indexing/published-but-not-found.webp
  og_image: /assets/images/google-indexing/published-but-not-found.webp
tags: [블로그, SEO, Google Search Console, GitHub Pages]
---

링크를 누르면 글이 열립니다. 그런데 구글에 글 제목을 넣어도 안 보입니다. 이때 ‘발행이 잘못됐다’고 생각하기 쉽지만, 브라우저에서 글이 열리는 것과 구글이 검색 결과에 보여주는 건 다른 일입니다.

MANUAL OVERRIDE에서 최근에 올린 [「Dots에만 말하고 싶어서 AI 네 개를 Slack에 모았다」](https://sjhsjh0.github.io/ai/slack-ai-agents/) 한 편을 골라 확인했습니다. 결과부터 말하면 **글은 공개돼 있었고 사이트맵에도 들어 있었어요. 구글이 색인했는지는 아직 확인하지 못했습니다.** 다음에 손댈 곳을 정하려면 이 세 가지를 섞지 않는 게 먼저였습니다.

<figure>
  <img src="/assets/images/google-indexing/published-but-not-found.webp" width="1280" height="853" alt="공개된 웹 문서와 비어 있는 검색 결과를 나란히 놓은 삽화">
  <figcaption>글이 공개됐다고 검색 결과에 바로 나오는 것은 아닙니다. 설명용 그림입니다.</figcaption>
</figure>

## 실제로 확인한 것

| 확인 항목 | 이 글에서 확인한 결과 |
|---|---|
| 공개 주소가 열리는가? | 로그인 없이 글 제목과 본문이 보였습니다. |
| 구글이 주소를 발견할 단서가 있는가? | 블로그 글 목록에서 링크가 열렸고, [사이트맵](https://sjhsjh0.github.io/sitemap.xml)에도 같은 주소가 있었습니다. |
| 페이지가 알려주는 대표 주소는 어디인가? | HTML의 대표 주소(canonical)가 실제 글 주소와 일치했습니다. |
| 구글이 그 주소를 색인했는가? | 미확인. Google Search Console의 URL 검사 결과는 보지 않았습니다. |

대표 주소는 같은 글에 여러 주소가 있을 때 사이트가 “이쪽을 대표로 봐 달라”고 표시한 주소입니다. 사이트가 적어 둔 값과 **구글이 실제로 선택한 주소**가 같은지는 Search Console에서 따로 볼 수 있습니다. 또 사이트맵은 구글에 주소를 알려주는 목록이지, 검색 등록을 보장하는 영수증은 아닙니다. [Google의 사이트맵 설명](https://developers.google.com/search/docs/crawling-indexing/sitemaps/overview)

<figure>
  <img src="/assets/images/google-indexing/discovery-indexing-search.webp" width="1280" height="853" loading="lazy" alt="공개된 글, 색인에 넣는 문서 카드, 검색 결과를 보여주는 돋보기">
  <figcaption>공개, 색인, 검색 노출은 각각 확인할 수 있습니다. 실제 Search Console 화면이 아닌 설명용 그림입니다.</figcaption>
</figure>

## 내 글도 안 보인다면, 주소 하나로 확인하기

### 1. 제목 검색 전에 글 주소를 열어 봅니다

시크릿 창에서 글 주소를 열어보세요. 관리자 화면이나 미리보기 주소가 아닌, 독자에게 보내는 주소여야 합니다. 글이 열리지 않거나 주소가 다른 페이지로 바뀐다면, 검색 설정을 만지기 전에 공개 주소부터 확인하는 게 빠릅니다.

### 2. Search Console에서 그 주소를 그대로 검사합니다

[Google Search Console의 URL 검사](https://support.google.com/webmasters/answer/9012289/)에 글의 전체 주소를 붙여 넣습니다. 같은 화면에서도 **기본 검사 결과**와 **실시간 URL 테스트**는 답하는 질문이 다릅니다. 기본 검사는 구글이 이미 가진 정보를 보여주고, 실시간 테스트는 지금 그 주소에 접근할 수 있는지 확인합니다. 실시간 테스트가 통과해도 방금 색인됐다는 뜻은 아닙니다.

| URL 검사에서 보이는 상태 | 다음에 볼 것 |
|---|---|
| 색인됨 | 검색어와 검색 결과에서의 노출은 별개입니다. Search Console 실적에서 해당 페이지를 필터링해 노출 기록을 봅니다. |
| 발견했지만 아직 색인되지 않음 | 구글이 주소를 알고 있다는 뜻입니다. 글 목록이나 관련 글에서 링크가 있는지 보고, 사이트맵 제출 상태도 확인합니다. |
| 크롤링했지만 아직 색인되지 않음 | 구글이 읽었다고 해서 등록한 건 아닙니다. 중복 페이지 여부와 구글이 선택한 대표 주소를 확인합니다. 상태명만 보고 원인을 단정하지 않습니다. |
| 차단·오류가 표시됨 | 화면에 적힌 이유부터 확인합니다. `noindex`, 접근 오류, 다른 주소로의 이동은 각각 해결할 곳이 다릅니다. |

### 3. 문제를 고친 뒤에도 ‘요청’과 ‘결과’를 나눠 기록합니다

주소가 공개돼 있고 실시간 테스트에서도 읽힌다면, 필요할 때 URL 검사에서 색인 생성을 요청할 수 있습니다. 다만 [Google 안내](https://developers.google.com/search/docs/crawling-indexing/ask-google-to-recrawl)대로 요청을 보냈다고 바로 검색에 나오거나 반드시 색인되는 건 아닙니다. 같은 주소로 여러 번 요청한다고 더 빨라지는 것도 아닙니다.

글을 올린 날과 실시간 테스트를 한 날, 색인을 확인한 날을 따로 적어두면 어디서 기다리고 있는지 알 수 있습니다. 이번 점검에서 확인한 건 **공개 주소, 사이트맵, 대표 주소까지**예요. 다음에 볼 것은 검색 결과를 몇 번 더 새로고침하는 게 아니라, Search Console에 이 글 주소를 넣었을 때 구글이 남긴 상태입니다.

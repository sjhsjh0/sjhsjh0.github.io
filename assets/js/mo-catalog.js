(function () {
  "use strict";
  const catalog = document.getElementById("writing");
  const input = catalog.querySelector("input");
  const filters = catalog.querySelector(".mo-filters");
  const buttons = Array.from(filters.querySelectorAll("button"));
  const empty = catalog.querySelector(".mo-empty");
  const count = catalog.querySelector(".mo-count");
  const pages = catalog.querySelector(".pagination");
  const heading = catalog.querySelector("#mo-log-title");
  const title = heading.textContent;
  const normalize = s => s.normalize("NFC").toLowerCase().replace(/[-._\s]/g, "");
  const rows = Array.from(catalog.querySelectorAll("[data-topics]"), li => {
    const topics = JSON.parse(li.dataset.topics);
    const name = li.querySelector(".mo-row-title").textContent;
    return { li, topics, text: normalize([name, ...topics, li.dataset.terms].join(" ")) };
  });
  let topic = "";

  function render(save) {
    const query = input.value.trim();
    const words = query.split(/\s+/).map(normalize).filter(Boolean);
    const filtering = Boolean(topic || words.length);
    let matches = 0;
    for (const { li, topics, text } of rows) {
      const match = (!topic || topics.includes(topic)) && words.every(w => text.includes(w));
      li.hidden = filtering ? !match : li.hasAttribute("data-off-page");
      if (match) matches++;
    }
    buttons.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.topic === topic)));
    count.textContent = (filtering ? "결과 " : "전체 ") + matches + "편";
    heading.textContent = filtering ? "검색 결과" : title;
    empty.hidden = matches > 0;
    if (pages) pages.hidden = filtering;
    if (!save) return;
    const url = new URL(location.href);
    for (const [key, value] of [["q", query], ["topic", topic]]) {
      if (value) url.searchParams.set(key, value);
      else url.searchParams.delete(key);
    }
    if (location.href !== url.href) history.replaceState(history.state, "", url);
  }

  function restore() {
    const params = new URLSearchParams(location.search);
    const saved = params.get("topic");
    topic = buttons.some(b => b.dataset.topic === saved) ? saved : "";
    input.value = params.get("q") || "";
    render(false);
  }
  buttons.forEach(button => button.addEventListener("click", () => {
    topic = topic === button.dataset.topic ? "" : button.dataset.topic;
    render(true);
  }));
  input.addEventListener("input", e => { if (!e.isComposing) render(true); });
  input.addEventListener("compositionend", () => render(true));
  empty.querySelector("button").addEventListener("click", () => {
    topic = input.value = "";
    render(true);
    input.focus();
  });
  window.addEventListener("popstate", restore);
  catalog.querySelector(".mo-field").hidden = filters.hidden = false;
  restore();
  if ((topic || input.value) && !location.hash && document.querySelector(".mo-feature")) {
    catalog.scrollIntoView();
  }
}());

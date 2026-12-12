(function () {
  "use strict";
  const content = document.querySelector(".page__content");
  if (!content) return;

  const menu = content.querySelector(".toc__menu");
  const heading = content.querySelector(".toc .nav__title");
  if (menu && heading) {
    const narrow = window.matchMedia("(max-width: 1023px)");
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.textContent = heading.textContent;
    menu.id = "mo-chapters";
    toggle.setAttribute("aria-controls", menu.id);
    heading.textContent = "";
    heading.appendChild(toggle);
    const expand = open => {
      menu.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
    };
    const adapt = () => {
      toggle.disabled = !narrow.matches;
      expand(!narrow.matches);
    };
    toggle.addEventListener("click", () => expand(menu.hidden));
    if (narrow.addEventListener) narrow.addEventListener("change", adapt);
    else narrow.addListener(adapt);
    adapt();
  }

  const progress = document.createElement("div");
  progress.setAttribute("aria-hidden", "true");
  progress.className = "mo-progress";
  document.body.appendChild(progress);
  let pending = false;
  function draw() {
    const box = content.getBoundingClientRect();
    const ratio = (window.innerHeight - box.top) / Math.max(1, box.height);
    progress.style.transform = "scaleX(" + Math.min(1, Math.max(0, ratio)) + ")";
    pending = false;
  }
  function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(draw);
  }
  window.addEventListener("scroll", schedule, { passive: true });
  window.addEventListener("resize", schedule);
  if (window.ResizeObserver) new ResizeObserver(schedule).observe(content);
  draw();
}());

(function () {
  "use strict";
  if (!window.HTMLDialogElement || !HTMLDialogElement.prototype.showModal) return;
  var content = document.querySelector(".page__content");
  if (!content) return;

  var pool = content.querySelectorAll("figure a[href]");
  var eligible = Array.prototype.filter.call(pool, function (link) {
    if (!link.querySelector("img") || link.origin !== location.origin) return false;
    return /\.(?:avif|gif|jpe?g|png|webp)$/i.test(link.pathname);
  });
  if (!eligible.length) return;

  var dialog = document.createElement("dialog");
  dialog.className = "mo-lightbox";
  dialog.setAttribute("aria-labelledby", "mo-lightbox-title");
  var bar = document.createElement("header");
  var label = document.createElement("strong");
  label.id = "mo-lightbox-title";
  label.textContent = "도식 크게 보기";
  var close = document.createElement("button");
  close.type = "button";
  close.textContent = "닫기";
  var picture = document.createElement("img");
  bar.appendChild(label);
  bar.appendChild(close);
  dialog.appendChild(bar);
  dialog.appendChild(picture);
  document.body.appendChild(dialog);
  var previous;

  eligible.forEach(function (link) {
    link.setAttribute("aria-haspopup", "dialog");
    link.addEventListener("click", function (event) {
      // The existing theme also binds a lightbox. Handle these links once.
      event.stopImmediatePropagation();
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      previous = link;
      picture.alt = link.querySelector("img").alt;
      picture.src = link.href;
      dialog.showModal();
      close.focus();
    }, true);
  });
  close.addEventListener("click", function () { dialog.close(); });
  dialog.addEventListener("click", function (event) {
    if (event.target !== dialog) return;
    var rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
  dialog.addEventListener("close", function () {
    picture.removeAttribute("src");
    if (previous) previous.focus();
  });
}());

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

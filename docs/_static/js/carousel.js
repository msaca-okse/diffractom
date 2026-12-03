// Media switcher: a container with the class dt-carousel holds several titled `media` blocks (dt-media); one is shown
// at a time, the first one first. Tabs above and arrows on the sides of the image switch between them; the arrow keys
// work while a control has the focus. An animation restarts from its first frame when it is shown again.
// Without JavaScript all blocks are shown one after the other.
(function () {
  "use strict";
  var CHEVRON = {
    prev: '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M15 5l-7 7 7 7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    next: '<svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M9 5l7 7-7 7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  };

  function shownImage(slide) {
    var imgs = slide.querySelectorAll("img");
    for (var i = 0; i < imgs.length; i++) {
      if (imgs[i].offsetHeight > 0) return imgs[i];
    }
    return null;
  }

  function restart(slide) {
    slide.querySelectorAll("img.dt-anim").forEach(function (img) {
      var base = img.getAttribute("src").split("#")[0];
      img.setAttribute("src", base + "#t" + Date.now());      // a new address string restarts the animation
    });
  }

  function setup(box) {
    var slides = Array.prototype.filter.call(box.children, function (c) {
      return c.classList.contains("dt-media");
    });
    if (slides.length < 2) return;
    var names = slides.map(function (s, i) {
      var t = s.querySelector(".dt-media-title");
      return t ? t.textContent : "View " + (i + 1);
    });
    var cur = 0;
    box.classList.add("dt-carousel-on");

    var tabs = document.createElement("div");
    tabs.className = "dt-carousel-tabs";
    tabs.setAttribute("role", "tablist");
    var tabButtons = names.map(function (name, i) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "dt-carousel-tab";
      b.setAttribute("role", "tab");
      b.textContent = name;
      b.addEventListener("click", function () { show(i); });
      tabs.appendChild(b);
      return b;
    });
    box.insertBefore(tabs, slides[0]);

    function arrow(dir, label) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "dt-carousel-arrow dt-carousel-" + dir;
      b.setAttribute("aria-label", label);
      b.innerHTML = CHEVRON[dir];
      b.addEventListener("click", function () { show((cur + (dir === "next" ? 1 : -1) + slides.length) % slides.length); });
      box.appendChild(b);
      return b;
    }
    var prev = arrow("prev", "Previous animation");
    var next = arrow("next", "Next animation");

    function place() {
      var img = shownImage(slides[cur]);
      if (!img) return;
      var top = img.offsetTop + img.offsetHeight / 2;
      [prev, next].forEach(function (b) { b.style.top = (top - b.offsetHeight / 2) + "px"; });
      // beside the image when the column leaves room, else on its edges
      var gap = 12, room = img.offsetLeft >= prev.offsetWidth + gap &&
        box.clientWidth - (img.offsetLeft + img.offsetWidth) >= next.offsetWidth + gap;
      prev.style.left = (room ? img.offsetLeft - prev.offsetWidth - gap : img.offsetLeft + 10) + "px";
      next.style.left = (room ? img.offsetLeft + img.offsetWidth + gap : img.offsetLeft + img.offsetWidth - next.offsetWidth - 10) + "px";
    }

    function show(i) {
      var changed = i !== cur;
      cur = i;
      slides.forEach(function (s, k) { s.hidden = k !== i; });
      tabButtons.forEach(function (b, k) {
        b.setAttribute("aria-selected", k === i ? "true" : "false");
        b.tabIndex = k === i ? 0 : -1;
      });
      if (changed) restart(slides[i]);
      place();
    }

    box.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        show((cur + (e.key === "ArrowRight" ? 1 : -1) + slides.length) % slides.length);
        var b = tabButtons[cur];
        if (document.activeElement && document.activeElement.classList.contains("dt-carousel-tab")) b.focus();
        e.preventDefault();
      }
    });
    slides.forEach(function (s) {
      s.querySelectorAll("img").forEach(function (img) { img.addEventListener("load", place); });
    });
    if (window.ResizeObserver) new ResizeObserver(place).observe(box);
    window.addEventListener("resize", place);
    // once the page has loaded, put the other animations in the browser cache (a plain fetch: an image element would
    // start playing them while hidden), so that switching shows them at once and from their first frame
    function preload() {
      if (!window.fetch) return;
      slides.forEach(function (s, k) {
        if (k === cur) return;
        s.querySelectorAll("img.dt-anim").forEach(function (img) {
          fetch(img.getAttribute("src").split("#")[0]).catch(function () {});
        });
      });
    }
    if (document.readyState === "complete") preload();
    else window.addEventListener("load", preload);
    show(0);
  }

  function init() { document.querySelectorAll(".dt-carousel").forEach(setup); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();

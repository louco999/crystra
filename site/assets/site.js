/* Crystra interactive site helpers: bilingual toggle, OS tabs, copy buttons, lightbox */
(function () {
  function applyLang(lang) {
    var safe = lang === "zh" ? "zh" : "en";
    document.documentElement.lang = safe === "zh" ? "zh-CN" : "en";
    document.querySelectorAll("[data-en]").forEach(function (el) {
      var val = el.getAttribute(safe === "zh" ? "data-zh" : "data-en");
      if (val !== null) {
        if (el.hasAttribute("data-html")) {
          el.innerHTML = val;
        } else {
          el.textContent = val;
        }
      }
    });
    document.querySelectorAll(".lang-btn").forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-lang") === safe);
    });
    try {
      localStorage.setItem("crystra_lang", safe);
    } catch (e) {}
  }

  // Initialize bilingual switcher if present (landing page)
  var langBtns = document.querySelectorAll(".lang-btn");
  if (langBtns.length) {
    var params = new URLSearchParams(window.location.search);
    var urlLang = params.get("lang");
    var saved = null;
    try { saved = localStorage.getItem("crystra_lang"); } catch (e) {}
    var browserZh = (navigator.language || "").toLowerCase().startsWith("zh");
    var initial = urlLang || saved || (browserZh ? "zh" : "en");
    applyLang(initial);
    langBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyLang(btn.getAttribute("data-lang"));
      });
    });
  }

  // OS Install Tabs
  document.querySelectorAll(".tabs").forEach(function (tabBar) {
    var btns = tabBar.querySelectorAll(".tab-btn");
    btns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var target = btn.getAttribute("data-tab");
        btns.forEach(function (b) { b.classList.toggle("active", b === btn); });
        var scope = tabBar.parentElement;
        scope.querySelectorAll(".tab-panel").forEach(function (panel) {
          panel.classList.toggle("active", panel.id === target);
        });
      });
    });
  });

  // Copy buttons for all <pre> blocks inside .code-wrap
  document.querySelectorAll(".code-wrap").forEach(function (wrap) {
    var pre = wrap.querySelector("pre");
    if (!pre || wrap.querySelector(".copy-btn")) return;
    var btn = document.createElement("button");
    btn.className = "copy-btn";
    btn.type = "button";
    btn.textContent = "Copy";
    btn.addEventListener("click", function () {
      var text = pre.innerText;
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () {
          btn.textContent = "Copied!";
          setTimeout(function () { btn.textContent = "Copy"; }, 1400);
        });
      }
    });
    wrap.appendChild(btn);
  });

  // Lightbox for screenshots
  var lb = document.getElementById("crystra-lightbox");
  if (!lb) {
    lb = document.createElement("div");
    lb.id = "crystra-lightbox";
    lb.className = "lightbox";
    lb.innerHTML =
      '<div class="lightbox-box">' +
      '  <img id="lb-img" src="" alt=""/>' +
      '  <div class="lightbox-foot">' +
      '    <span id="lb-cap"></span>' +
      '    <button type="button" class="lightbox-close" id="lb-close">Close (ESC)</button>' +
      "  </div>" +
      "</div>";
    document.body.appendChild(lb);
  }
  var lbImg = lb.querySelector("#lb-img");
  var lbCap = lb.querySelector("#lb-cap");
  function closeLb() { lb.classList.remove("open"); }
  lb.querySelector("#lb-close").addEventListener("click", closeLb);
  lb.addEventListener("click", function (e) { if (e.target === lb) closeLb(); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") closeLb(); });

  document.querySelectorAll("[data-zoom]").forEach(function (el) {
    el.addEventListener("click", function () {
      var img = el.tagName === "IMG" ? el : el.querySelector("img");
      if (!img) return;
      lbImg.src = img.getAttribute("src");
      lbCap.textContent = el.getAttribute("data-zoom-cap") || img.getAttribute("alt") || "";
      lb.classList.add("open");
    });
  });
})();

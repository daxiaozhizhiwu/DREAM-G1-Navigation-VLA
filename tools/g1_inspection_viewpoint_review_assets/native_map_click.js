(function () {
  "use strict";

  function setDashInput(input, value) {
    const descriptor = Object.getOwnPropertyDescriptor(
      window.HTMLInputElement.prototype,
      "value"
    );
    descriptor.set.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
    input.dispatchEvent(new Event("change", { bubbles: true }));
  }

  function emitMapClick(image, event) {
    const bridge = document.getElementById("map-click-bridge");
    if (!bridge) {
      return;
    }
    const bounds = image.getBoundingClientRect();
    if (bounds.width <= 0 || bounds.height <= 0) {
      return;
    }
    const xFraction = Math.max(
      0,
      Math.min(1, (event.clientX - bounds.left) / bounds.width)
    );
    const yFraction = Math.max(
      0,
      Math.min(1, (event.clientY - bounds.top) / bounds.height)
    );
    const xMin = Number(image.dataset.xMin);
    const xMax = Number(image.dataset.xMax);
    const yMin = Number(image.dataset.yMin);
    const yMax = Number(image.dataset.yMax);
    if (![xMin, xMax, yMin, yMax].every(Number.isFinite)) {
      return;
    }
    // The server deliberately renders the vertically flipped field view:
    // reviewed-map y increases downward on this image.
    const x = xMin + xFraction * (xMax - xMin);
    const y = yMin + yFraction * (yMax - yMin);
    setDashInput(
      bridge,
      JSON.stringify({ x: x, y: y, nonce: Date.now() })
    );
  }

  function install() {
    const image = document.getElementById("native-map-image");
    if (!image) {
      window.setTimeout(install, 150);
      return;
    }
    if (image.dataset.nativeMapClickInstalled !== "1") {
      image.dataset.nativeMapClickInstalled = "1";
      image.addEventListener("click", function (event) {
        event.preventDefault();
        emitMapClick(image, event);
      });
    }
    if (
      new URLSearchParams(window.location.search).has("native_click_selftest") &&
      image.dataset.nativeMapClickSelfTested !== "1"
    ) {
      image.dataset.nativeMapClickSelfTested = "1";
      const selfTest = function () {
        const bounds = image.getBoundingClientRect();
        if (bounds.width <= 0 || bounds.height <= 0) {
          window.setTimeout(selfTest, 150);
          return;
        }
        image.dispatchEvent(
          new MouseEvent("click", {
            bubbles: true,
            // The built-in smoke test targets the current-session origin,
            // which is inside the verified 0.30 m inflated free component in
            // the archived real navigation fixture used by CI/field review.
            clientX: bounds.left + bounds.width * 0.45,
            clientY: bounds.top + bounds.height * 0.44,
          })
        );
      };
      window.setTimeout(selfTest, 350);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", install);
  } else {
    install();
  }
})();

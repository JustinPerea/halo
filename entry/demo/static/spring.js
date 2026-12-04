// A damped spring stepped per frame. Defined by perceived duration and bounce, converted with
// stiffness = (2*pi/duration)^2 and damping = 4*pi*(1 - bounce)/duration at mass 1 (motion:apple.spring-model).
// Position springs may overshoot; opacity uses bounce 0 so it never does (motion:spring.m3-semantics).
(function () {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");

  function spring({ from, to, duration = 0.4, bounce = 0, onUpdate, onDone }) {
    const k = Math.pow((2 * Math.PI) / duration, 2);
    const c = (4 * Math.PI * (1 - bounce)) / duration;
    let x = from, v = 0, last = null, raf = 0;
    function step(t) {
      if (last === null) last = t;
      let dt = Math.min((t - last) / 1000, 1 / 30);
      last = t;
      // Two half steps keep the integration stable at the stiffer settings.
      for (let i = 0; i < 2; i++) {
        const a = -k * (x - to) - c * v;
        v += a * (dt / 2);
        x += v * (dt / 2);
      }
      onUpdate(x);
      if (Math.abs(x - to) < 0.001 && Math.abs(v) < 0.01) { onUpdate(to); onDone && onDone(); return; }
      raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }

  // A block arrives: a short rise with a little bounce, opacity without overshoot. With reduced motion only
  // the fade runs (access:material.reduced-motion-transitions).
  function arrive(el) {
    if (reduce.matches) {
      el.style.transform = "";
      spring({ from: 0, to: 1, duration: 0.2, onUpdate: (o) => (el.style.opacity = o) });
      return;
    }
    spring({ from: 8, to: 0, duration: 0.45, bounce: 0.15,
             onUpdate: (y) => (el.style.transform = `translateY(${y}px)`) });
    spring({ from: 0, to: 1, duration: 0.3, bounce: 0, onUpdate: (o) => (el.style.opacity = o) });
  }

  // The chosen strength word settles into place after the slider moves (bounce for the end of a gesture,
  // motion:apple.spring-guidance).
  function settle(el) {
    if (reduce.matches) return;
    spring({ from: 0.9, to: 1, duration: 0.35, bounce: 0.3, onUpdate: (s) => (el.style.transform = `scale(${s})`) });
  }

  window.Spring = { spring, arrive, settle };
})();

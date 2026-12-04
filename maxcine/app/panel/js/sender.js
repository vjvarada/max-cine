// A serial, throttled "latest value wins" sender.
//
// - At most one request is in flight, so the server applies writes in the order they were made.
// - Requests start no closer than `interval` ms apart (50 ms: about 20 a second).
// - Values pushed while a request is in flight are merged and sent next, so the final value of a
//   drag is always the last one sent. `flush()` sends it at once, without waiting for the interval.

export function createSender(send, { interval = 50, merge = (a, b) => ({ ...a, ...b }), onResult, onError, onIdle } = {}) {
  let pending = null;
  let inFlight = false;
  let timer = null;
  let urgent = false;
  let last = -Infinity;
  const waiters = [];

  const busy = () => inFlight || timer !== null || pending !== null;

  function schedule() {
    if (inFlight || timer !== null || pending === null) return;
    const wait = urgent ? 0 : Math.max(0, last + interval - performance.now());
    timer = setTimeout(fire, wait);
  }

  async function fire() {
    timer = null;
    if (pending === null || inFlight) return;
    const payload = pending;
    pending = null;
    urgent = false;
    inFlight = true;
    last = performance.now();
    try {
      const result = await send(payload);
      if (onResult) onResult(result, payload);
    } catch (err) {
      if (onError) onError(err, payload);
    } finally {
      inFlight = false;
      if (pending !== null) {
        schedule();
      } else {
        if (onIdle) onIdle();
        waiters.splice(0).forEach((resolve) => resolve());
      }
    }
  }

  function idle() {
    return busy() ? new Promise((resolve) => waiters.push(resolve)) : Promise.resolve();
  }

  return {
    push(payload) {
      pending = pending === null ? payload : merge(pending, payload);
      schedule();
    },
    flush() {
      urgent = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      schedule();
      return idle();
    },
    idle,
    get busy() {
      return busy();
    },
  };
}

// Node-API polyfills for React Native (Hermes) runtime.
// Some bundled libraries (e.g. realtime/websocket deps) call Node's
// process.emitWarning, which does not exist in RN — throwing a fatal
// TypeError at startup (white screen). This module must be imported
// FIRST in index.ts, before App.

if (typeof global.process === 'undefined') {
  global.process = {};
}

if (typeof process.emitWarning !== 'function') {
  process.emitWarning = function emitWarning(warning) {
    try {
      console.warn('[emitWarning]', String(warning));
    } catch (e) {
      // no-op — never let the polyfill itself throw
    }
  };
}

if (typeof process.nextTick !== 'function') {
  process.nextTick = function nextTick(fn) {
    try {
      Promise.resolve().then(fn);
    } catch (e) {
      // no-op
    }
  };
}

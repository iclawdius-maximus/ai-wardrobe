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

// ── Hermes lacks ES2021 WeakRef/FinalizationRegistry; modern three.js
//    references them (GPU resource disposal tracking). No-op polyfills are
//    safe: we dispose three.js resources explicitly via disposeObject3D.
if (typeof global.FinalizationRegistry === 'undefined') {
  global.FinalizationRegistry = class FinalizationRegistry {
    constructor(_callback) {}
    register(_target, _heldValue, _unregisterToken) {}
    unregister(_unregisterToken) {}
    cleanupSome(_callback) {}
  };
}

if (typeof global.WeakRef === 'undefined') {
  // Strong-ref fallback: acceptable for the spike (explicit disposal covers cleanup)
  global.WeakRef = class WeakRef {
    constructor(target) {
      this._target = target;
    }
    deref() {
      return this._target;
    }
  };
}

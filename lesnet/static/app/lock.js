// LesNet's lock for tracked spots: it keeps out someone who picks up an unlocked phone.
//
// The Android app asks the phone's own screen lock. A website asks for a passcode, and once that is set, a fingerprint or
// face can stand in for it (a passkey, checked by the device itself; LesNet's server is never asked). It is a door, not
// a safe: the photos aren't encrypted, so it doesn't stop an expert who has a copy of the browser's files.
(function (g) {
  "use strict";
  const KEY = "lesnet-lock", ROUNDS = 310000, FREE = 5, AWAY = 60000;     // tries before a wait; how long the app may be out of sight before it locks again
  const pack = (b) => btoa(String.fromCharCode(...new Uint8Array(b))), unpack = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  const random = (n) => crypto.getRandomValues(new Uint8Array(n));
  async function stretch(code, salt) {                                    // slow on purpose
    const k = await crypto.subtle.importKey("raw", new TextEncoder().encode(code), "PBKDF2", false, ["deriveBits"]);
    return pack(await crypto.subtle.deriveBits({ name: "PBKDF2", hash: "SHA-256", salt: unpack(salt), iterations: ROUNDS }, k, 256));
  }

  class Lock {
    // phone: the Android app's way of asking its own screen lock. It answers true, false, or null when the phone has none.
    constructor(phone = null) { this.phone = phone; this.open = false; this.left = 0; }
    get kept() { try { return JSON.parse(localStorage.getItem(KEY)); } catch (_) { return null; } }
    set kept(v) { v ? localStorage.setItem(KEY, JSON.stringify(v)) : localStorage.removeItem(KEY); }
    get on() { return !!this.kept; }
    get shut() { return this.on && !this.open; }
    get way() { return this.kept?.way || null; }                          // "phone" or "code"
    get touch() { return !!this.kept?.key; }

    async usePhone() { if (!this.phone) return null; const yes = await this.phone(); if (yes) { this.kept = { way: "phone" }; this.open = true; } return yes; }
    async useCode(code) { const salt = pack(random(16)); this.kept = { way: "code", salt, hash: await stretch(code, salt), wrong: 0, until: 0 }; this.open = true; }
    off() { if (this.shut) return false; this.kept = null; return true; }
    forget() { this.kept = null; this.open = false; }                     // only after everything it guarded has been erased

    waiting(now = Date.now()) { return Math.max(0, Math.ceil(((this.kept?.until || 0) - now) / 1000)); }
    async tryCode(code, now = Date.now()) {
      const k = this.kept; if (k?.way !== "code" || this.waiting(now)) return false;
      if (await stretch(code, k.salt) === k.hash) { this.kept = { ...k, wrong: 0, until: 0 }; return this.open = true; }
      const wrong = k.wrong + 1; this.kept = { ...k, wrong, until: wrong < FREE ? 0 : now + Math.min(3600, 30 * 2 ** (wrong - FREE)) * 1000 }; return false;
    }
    // null: the phone's lock is gone. Only someone who could open it can have removed it, so nobody new is let in.
    async tryPhone() { return this.way === "phone" && !!this.phone && (await this.phone()) !== false && (this.open = true); }

    // A fingerprint or face in place of the passcode.
    static async canTouch() { try { return await PublicKeyCredential.isUserVerifyingPlatformAuthenticatorAvailable(); } catch (_) { return false; } }
    async addTouch() {
      if (!this.open || this.way !== "code") return false;
      const c = await navigator.credentials.create({ publicKey: { challenge: random(32), rp: { name: "LesNet" }, user: { id: random(16), name: "My spots", displayName: "My spots" }, pubKeyCredParams: [{ type: "public-key", alg: -7 }, { type: "public-key", alg: -257 }],
        authenticatorSelection: { authenticatorAttachment: "platform", userVerification: "required", residentKey: "discouraged" }, attestation: "none", timeout: 60000 } });
      this.kept = { ...this.kept, key: pack(c.rawId) }; return true;
    }
    async tryTouch() {
      if (!this.touch) return false;
      const c = await navigator.credentials.get({ publicKey: { challenge: random(32), allowCredentials: [{ type: "public-key", id: unpack(this.kept.key), transports: ["internal"] }], userVerification: "required", timeout: 60000 } });
      return !!(new Uint8Array(c.response.authenticatorData)[32] & 4) && (this.open = true);      // the device says it checked the person, not only that it was touched
    }

    away(now = Date.now()) { this.left = now; }
    back(now = Date.now()) { if (this.open && this.on && this.left && now - this.left > AWAY) this.open = false; this.left = 0; return this.shut; }
  }
  g.LesNetLock = Lock;
})(typeof self === "undefined" ? globalThis : self);

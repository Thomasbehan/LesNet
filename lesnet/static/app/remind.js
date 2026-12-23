// LesNet reminders: when to look at each spot again, and the calendar file that says so.
//
// The Android app reminds by itself. A website can't be relied on to wake a phone unless a server keeps a list of
// people, and LesNet keeps none, so there the reminder goes into the visitor's own calendar. Neither names the spot or the person:
// calendars are often shared, and a notification shows on a locked screen.
(function (g) {
  "use strict";
  const DAY = 864e5, HOUR = 10;                                          // ten in the morning: daylight, and not a bad time to be told
  const morning = (t) => { const d = new Date(t); d.setHours(0, 0, 0, 0); return d; };
  function next(s) { const d = morning(s.checks.at(-1).t); d.setDate(d.getDate() + s.every); d.setHours(HOUR); return d; }
  const left = (s, now = Date.now()) => Math.round((morning(next(s)) - morning(now)) / DAY);

  const two = (n) => String(n).padStart(2, "0"), date = (d) => `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}`;
  function calendar(s, site, now = Date.now(), say = (t) => t) {
    const at = next(s); if (at <= now) { at.setTime(+morning(now)); at.setDate(at.getDate() + 1); at.setHours(HOUR); }      // overdue: tomorrow
    const line = (t) => say(t).replace(/([,;\\])/g, "\\$1");             // a calendar file reads a bare comma as the end of a text
    const lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//LesNet//Reminders//EN", "CALSCALE:GREGORIAN", "METHOD:PUBLISH", "BEGIN:VEVENT",
      `UID:${s.id}@lesnet`, `SEQUENCE:${s.checks.length}`,               // the same event each time, so a later file moves it instead of adding another
      `DTSTAMP:${new Date(now).toISOString().replace(/[-:]|\.\d+/g, "")}`, `DTSTART:${date(at)}T${two(HOUR)}0000`, `DTEND:${date(at)}T${two(HOUR)}1500`,      // no time zone: ten o'clock wherever you are
      `SUMMARY:${line("Look at a spot again")}`, `DESCRIPTION:${line("Check it in LesNet and compare it with last time.")}`, `URL:${site}`, "TRANSP:TRANSPARENT",
      "BEGIN:VALARM", "ACTION:DISPLAY", `DESCRIPTION:${line("Look at a spot again")}`, "TRIGGER:PT0S", "END:VALARM", "END:VEVENT", "END:VCALENDAR"];
    return lines.join("\r\n") + "\r\n";
  }
  g.LesNetReminders = { next, left, calendar };
})(typeof self === "undefined" ? globalThis : self);

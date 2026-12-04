"""Final TIX chat-window layer.

Inspired by the compact, docked support-chat interaction in the supplied references.
This is a presentation-only layer. TIX's white/ink/red identity remains unchanged;
all agent, search, product, pricing, and Groq logic stay in their existing modules.

Keeping this stylesheet separate from legacy storefront styles means future UI
changes do not require editing the large inline storefront markup.
"""

MODERN_CHAT_CSS = r"""
<style>
:root {
  --tix-window-ink: #17181b;
  --tix-window-red: #e11d2e;
  --tix-window-subtle: #f6f7f9;
  --tix-window-border: #e8e9ed;
}

/* Floating support-widget proportions: close to the reference, in TIX colors. */
.st-key-chat_panel {
  position: fixed !important;
  width: 432px !important;
  max-width: calc(100vw - 36px) !important;
  height: min(708px, calc(var(--tix-view-height, 100dvh) - 36px)) !important;
  max-height: none !important;
  right: 20px !important;
  left: auto !important;
  top: calc(var(--tix-view-top, 0px) + var(--tix-view-height, 100dvh) - min(708px, calc(var(--tix-view-height, 100dvh) - 36px)) - 18px) !important;
  bottom: auto !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
  background: #fff !important;
  border: 1px solid var(--tix-window-border) !important;
  border-radius: 23px !important;
  backdrop-filter: none !important;
  box-shadow: 0 22px 60px rgba(16, 20, 30, .18), 0 4px 14px rgba(16, 20, 30, .06) !important;
  transform-origin: bottom right !important;
  transform: translateY(14px) scale(.985) !important;
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
  transition: opacity .21s ease, transform .21s cubic-bezier(.2,.8,.2,1), visibility 0s linear .21s !important;
  z-index: 1000 !important;
}
body.tix-open .st-key-chat_panel {
  transform: translateY(0) scale(1) !important;
  opacity: 1 !important;
  visibility: visible !important;
  pointer-events: auto !important;
  transition: opacity .21s ease, transform .21s cubic-bezier(.2,.8,.2,1), visibility 0s !important;
}
.st-key-chat_panel > [data-testid="stVerticalBlock"] {
  display: flex !important;
  flex-direction: column !important;
  min-height: 0 !important;
  height: 100% !important;
  gap: 0 !important;
  overflow: hidden !important;
}
.st-key-chat_panel > [data-testid="stLayoutWrapper"]:has(> .st-key-chat_msgs),
.st-key-chat_panel > [data-testid="stLayoutWrapper"]:has(> .st-key-chat_composer) {
  min-width: 0 !important;
}

.st-key-chat_panel > [data-testid="stElementContainer"]:has(.tix-head) {
  height: 72px !important;
  min-height: 72px !important;
  flex: 0 0 72px !important;
  overflow: hidden !important;
}

/* Branded, fixed header; logo at left and both real controls at right. */
.st-key-chat_panel .tix-head {
  width: 100% !important;
  height: 72px !important;
  min-height: 72px !important;
  display: grid !important;
  grid-template-columns: minmax(0, 1fr) 34px !important;
  align-items: center !important;
  gap: 8px !important;
  padding: 0 14px !important;
  direction: ltr !important;
  background: linear-gradient(120deg, #19191c 0%, #29292e 100%) !important;
  border-bottom: 3px solid var(--tix-window-red) !important;
  border-radius: 22px 22px 0 0 !important;
  box-sizing: border-box !important;
}
.st-key-chat_panel .tix-head .tix-id {
  grid-column: 1 !important;
  grid-row: 1 !important;
  min-width: 0 !important;
  display: flex !important;
  justify-content: flex-start !important;
  gap: 11px !important;
  padding-right: 38px !important;
}
.st-key-chat_panel .tix-head .av.a.lg {
  width: 42px !important;
  height: 42px !important;
  flex: 0 0 42px !important;
  border-radius: 13px !important;
  background-color: #09090b !important;
  border: 1px solid rgba(255,255,255,.16) !important;
  box-sizing: border-box !important;
}
.st-key-chat_panel .tix-head .tix-title {
  color: #fff !important;
  font-size: 17px !important;
  font-weight: 800 !important;
  line-height: 1.35 !important;
}
.st-key-chat_panel .tix-head .tix-sub {
  color: #cdd0d6 !important;
  font-size: 12px !important;
  direction: rtl !important;
  text-align: left !important;
  line-height: 1.35 !important;
}
.st-key-chat_panel .tix-head .tix-dot {
  background-color: #42cc85 !important;
  box-shadow: 0 0 0 3px rgba(66,204,133,.13) !important;
}
.st-key-chat_panel #tix-close {
  grid-column: 2 !important;
  grid-row: 1 !important;
  width: 34px !important;
  height: 34px !important;
  display: grid !important;
  place-items: center !important;
  border-radius: 10px !important;
  background: none !important;
  color: #fff !important;
  font: 400 24px/1 system-ui, sans-serif !important;
  transition: background .16s ease !important;
}
.st-key-chat_panel #tix-close:hover { background: rgba(255,255,255,.12) !important; }
.st-key-new_chat {
  position: absolute !important;
  top: 17px !important;
  right: 55px !important;
  width: 38px !important;
  height: 38px !important;
  z-index: 3 !important;
}
.st-key-new_chat button {
  width: 38px !important;
  height: 38px !important;
  padding: 0 !important;
  min-height: 0 !important;
  color: #f2f2f3 !important;
  background: transparent !important;
  border: none !important;
  border-radius: 10px !important;
}
.st-key-new_chat button:hover { color: #fff !important; background: rgba(255,255,255,.12) !important; }

/* The conversation is the ONLY long scroll region. */
.st-key-chat_msgs {
  flex: 1 1 0 !important;
  min-height: 0 !important;
  height: auto !important;
  overflow-y: auto !important;
  overflow-x: hidden !important;
  scrollbar-width: thin !important;
  scrollbar-color: #d7d9de transparent !important;
  overscroll-behavior: contain !important;
  background: #fff !important;
  padding: 17px 15px 16px !important;
}
.st-key-chat_msgs > [data-testid="stVerticalBlock"] { min-height: 0 !important; height: auto !important; }
.st-key-chat_panel .row {
  display: flex !important;
  align-items: flex-end !important;
  width: 100% !important;
  direction: rtl !important;
  gap: 0 !important;
  margin: 9px 0 !important;
}
.st-key-chat_panel .row .av { display: none !important; }
.st-key-chat_panel .row.u { justify-content: flex-start !important; }
.st-key-chat_panel .row.a { justify-content: flex-end !important; }
.st-key-chat_panel .row .bubble {
  flex: 0 1 auto !important;
  min-width: 0 !important;
  max-width: 88% !important;
  width: fit-content !important;
  padding: 12px 14px !important;
  font-size: 14.5px !important;
  line-height: 1.72 !important;
  direction: rtl !important;
  text-align: right !important;
  overflow-wrap: anywhere !important;
  box-shadow: none !important;
  border-radius: 17px !important;
}
.st-key-chat_panel .row.u .bubble.u {
  max-width: 86% !important;
  background: #1a1a1d !important;
  color: #fff !important;
  border: 1px solid #1a1a1d !important;
  border-bottom-right-radius: 6px !important;
}
.st-key-chat_panel .row.a .bubble.a {
  max-width: 91% !important;
  background: #f6f7f9 !important;
  color: #1d1f23 !important;
  border: 1px solid #eaecf0 !important;
  border-bottom-left-radius: 6px !important;
}
.st-key-chat_panel .row.a .bubble.welcome {
  width: auto !important;
  max-width: 95% !important;
  padding: 15px 17px !important;
}
.st-key-chat_panel .bubble.welcome .w1,
.st-key-chat_panel .bubble.welcome .w2 { font-size: 16px !important; line-height: 1.52 !important; }
.st-key-chat_panel .bubble.welcome .w3 { font-size: 12.5px !important; line-height: 1.6 !important; margin-top: 7px !important; }
.st-key-chat_panel .bubble .rq { border-radius: 9px !important; }
.st-key-chat_panel .bubble.typing { padding: 14px 18px !important; }

/* Compact product previews stay horizontally scrollable, not page-breaking. */
.st-key-chat_panel .cards {
  direction: rtl !important;
  overflow-x: auto !important;
  max-width: 100% !important;
  gap: 9px !important;
  margin: 8px 0 10px !important;
  padding: 3px 2px 9px !important;
  scroll-snap-type: x proximity !important;
}
.st-key-chat_panel .card {
  flex: 0 0 145px !important;
  scroll-snap-align: start !important;
  border: 1px solid #e5e7eb !important;
  border-radius: 15px !important;
  box-shadow: 0 1px 4px rgba(0,0,0,.035) !important;
  transition: box-shadow .15s ease, transform .15s ease, border-color .15s ease !important;
}
.st-key-chat_panel .card:hover {
  transform: translateY(-2px) !important;
  border-color: #d0d3da !important;
  box-shadow: 0 7px 16px rgba(0,0,0,.08) !important;
}
.st-key-chat_panel .card .cd { background: var(--tix-window-red) !important; }

/* Clickable prompts are small support-chat rows, not large storefront tiles. */
.st-key-chat_panel .st-key-chat_chips { background: #fff !important; }
.st-key-chat_chips [data-testid="stVerticalBlock"] {
  display: grid !important;
  grid-template-columns: minmax(0,1fr) !important;
  gap: 7px !important;
  direction: rtl !important;
}
.st-key-chat_chips [data-testid="stElementContainer"] { margin: 0 !important; min-width: 0 !important; width: 100% !important; }
.st-key-chat_chips button {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  width: 100% !important;
  height: 38px !important;
  min-height: 38px !important;
  padding: 0 12px !important;
  gap: 8px !important;
  border: 1px solid #e6e8ee !important;
  border-radius: 12px !important;
  background: #fff !important;
  color: #27292d !important;
  box-shadow: none !important;
  transform: none !important;
  transition: border-color .14s ease, background-color .14s ease !important;
  direction: rtl !important;
  text-align: right !important;
}
.st-key-chat_chips button:hover { border-color: #f3aab0 !important; background: #fff6f7 !important; }
.st-key-chat_chips button p {
  margin: 0 !important;
  min-width: 0 !important;
  font-size: 12.5px !important;
  font-weight: 600 !important;
  line-height: 1.4 !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
  text-align: right !important;
}
.st-key-chat_chips button::before {
  content: "\2727" !important;
  display: inline-grid !important;
  place-items: center !important;
  width: 17px !important;
  height: 17px !important;
  flex: 0 0 17px !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: none !important;
  color: var(--tix-window-red) !important;
  font: 600 17px/1 system-ui, sans-serif !important;
}
.st-key-chat_chips button::after { display: none !important; }

/* Footer stays put above mobile keyboards and when messages are long. */
.st-key-chat_composer {
  flex: 0 0 auto !important;
  width: 100% !important;
  background: #fff !important;
  border-top: 1px solid #f0f1f3 !important;
  padding: 11px 14px calc(10px + env(safe-area-inset-bottom, 0px)) !important;
}
.st-key-chat_composer [data-testid="stChatInput"] {
  width: 100% !important;
  min-height: 49px !important;
  margin: 0 !important;
  border: 1.5px solid #d8dade !important;
  border-radius: 14px !important;
  background: #fff !important;
  box-shadow: none !important;
  transition: border-color .15s ease, box-shadow .15s ease !important;
}
.st-key-chat_composer [data-testid="stChatInput"]:focus-within {
  border-color: var(--tix-window-red) !important;
  box-shadow: 0 0 0 3px rgba(225,29,46,.08) !important;
}
.st-key-chat_composer [data-testid="stChatInput"] > div,
.st-key-chat_composer [data-testid="stChatInput"] div:focus-within {
  border: 0 !important;
  border-radius: 14px !important;
  background: transparent !important;
  box-shadow: none !important;
}
.st-key-chat_composer [data-testid="stChatInput"] textarea {
  min-height: 40px !important;
  padding: 11px 7px !important;
  font-size: 14px !important;
  line-height: 1.45 !important;
  color: #151515 !important;
  direction: rtl !important;
  text-align: right !important;
}
.st-key-chat_composer [data-testid="stChatInput"] button {
  width: 36px !important;
  height: 36px !important;
  min-height: 36px !important;
  margin: 4px !important;
  background: #1b1b1d !important;
  color: #fff !important;
  border-radius: 10px !important;
}
.st-key-chat_composer [data-testid="stChatInput"] button:disabled { background: #e3e4e7 !important; }
.st-key-chat_composer .tix-trial-footer {
  direction: rtl !important;
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  margin: 8px 3px 0 !important;
  gap: 8px !important;
  font: 500 11px/1.3 'Tajawal', system-ui, sans-serif !important;
  color: #858992 !important;
}
.st-key-chat_composer .tix-trial-footer strong {
  color: #4a4d55 !important;
  font-weight: 700 !important;
}
.st-key-chat_composer .tix-trial-footer.tix-trial-ended strong { color: #ba1929 !important; }

/* Small discreet reply buttons preserve the existing reply-to flow. */
[class*="st-key-reply_u_"] button,
[class*="st-key-reply_a_"] button { font-size: 11px !important; }

/* Closed launcher remains TIX-branded; panel covers it when opened. */
#tix-fab {
  bottom: 20px !important;
  right: 20px !important;
  width: 58px !important;
  height: 58px !important;
  border: 1px solid rgba(255,255,255,.7) !important;
  border-radius: 20px !important;
  background: #19191c !important;
  box-shadow: 0 8px 22px rgba(20,20,23,.22) !important;
}
#tix-fab:hover { transform: translateY(-3px) !important; }
body.tix-open #tix-fab { visibility: hidden !important; pointer-events: none !important; }

@media (max-width: 560px) {
  .st-key-chat_panel {
    right: 12px !important;
    width: calc(100vw - 24px) !important;
    max-width: none !important;
    height: calc(var(--tix-view-height, 100dvh) - 24px) !important;
    top: calc(var(--tix-view-top, 0px) + 12px) !important;
    border-radius: 20px !important;
    transform-origin: bottom center !important;
  }
  .st-key-chat_panel .tix-head { border-radius: 19px 19px 0 0 !important; }
  .st-key-chat_msgs { padding: 12px !important; }
  .st-key-chat_panel .row .bubble { max-width: 94% !important; font-size: 14px !important; }
  .st-key-chat_panel .row.u .bubble.u { max-width: 91% !important; }
  .st-key-chat_composer { padding-left: 11px !important; padding-right: 11px !important; }
  #tix-fab { right: 14px !important; bottom: 14px !important; }
}
@media (prefers-reduced-motion: reduce) {
  .st-key-chat_panel,
  .st-key-chat_panel button,
  .st-key-chat_panel .card,
  #tix-fab { transition: none !important; animation: none !important; }
}
.st-key-chat_composer [data-testid="stChatInput"] textarea {
  display: block !important;
  box-sizing: border-box !important;
  flex: 1 1 auto !important;
  width: 100% !important;
  border: 0 !important;
  outline: 0 !important;
  box-shadow: none !important;
  background: transparent !important;
  resize: none !important;
}

</style>
"""

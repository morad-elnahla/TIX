"""Reference-aligned TIX floating chat: same TIX black/red/white identity.

Responsive CSS only; product tiles remain server-generated and link to live TIX
product detail URLs. The TIX welcome artwork is a crop of the user-supplied UI.
"""
EXACT_CHAT_CSS = r"""
<style>
/* Floating panel geometry and smooth movement */
.st-key-chat_panel {
  width: 525px !important;
  max-width: calc(100vw - 32px) !important;
  height: min(735px, calc(var(--tix-view-height, 100dvh) - 28px)) !important;
  right: 16px !important;
  top: calc(var(--tix-view-top, 0px) + var(--tix-view-height, 100dvh) - min(735px, calc(var(--tix-view-height, 100dvh) - 28px)) - 14px) !important;
  border-radius: 22px !important;
  background: #ffffff !important;
  box-shadow: 0 24px 65px rgba(14,18,30,.18), 0 6px 24px rgba(14,18,30,.08) !important;
}
body.tix-full .st-key-chat_panel {
  width: min(900px, calc(100vw - 32px)) !important;
  height: calc(var(--tix-view-height, 100dvh) - 28px) !important;
  top: calc(var(--tix-view-top, 0px) + 14px) !important;
  right: 16px !important;
}
.st-key-chat_panel .tix-head {
  height: 76px !important;
  min-height: 76px !important;
  grid-template-columns: minmax(0, 1fr) auto !important;
  background: linear-gradient(135deg, #0d0d0e, #1d1d1f) !important;
  border-bottom: 4px solid #e80016 !important;
  padding: 0 16px !important;
  gap: 10px !important;
}
.st-key-chat_panel > [data-testid="stElementContainer"]:has(.tix-head) {
  height: 76px !important;
  min-height: 76px !important;
  flex: 0 0 76px !important;
}
.st-key-chat_panel .tix-head .tix-id { padding-right: 4px !important; gap: 11px !important; }
.st-key-chat_panel .tix-head .av.a.lg { width: 46px !important; height: 46px !important; flex-basis: 46px !important; }
.st-key-chat_panel .tix-head .tix-title { font-size: 20px !important; letter-spacing: -.35px !important; }
.st-key-chat_panel .tix-head .tix-sub { font-size: 12.5px !important; color:#ececef !important; }
.st-key-chat_panel .tix-head .tix-dot { display: inline-block !important; width: 9px !important; height: 9px !important; }
.st-key-chat_panel .tix-head-actions { display: flex !important; justify-content: end !important; align-items: center !important; gap: 5px !important; }
.st-key-chat_panel #tix-expand, .st-key-chat_panel #tix-close {
  color: #fff !important; background: transparent !important;
  border: 0 !important; width: 34px !important; height: 36px !important;
  display: inline-flex !important; align-items: center !important; justify-content: center !important;
  padding: 4px !important; border-radius: 9px !important;
  cursor: pointer !important; transition: background .18s ease !important;
}
.st-key-chat_panel #tix-expand svg { width: 23px !important; height: 23px !important; }
.st-key-chat_panel #tix-close { font-size: 30px !important; font-weight: 300 !important; }
.st-key-chat_panel #tix-expand:hover, .st-key-chat_panel #tix-close:hover { background: rgba(255,255,255,.14) !important; }
/* Keep new-chat action (real, does not grant new credits) beside header icons. */
.st-key-new_chat { right: 96px !important; top: 18px !important; width: 32px !important; height: 36px !important; }
.st-key-new_chat button { width: 32px !important; height: 36px !important; border-radius: 9px !important; }

/* Main scrollable transcript: greeting and product tiles live here */
.st-key-chat_msgs {
  background: #fff !important; padding: 18px 14px 24px !important;
  scrollbar-color: #d6d9e0 transparent !important;
}
.st-key-chat_panel .row { margin: 8px 0 13px !important; align-items: flex-start !important; gap: 9px !important; }
.st-key-chat_panel .row .av { display: block !important; flex: 0 0 30px !important; width: 30px !important; height: 30px !important; border-radius: 50% !important; }
.st-key-chat_panel .row .av.u {
  background-color: #f2f3f5 !important; border: 1px solid #e9eaed !important;
}
.st-key-chat_panel .row .bubble {
  max-width: 87% !important; padding: 11px 14px !important;
  border-radius: 17px !important; font-size: 14px !important;
  line-height: 1.65 !important; font-family: 'Tajawal', system-ui, sans-serif !important;
}
.st-key-chat_panel .row.u .bubble.u {
  background: #19191c !important; color: #fff !important;
  border: 1px solid #19191c !important;
  border-top-right-radius: 18px !important; border-bottom-right-radius: 6px !important;
}
.st-key-chat_panel .row.a .bubble.a {
  background: #f2f3f6 !important; border: 1px solid #f0f1f3 !important;
  color: #111111 !important; border-top-left-radius: 18px !important;
  border-bottom-left-radius: 6px !important;
}

/* Welcome hero: bags on the left, shopping copy on the right */
.st-key-chat_welcome { margin-top: 8px !important; margin-bottom: 18px !important; }
.st-key-chat_welcome .tix-welcome {
  display: flex !important; direction: rtl !important;
  min-height: 200px !important; gap: 3px !important;
  border-radius: 22px !important; padding: 12px 12px 12px 3px !important;
  background: linear-gradient(100deg,#fff9fa,#fff) !important;
}
.st-key-chat_welcome .tix-welcome-copy {
  flex: 1 1 54% !important; min-width: 0 !important;
  text-align: right !important; display: flex !important; flex-direction: column !important;
  justify-content: center !important; padding-right: 12px !important;
}
.st-key-chat_welcome .tix-welcome-art {
  flex: 0 0 44% !important; min-width: 0 !important;
  align-self: center !important; overflow: hidden !important;
  border-radius: 26px 40px 24px 24px !important;
  background: #fdf2f4 !important;
}
.st-key-chat_welcome .tix-welcome-art img { width: 100% !important; height: auto !important; display: block !important; object-fit: contain !important; }
.st-key-chat_welcome .w1 { font-size: clamp(19px, 2.2vw, 28px) !important; font-weight: 800 !important; line-height: 1.18 !important; color: #050505 !important; }
.st-key-chat_welcome .w1 span { display: inline-block !important; font-weight: 800 !important; direction: ltr !important; text-decoration: underline !important; text-decoration-color: #e50016 !important; text-underline-offset: 6px !important; }
.st-key-chat_welcome .w2 { font-size: clamp(14px, 1.9vw, 21px) !important; font-weight: 800 !important; line-height: 1.35 !important; color: #080808 !important; margin-top: 7px !important; }
.st-key-chat_welcome .w3 { font-size: 12.5px !important; line-height: 1.6 !important; color: #52545b !important; margin-top: 7px !important; }

/* Welcome shortcuts */
.st-key-chat_chips [data-testid="stVerticalBlock"] { display:grid !important; gap:10px !important; grid-template-columns: minmax(0,1fr) !important; }
.st-key-chat_chips button { height: 53px !important; min-height:53px !important; border:1px solid #dfe2e7 !important; border-radius:16px !important; padding: 0 13px !important; }
.st-key-chat_chips button p { font-size: 15px !important; font-weight: 800 !important; }
.st-key-chat_chips button::before { width:33px !important; height:33px !important; flex-basis:33px !important; border-radius:50% !important; background:#fff0f2 !important; }

/* The reference's three-column product cards, real API images and prices. */
.st-key-chat_panel .cards {
  direction:rtl !important; display:grid !important; grid-template-columns: repeat(3,minmax(0,1fr)) !important;
  gap: 8px !important; padding: 6px 0 9px !important; margin:9px 0 14px !important;
  overflow-x: visible !important; scroll-snap-type:none !important;
}
.st-key-chat_panel .card {
  min-width: 0 !important; width: auto !important; position: relative !important;
  border: 1px solid #e2e4e9 !important; border-radius: 16px !important;
  padding: 8px !important; background: #fff !important; overflow: hidden !important;
  box-shadow: 0 2px 8px rgba(18,20,24,.035) !important;
  transition: transform .2s ease,box-shadow .2s ease,border-color .2s ease !important;
}
.st-key-chat_panel .card:hover { transform: translateY(-2px) !important; border-color:#e2b8bd !important; box-shadow:0 8px 20px rgba(20,20,20,.08) !important; }
.st-key-chat_panel .card .cl {
  display: flex !important; flex-direction: column !important; gap: 0 !important;
  width: 100% !important; text-decoration: none !important; color: #0c0c0e !important;
  cursor: pointer !important; min-width:0 !important; height:100% !important;
}
.st-key-chat_panel .card .cl-unavailable { cursor: not-allowed !important; opacity:.7 !important; }
.st-key-chat_panel .card .cimage {
  display: flex !important; justify-content:center !important; align-items:center !important;
  width: 100% !important; height: 114px !important; padding: 3px !important;
  border-radius: 11px !important; background: #fbfbfc !important; overflow: hidden !important;
}
.st-key-chat_panel .card .ci {
  display: block !important; width: 100% !important; height: 100% !important;
  object-fit: contain !important; margin: 0 !important;
}
.st-key-chat_panel .card .ci-empty { display:grid !important; place-items:center !important; font-weight:900 !important; color:#9699a0 !important; font-size:19px !important; }
.st-key-chat_panel .card .cd {
  position:absolute !important; z-index: 2 !important; top: 7px !important; left: 7px !important;
  display:inline-block !important; background: #e50016 !important; color:#fff !important;
  border-radius:6px !important; font-size:11px !important; padding: 3px 5px !important; line-height:1.3 !important;
}
.st-key-chat_panel .card .tix-fav {
  position: absolute !important; z-index: 3 !important; top:5px !important; right:6px !important;
  display:flex !important; align-items:center !important; justify-content:center !important;
  border:0 !important; color:#e50016 !important; background:rgba(255,255,255,.9) !important;
  border-radius:50% !important; cursor:pointer !important; font-size:23px !important; line-height: 1 !important;
  width: 25px !important; height: 25px !important; padding:0 !important;
}
.st-key-chat_panel .card .tix-fav[aria-pressed="true"] { color:#e50016 !important; }
.st-key-chat_panel .card .ct {
  display:-webkit-box !important; -webkit-box-orient:vertical !important; -webkit-line-clamp: 3 !important;
  line-clamp:3 !important; overflow:hidden !important; min-height:49px !important;
  font-size: 12px !important; font-weight:800 !important; line-height:1.4 !important;
  text-align:center !important; padding:6px 0 0 !important; direction:rtl !important;
}
.st-key-chat_panel .card .cb { font-size:10px !important; text-align:center !important; color:#777 !important; line-height:1.1 !important; }
.st-key-chat_panel .card .cp {
  display: flex !important; flex-direction:column !important; align-items:center !important;
  text-align:center !important; justify-content:center !important; gap:2px !important;
  padding: 4px 0 7px !important; margin-top:auto !important;
  direction:ltr !important; font-size:13px !important; font-weight:800 !important; color:#e50016 !important;
}
.st-key-chat_panel .card .cs { font-size: 10px !important; color:#93959a !important; text-decoration:line-through !important; font-weight:500 !important; }
.st-key-chat_panel .card .cbuy {
  display: flex !important; justify-content:center !important; align-items:center !important;
  gap: 6px !important; width: 100% !important; min-height: 32px !important;
  border-radius: 8px !important; padding: 5px 3px !important;
  background: #121214 !important; color:#fff !important;
  text-align:center !important; font-size:11px !important; font-weight:800 !important; line-height:1.3 !important;
}
.st-key-chat_panel .card:hover .cbuy { background:#e50016 !important; }
.st-key-chat_panel .card .cv { display:block !important; font-size:10px !important; text-align:center !important; color:#e50016 !important; text-decoration:underline !important; padding:4px 0 0 !important; }

/* Composer / trial ribbon stays pinned underneath transcript. */
.st-key-chat_composer { border-top:1px solid #f0f1f4 !important; padding: 10px 13px 13px !important; }
.st-key-chat_composer [data-testid="stChatInput"] { border-radius:16px !important; border:1.5px solid #d9dce2 !important; min-height:50px !important; }
.st-key-chat_composer [data-testid="stChatInput"] button {
  background:#ef0019 !important; border-radius:12px !important;
  height:39px !important; width:39px !important; min-height:39px !important;
}
.st-key-chat_composer [data-testid="stChatInput"] button:hover { background:#b70015 !important; }
.st-key-chat_composer .tix-trial-footer {
  display: flex !important; align-items:center !important; justify-content:space-between !important;
  gap:7px !important; margin:10px 4px 0 !important;
  flex-wrap:nowrap !important; color:#666a75 !important; font-size: 10px !important;
}
.st-key-chat_composer .tix-trial-footer .tix-trial-brand { order: 0 !important; font-size:15px !important; font-weight:900 !important; color:#93959c !important; }
.st-key-chat_composer .tix-trial-footer .tix-trial-caption { order:1 !important; flex:1 1 auto !important; text-align:right !important; color:#24262c !important; }
.st-key-chat_composer .tix-trial-footer .tix-trial-progress {
  order: 2 !important; width:77px !important; height:8px !important; flex:0 0 77px !important;
  background:#e3e5ea !important; overflow:hidden !important; border-radius:99px !important;
}
.st-key-chat_composer .tix-trial-footer .tix-trial-progress i {
  display:block !important; height:100% !important; background:#ef0019 !important; border-radius:inherit !important;
  transition:width .23s ease !important;
}
.st-key-chat_composer .tix-trial-footer.tix-trial-ended .tix-trial-caption { color:#ce0016 !important; font-weight:800 !important; }
.st-key-chat_panel .card .cl[href]::after { content: ""; position: absolute; inset: 0; }
.st-key-chat_panel .card .cv { position: relative; z-index: 2; }
.st-key-chat_panel .card .cl-unavailable .cbuy { background: #64666c !important; }
.st-key-chat_panel .card .ct { unicode-bidi: plaintext; overflow-wrap: anywhere; }
.st-key-chat_panel .bubble { unicode-bidi: plaintext; }
/* Accessibility and mobile. */
.st-key-chat_panel button:focus-visible, .st-key-chat_panel a:focus-visible { outline:3px solid #e50016 !important; outline-offset:2px !important; }
@media (max-width: 560px) {
  .st-key-chat_panel {
    width:calc(100vw - 16px) !important; max-width:none !important;
    height: calc(var(--tix-view-height, 100dvh) - 16px) !important;
    top:calc(var(--tix-view-top, 0px) + 8px) !important; right:8px !important;
    border-radius:18px !important;
  }
  body.tix-full .st-key-chat_panel { width:calc(100vw - 16px) !important; height:calc(var(--tix-view-height, 100dvh) - 16px) !important; top:calc(var(--tix-view-top, 0px) + 8px) !important; right:8px !important; }
  .st-key-chat_welcome .tix-welcome { min-height:175px !important; padding:8px !important; }
  .st-key-chat_welcome .w1 { font-size:21px !important; }
  .st-key-chat_welcome .w2 { font-size:15px !important; }
  .st-key-chat_welcome .w3 { font-size:11px !important; }
  .st-key-chat_panel .card .cimage { height:96px !important; }
  .st-key-chat_panel .card .ct { font-size:11px !important; }
}
@media (max-width: 420px) {
  .st-key-chat_panel .cards { grid-template-columns:repeat(2,minmax(0,1fr)) !important; }
  .st-key-chat_welcome .tix-welcome-art { flex-basis:39% !important; }
}
@media (prefers-reduced-motion:reduce) {
  .st-key-chat_panel .card, .st-key-chat_panel, .st-key-chat_panel button { transition:none !important; animation:none !important; }
}
</style>
"""

'use strict';

const TOKEN = document.querySelector('meta[name=token]').content;
const SESSION = document.querySelector('meta[name=session]')?.content || '';
const JOB_ID = document.querySelector('meta[name=job-id]').content;
const HOSTED_SESSION_KEY = 'autodrum_hosted_session';
if (SESSION && TOKEN) {
  const payload = JSON.stringify({ sid: SESSION, token: TOKEN });
  for (const st of [
    typeof sessionStorage !== 'undefined' ? sessionStorage : null,
    typeof localStorage !== 'undefined' ? localStorage : null,
  ]) {
    if (!st) continue;
    try {
      st.setItem(HOSTED_SESSION_KEY, payload);
    } catch {
      /* ignore storage errors */
    }
  }
  try {
    if (typeof sessionStorage !== 'undefined' && window.location?.pathname) {
      sessionStorage.removeItem(`autodrum_revise_retry:${window.location.pathname}`);
    }
  } catch {
    /* ignore storage errors */
  }
}
try {
  if (
    typeof window !== 'undefined'
    && typeof URLSearchParams === 'function'
    && window.history?.replaceState
    && window.location?.search
  ) {
    const params = new URLSearchParams(window.location.search);
    if (params.has('sid')) {
      params.delete('sid');
      const qs = params.toString();
      const nextUrl = `${window.location.pathname || ''}${qs ? `?${qs}` : ''}${window.location.hash || ''}`;
      window.history.replaceState(null, '', nextUrl);
    }
  }
} catch {
  // Ignore History API errors in constrained environments.
}

function withSessionQuery(url) {
  if (!SESSION || !url) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}sid=${encodeURIComponent(SESSION)}`;
}
const SVG_NS = 'http://www.w3.org/2000/svg';
const ON_MAC = /Mac/.test(navigator.platform);
const MOD_KEY = ON_MAC ? '⌘' : 'Ctrl';
const ALT_KEY = ON_MAC ? '⌥' : 'Alt';
const PAGE_BASE_W = 840;
const DEFAULT_BARS_PER_ROW = 4;
const FORMATS = {
  musicxml: 'MusicXML', mid: 'MIDI', pdf: 'PDF', png: 'PNG', mscz: 'MuseScore', json: 'JSON', mp4: 'MP4',
};

const TEXT = {
  zh: {
    brand: 'AutoDrum',
    play: '播放',
    pause: '暂停',
    mix: '原曲',
    drums: '纯鼓轨',
    overview: '全览',
    follow: '跟随',
    followTipOn: '自动跟随已开启（点击关闭）',
    followTipOff: '播放时自动跟随乐谱（点击开启）',
    followTipPaused: '手动滚动已暂缓跟随（点击回到当前位置）',
    undo: '撤销',
    redo: '重做',
    resetBreaks: '恢复自动换行',
    guideBtn: '操作说明',
    guideTip: '查看修订操作说明与快捷键 (?)',
    guideTitle: '操作说明',
    guideSections: [
      {
        title: '听音与跟谱',
        items: [
          { keys: ['Space'], desc: '播放或暂停；顶部可切换「原曲 / 纯鼓轨」及 0.5× / 0.75× / 1× 倍速' },
          { keys: ['双击谱面'], desc: '从该拍直接起播；播放时「跟随」自动高亮并滚动，点「全览」查看整曲排版' },
        ],
      },
      {
        title: '修改音符与快捷键',
        items: [
          { keys: ['单击'], desc: '选中拍位；顶部可切换 16分 / 32分 / 三连 / 六连 细分网格' },
          { keys: ['框选', 'Shift + 单击', 'Shift + ← / →'], desc: '多选或连选音符，批量增删鼓件、加装饰音或清空' },
          { keys: ['← / →', ', / .'], desc: '按当前细分网格左右步进' },
          { keys: [`${MOD_KEY} + ← / →`], desc: '在已有音符间快速跳转' },
          { keys: [`${ALT_KEY} + ← / →`], desc: '将选中的单个或多个音符按网格整体平移修正拍位' },
          { keys: ['1–9', '0'], desc: '快速切换顶部对应鼓件（1 吊镲 ～ 9 落地嗵，0 底鼓）' },
          { keys: ['F'], desc: '开关装饰音（Flam）' },
          { keys: ['Delete'], desc: '清空当前拍位或选中音符' },
          { keys: [`${MOD_KEY} + Z`, `${MOD_KEY} + Shift + Z`], desc: '撤销 / 重做（修改后自动重排）' },
          { keys: ['?'], desc: '打开 / 关闭操作说明' },
          { keys: ['Esc'], desc: '取消多选或关闭弹窗' },
        ],
      },
      {
        title: '标题与排版',
        items: [
          { keys: ['标题与署名'], desc: '点击首页顶部的虚线框可直接修改' },
          { keys: ['每行小节数'], desc: '点击每行右侧虚线数字框修改；Enter 仅改本行并保留后续断行，Shift + Enter 将后续行按每行 4 小节重排，或点「恢复自动换行」还原' },
        ],
      },
    ],
    exportBtn: '导出',
    diffModified: (n) => `改 ${n}`,
    diffAdded: (n) => `增 ${n}`,
    diffDeleted: (n) => `删 ${n}`,
    layoutChanged: '已调换行',
    metaChanged: '已改标题/署名',
    titlePlaceholder: '输入标题',
    bylinePlaceholder: '添加署名',
    titleAria: '乐谱标题',
    bylineAria: '乐谱署名',
    noChanges: '未修改',
    saving: '正在重排并保存…',
    saved: '已同步乐谱',
    invalidResponse: '服务器返回内容异常，保存结果未能确认',
    saveInvalidResponse: '未能确认保存结果，修改仍在本地保留，请重试',
    retrySave: '立即重试',
    saveFailedRetrying: (msg, sec) => `${msg}（${sec} 秒后自动重试）`,
    barChoice: (barNum) => `第 ${barNum} 小节`,
    multiChoice: (n) => `已选 ${n} 处`,
    flamShort: '装饰音',
    flamTip: 'Flam 装饰音 (快捷键 F)',
    clearShort: '清空',
    clearTip: '清空当前拍 (Delete)',
    drumStripAria: '当前时刻鼓件面板',
    drumKeyTip: (name, key) => `${name} (快捷键 ${key})`,
    slotNavTip: `单击选格，Shift+单击多选，拖动画框或 Shift+←/→ 连选，双击起播，←/→ 或 ,/. 步进，${MOD_KEY}+←/→ 跳音符，${ALT_KEY}+←/→ 平移`,
    multiNavTip: `已多选/连选击打：仅高亮共有鼓件；${ALT_KEY}+←/→ 平移，Shift+单击可增减选中，可清空、加装饰音或批量增删鼓件，Esc 取消`,
    reveal: ON_MAC ? '在访达中显示' : '打开所在文件夹',
    revealUnsupportedCopied: (p) => `当前环境无法自动弹出文件夹，已复制路径：${p}`,
    revealUnsupported: (p) => `当前环境无法自动弹出文件夹，请手动打开：${p}`,
    modalTitle: '导出结果',
    modalSaveTo: '保存到',
    modalPurposes: '乐谱用途',
    purposeRead: '看谱',
    purposeEdit: '改谱',
    purposeDaw: '编曲',
    purposeDev: '开发',
    modalVideoSection: '动态鼓谱视频',
    videoFullLabel: '全谱面动态鼓谱',
    videoFullHint: 'MP4',
    videoStripLabel: '视频 + 单行鼓谱',
    videoStripHintLocal: 'MP4',
    videoStripHintFetch: 'MP4 · 导出时自动获取原视频',
    videoStripHintUnavailable: '需上传视频文件',
    videoTrackLabel: '音轨',
    videoResLabel: '清晰度',
    modalVideoQueued: '视频任务排队中…',
    modalVideoFetching: '正在下载原视频…',
    modalVideoEngraving: '正在渲染高清谱面…',
    modalVideoRendering: (label, pct) => `正在生成${label} ${pct}%…`,
    modalVideoFinalizing: '正在封装 MP4…',
    modalVideoDownload: '下载 MP4',
    modalContribOpt: '同时上传贡献包以改进 AutoDrum（需联网）',
    modalPrivacy: '仅上传纯鼓轨与修订后的鼓谱数据至 AutoDrum 私有存储，用于改进 AutoDrum，绝不公开分发原曲或个人数据。',
    modalAllVerified: '我确定所有小节均修订无误',
    modalUserLabel: '署名',
    modalUserHint: '可选，昵称或 GitHub 账号，核验采纳后将列入致谢名单',
    modalExport: '开始导出',
    modalExportingScore: '正在生成乐谱…',
    modalPackingContrib: '正在打包贡献包…',
    modalExportingContrib: '正在上传贡献包…',
    modalExportingContribProgress: (sent, total, finalizing) => {
      const pair = formatUploadProgress(sent, total);
      return finalizing
        ? `正在上传贡献包 ${pair}（等待确认…）`
        : `正在上传贡献包 ${pair}…`;
    },
    modalNothingSelected: '请至少选择一种乐谱用途、动态鼓谱视频，或勾选上传贡献包',
    modalDone: '导出完成',
    modalScoreLabel: '乐谱',
    modalContribLabel: '贡献包',
    modalContribDone: (id) => `已上传，感谢贡献（编号 ${String(id || '').slice(0, 8)}）`,
    subdivLabels: { 16: '16分', 32: '32分', 12: '三连', 24: '六连' },
    subdivTips: {
      16: '细分网格：16分音符（每拍4等分）',
      32: '细分网格：32分音符（每拍8等分）',
      12: '细分网格：三连音（每拍3等分）',
      24: '细分网格：六连音 / 16分三连音（每拍6等分）',
    },
    themeLightTip: '切换到浅色模式',
    themeDarkTip: '切换到深色模式',
    reload: '页面已过期，请刷新',
    modalDownload: '下载结果',
    modalDownloadZip: '打包下载全部 (.zip)',
    loadingScore: '正在加载乐谱…',
  },
  en: {
    brand: 'AutoDrum',
    play: 'Play',
    pause: 'Pause',
    mix: 'Full mix',
    drums: 'Drums',
    overview: 'Overview',
    follow: 'Follow',
    followTipOn: 'Auto-follow on (click to turn off)',
    followTipOff: 'Auto-scroll score during playback (click to enable)',
    followTipPaused: 'Follow paused after scrolling (click to jump back)',
    undo: 'Undo',
    redo: 'Redo',
    resetBreaks: 'Auto breaks',
    guideBtn: 'Guide',
    guideTip: 'Score revision & shortcut guide (?)',
    guideTitle: 'Editing Guide',
    guideSections: [
      {
        title: 'Playback & Navigation',
        items: [
          { keys: ['Space'], desc: 'Play or pause; switch between Full mix / Drums and 0.5× / 0.75× / 1× speed above' },
          { keys: ['Double-click'], desc: 'Start playing from any beat on the score; Follow scrolls during playback and Overview inspects the full page layout' },
        ],
      },
      {
        title: 'Note Editing & Shortcuts',
        items: [
          { keys: ['Click'], desc: 'Select a beat; switch 16th / 32nd / Triplet / Sextuplet grid precision above' },
          { keys: ['Drag box', 'Shift + Click', 'Shift + ← / →'], desc: 'Multi-select or range-select hits to batch-edit drums, flam, or clear' },
          { keys: ['← / →', ', / .'], desc: 'Step left or right by the active subdivision grid' },
          { keys: [`${MOD_KEY} + ← / →`], desc: 'Jump between existing hits' },
          { keys: [`${ALT_KEY} + ← / →`], desc: 'Nudge selected hit(s) along the grid to fix timing alignment' },
          { keys: ['1–9', '0'], desc: 'Toggle corresponding drum in the top strip (1 Crash – 9 Floor Tom, 0 Kick)' },
          { keys: ['F'], desc: 'Toggle Flam grace note' },
          { keys: ['Delete'], desc: 'Clear current beat or selected hits' },
          { keys: [`${MOD_KEY} + Z`, `${MOD_KEY} + Shift + Z`], desc: 'Undo / Redo (auto re-engraves on edit)' },
          { keys: ['?'], desc: 'Open or close this editing guide' },
          { keys: ['Esc'], desc: 'Clear multi-selection or close dialog' },
        ],
      },
      {
        title: 'Header & Layout',
        items: [
          { keys: ['Title & byline'], desc: 'Click the dashed boxes at the top of page 1 to edit' },
          { keys: ['Bars per line'], desc: 'Edit the dashed number box on the right of any line: Enter updates that line only, Shift + Enter reflows following lines to 4 bars/line, or click Auto breaks to reset' },
        ],
      },
    ],
    exportBtn: 'Export',
    diffModified: (n) => `${n} edited`,
    diffAdded: (n) => `+${n}`,
    diffDeleted: (n) => `-${n}`,
    layoutChanged: 'custom breaks',
    metaChanged: 'header edited',
    titlePlaceholder: 'Score title',
    bylinePlaceholder: 'Add byline',
    titleAria: 'Score title',
    bylineAria: 'Score byline',
    noChanges: 'Unchanged',
    saving: 'Rendering MuseScore…',
    saved: 'Synced',
    invalidResponse: 'Server returned an invalid response; save could not be confirmed',
    saveInvalidResponse: 'Save could not be confirmed; your edits are kept locally—please retry',
    retrySave: 'Retry now',
    saveFailedRetrying: (msg, sec) => `${msg} (retrying in ${sec}s)`,
    barChoice: (barNum) => `Bar ${barNum}`,
    multiChoice: (n) => `${n} hits`,
    flamShort: 'Flam',
    flamTip: 'Flam grace note (F)',
    clearShort: 'Clear',
    clearTip: 'Clear beat (Delete)',
    drumStripAria: 'Current beat drum inspector',
    drumKeyTip: (name, key) => `${name} (key ${key})`,
    slotNavTip: `Click to select, Shift+click multi-select, drag or Shift+←/→ range-select, double-click play, ←/→ or ,/. step, ${MOD_KEY}+←/→ jump, ${ALT_KEY}+←/→ nudge`,
    multiNavTip: `Multiple hits selected: shared drums highlight; Shift+click toggle, ${ALT_KEY}+←/→ nudge, batch clear/flam/edit drums, Esc to cancel`,
    reveal: ON_MAC ? 'Show in Finder' : 'Show in folder',
    revealUnsupportedCopied: (p) => `Cannot open folder here; copied path: ${p}`,
    revealUnsupported: (p) => `Cannot open folder here; open manually: ${p}`,
    modalTitle: 'Export',
    modalSaveTo: 'Save to',
    modalPurposes: 'Score outputs',
    purposeRead: 'Reading',
    purposeEdit: 'Editing',
    purposeDaw: 'Arranging',
    purposeDev: 'Development',
    modalVideoSection: 'Dynamic score video',
    videoFullLabel: 'Full-score video',
    videoFullHint: 'MP4',
    videoStripLabel: 'Video + single-line score',
    videoStripHintLocal: 'MP4',
    videoStripHintFetch: 'MP4 · fetches source video',
    videoStripHintUnavailable: 'Requires video input',
    videoTrackLabel: 'Audio',
    videoResLabel: 'Quality',
    modalVideoQueued: 'Waiting for video encoder…',
    modalVideoFetching: 'Downloading source video…',
    modalVideoEngraving: 'Rendering high-res score…',
    modalVideoRendering: (label, pct) => `Rendering ${label} ${pct}%…`,
    modalVideoFinalizing: 'Finalizing MP4…',
    modalVideoDownload: 'Download MP4',
    modalContribOpt: 'Also upload contribution to improve AutoDrum (online)',
    modalPrivacy: 'Uploads isolated drum audio and revised notation data to AutoDrum private storage for improving AutoDrum only; never redistributed.',
    modalAllVerified: 'I confirm all bars have been reviewed and corrected',
    modalUserLabel: 'Attribution',
    modalUserHint: 'Optional name or GitHub handle; credited if adopted',
    modalExport: 'Export',
    modalExportingScore: 'Generating score…',
    modalPackingContrib: 'Packing contribution…',
    modalExportingContrib: 'Uploading contribution…',
    modalExportingContribProgress: (sent, total, finalizing) => {
      const pair = formatUploadProgress(sent, total);
      return finalizing
        ? `Uploading contribution ${pair} (confirming…)`
        : `Uploading contribution ${pair}…`;
    },
    modalNothingSelected: 'Choose at least one score output, dynamic video, or contribution upload',
    modalDone: 'Exported',
    modalScoreLabel: 'Score',
    modalContribLabel: 'Contrib',
    modalContribDone: (id) => `Uploaded, thank you (#${String(id || '').slice(0, 8)})`,
    subdivLabels: { 16: '16th', 32: '32nd', 12: 'Trip', 24: 'Sext' },
    subdivTips: {
      16: 'Subdivision grid: 16th notes (4 per beat)',
      32: 'Subdivision grid: 32nd notes (8 per beat)',
      12: 'Subdivision grid: triplets (3 per beat)',
      24: 'Subdivision grid: sextuplets / 16th triplets (6 per beat)',
    },
    themeLightTip: 'Switch to light mode',
    themeDarkTip: 'Switch to dark mode',
    reload: 'Session expired; reload the page',
    modalDownload: 'Download',
    modalDownloadZip: 'Download all (.zip)',
    loadingScore: 'Loading score…',
  },
};

const SUBDIV_STEP_TICKS = { 16: 120, 32: 60, 12: 160, 24: 80 };

const $ = (id) => document.getElementById(id);
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* noop */ } },
};

let lang = store.get('lang') || (navigator.language.startsWith('zh') ? 'zh' : 'en');
const themeQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
let themePref = store.get('theme');
const t = (key, ...args) => {
  const val = TEXT[lang][key];
  return typeof val === 'function' ? val(...args) : val;
};

let rev = null;
let kitById = {};
let kitOrder = {};
let mutexMap = {};
let activeTrack = 'mix';
let videoAudioTrack = 'mix';
let videoResolution = '1080p';
let playbackRate = 1;
let zoom = 1;
let userAdjustedZoom = false;
let autoFollow = store.get('autoFollow') !== '0';
let followPausedByScroll = false;
let lastFollowedSystemKey = null;
let lastHScrollAt = 0;
const savedSubdiv = Number(store.get('subdiv'));
let activeSubdiv = SUBDIV_STEP_TICKS[savedSubdiv] ? savedSubdiv : 16;
let selected = null;
let selectedOnsets = [];
let selectionAnchor = null;
let selectionFocus = null;
let marqueeDrag = null;
let suppressNextClick = false;
let coreKitIds = [];
let drumBtnById = new Map();
let playRafId = null;
let pendingSeekSec = null;
let lastLiveSlot = null;
let skipPauseSnap = false;
let undoStack = [];
let redoStack = [];
let saveTimer = null;
let saveRetryTimer = null;
let saveRetryAttempts = 0;
const SAVE_RETRY_DELAYS_MS = [2000, 5000, 10000, 20000];
let syncRunning = false;
let syncPromise = null;
let renderedBarsSnapshot = null;
let draftDirty = false;
let renderSeq = 0;
let nextHumanSeq = 1;
let pageModels = [];
let measureByBar = [];
let activePlayhead = { pageNum: -1, line: null };
let batchState = null;

function megabytes(bytes) {
  return bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

function formatUploadProgress(sentBytes, totalBytes) {
  const total = Math.max(0, Number(totalBytes) || 0);
  const sent = Math.min(total || Number.MAX_SAFE_INTEGER, Math.max(0, Number(sentBytes) || 0));
  if (total >= 1e6) {
    return `${(sent / 1e6).toFixed(1)} MB / ${(total / 1e6).toFixed(1)} MB`;
  }
  const totalKb = Math.max(1, Math.round(total / 1e3));
  const sentKb = Math.min(totalKb, Math.max(0, Math.round(sent / 1e3)));
  return `${sentKb} KB / ${totalKb} KB`;
}

function clock(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function formatUserError(errOrMsg, opts = {}) {
  const formatter = globalThis.AutoDrumErrors?.formatError
    || (typeof window !== 'undefined' ? window.AutoDrumErrors?.formatError : null);
  if (typeof formatter === 'function') {
    return formatter(errOrMsg, { lang, ...opts });
  }
  if (errOrMsg instanceof Error) return errOrMsg.message || String(errOrMsg);
  return String(errOrMsg || '');
}

async function api(method, path, body, headers = {}, opts = {}) {
  const auth = { 'X-Token': TOKEN };
  if (SESSION) auth['X-Session'] = SESSION;
  const context = opts.context || '';
  let res;
  try {
    res = await fetch(path, { method, headers: { ...auth, ...headers }, body });
  } catch (err) {
    throw new Error(formatUserError(err, { context }));
  }
  let data = {};
  let jsonOk = true;
  try {
    data = await res.json();
  } catch {
    data = {};
    jsonOk = false;
  }
  if (res.status === 403) {
    const err = new Error(formatUserError(data?.error || t('reload'), { status: res.status, context }));
    err.status = res.status;
    throw err;
  }
  if (!res.ok) {
    const err = new Error(formatUserError(data?.error || res.statusText || `HTTP ${res.status}`, {
      status: res.status,
      context,
    }));
    err.status = res.status;
    throw err;
  }
  if (!jsonOk || !data || typeof data !== 'object' || Array.isArray(data)) {
    const err = new Error(formatUserError(t('invalidResponse'), { status: res.status, context }));
    err.status = res.status;
    throw err;
  }
  return data;
}

async function apiStream(method, path, body, headers = {}, opts = {}) {
  const auth = { 'X-Token': TOKEN };
  if (SESSION) auth['X-Session'] = SESSION;
  const context = opts.context || '';
  const onEvent = typeof opts.onEvent === 'function' ? opts.onEvent : null;
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: { Accept: 'text/event-stream, application/json', ...auth, ...headers },
      body,
    });
  } catch (err) {
    throw new Error(formatUserError(err, { context }));
  }

  const contentType = String(res.headers?.get?.('content-type') || '').toLowerCase();
  if (!res.ok || !contentType.includes('text/event-stream') || !res.body || typeof res.body.getReader !== 'function') {
    const data = await res.json().catch(() => ({}));
    if (res.status === 403) {
      throw new Error(formatUserError(data.error || t('reload'), { status: res.status, context }));
    }
    if (!res.ok) {
      throw new Error(formatUserError(data.error || res.statusText || `HTTP ${res.status}`, {
        status: res.status,
        context,
      }));
    }
    return data;
  }

  const reader = res.body.getReader();
  const decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder('utf-8') : null;
  let buffer = '';
  let finalResult = null;
  let hasDone = false;

  const processFrame = (frameText) => {
    const dataLines = [];
    for (const rawLine of frameText.split(/\r?\n/)) {
      if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    let payload;
    try {
      payload = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }
    if (!payload || typeof payload !== 'object') return;
    if (payload.type === 'error') {
      throw new Error(formatUserError(payload.error || 'request failed', {
        status: payload.status || 502,
        context,
      }));
    }
    if (payload.type === 'done') {
      hasDone = true;
      finalResult = payload.result || {};
      return;
    }
    if (onEvent) onEvent(payload);
  };

  while (true) {
    let chunk;
    try {
      chunk = await reader.read();
    } catch (err) {
      throw new Error(formatUserError(err, { context }));
    }
    if (chunk.done) break;
    buffer += decoder ? decoder.decode(chunk.value, { stream: true }) : String(chunk.value || '');
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() || '';
    for (const frame of frames) {
      if (frame.trim()) processFrame(frame);
    }
  }
  if (decoder) buffer += decoder.decode();
  if (buffer.trim()) {
    for (const frame of buffer.split(/\r?\n\r?\n/)) {
      if (frame.trim()) processFrame(frame);
    }
  }
  if (!hasDone) {
    throw new Error(formatUserError('', { status: 502, context }));
  }
  return finalResult;
}

async function copyText(text) {
  if (!text) return false;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to execCommand when clipboard permission is unavailable.
    }
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.setAttribute('readonly', '');
  area.style.position = 'fixed';
  area.style.left = '-9999px';
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand('copy');
  } catch {
    copied = false;
  } finally {
    area.remove();
  }
  return copied;
}

async function revealPathInHost(targetPath, onMessage) {
  try {
    const res = await api(
      'POST',
      '/api/reveal',
      JSON.stringify({ path: targetPath }),
      { 'Content-Type': 'application/json' },
      { context: 'reveal' },
    );
    if (res && res.status === 'unsupported') {
      const target = res.path || targetPath;
      const copied = await copyText(target);
      onMessage(copied ? t('revealUnsupportedCopied', target) : t('revealUnsupported', target), !copied);
    }
  } catch (err) {
    onMessage(formatUserError(err, { context: 'reveal' }), true);
  }
}

function setNotice(text, { isError = false, revealPath = null, actionLabel = null, onAction = null } = {}) {
  const box = $('notice');
  const txt = $('notice-text');
  const btn = $('notice-reveal');
  const displayText = text ? (isError ? formatUserError(text) : text) : '';
  txt.textContent = displayText;
  box.classList.toggle('error', isError);
  box.hidden = !displayText;
  if (revealPath) {
    btn.hidden = false;
    btn.textContent = t('reveal');
    btn.onclick = () => revealPathInHost(revealPath, (msg, err) => {
      setNotice(msg, { isError: err, revealPath });
    });
  } else if (actionLabel && typeof onAction === 'function') {
    btn.hidden = false;
    btn.textContent = actionLabel;
    btn.onclick = onAction;
  } else {
    btn.hidden = true;
    btn.onclick = null;
  }
}

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined && v !== false) node.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function activeAudio() {
  return activeTrack === 'drums' ? $('audio-drums') : $('audio-mix');
}

function isPlaying() {
  const a = activeAudio();
  return Boolean(a && a.src && !a.paused && !a.ended);
}

function slotToSeconds(barIndex, barTick) {
  const bar = rev?.bars?.[barIndex];
  if (!bar) return 0;
  const s0 = bar.start_seconds;
  const s1 = bar.end_seconds;
  if (s0 === null || s0 === undefined || s1 === null || s1 === undefined) return 0;
  const dur = Math.max(1, bar.duration_ticks || 1920);
  return s0 + Math.max(0, Math.min(1, barTick / dur)) * (s1 - s0);
}

function configureAudioElement(audio) {
  audio.playbackRate = playbackRate;
  if ('preservesPitch' in audio) audio.preservesPitch = true;
  if ('mozPreservesPitch' in audio) audio.mozPreservesPitch = true;
  if ('webkitPreservesPitch' in audio) audio.webkitPreservesPitch = true;
}

function updatePlayUi() {
  const audio = activeAudio();
  const playing = !audio.paused && !audio.ended;
  $('play-btn').textContent = playing ? t('pause') : t('play');
  const dur = rev ? rev.duration_seconds : audio.duration || 0;
  const cur = pendingSeekSec !== null ? pendingSeekSec : audio.currentTime;
  $('time-readout').textContent = `${clock(cur)} / ${clock(dur)}`;
}

function seekAudioOnly(secondsTarget) {
  const audio = activeAudio();
  if (!audio?.src) return;
  const maxT = Math.max(0, (rev?.duration_seconds || audio.duration || 0) - 0.05);
  const clamped = Math.max(0, Math.min(secondsTarget, maxT));
  pendingSeekSec = clamped;
  if (audio.readyState >= 1) {
    audio.currentTime = clamped;
    pendingSeekSec = null;
  }
  updatePlayUi();
}

function findBarAtTime(tCur) {
  if (!rev?.bars?.length) return { barIndex: 0, barFrac: 0 };
  for (let i = 0; i < rev.bars.length; i += 1) {
    const b = rev.bars[i];
    const s0 = b.start_seconds ?? 0;
    const s1 = b.end_seconds ?? s0 + 0.5;
    if (tCur <= s1 || i === rev.bars.length - 1) {
      const barFrac = s1 > s0 ? Math.max(0, Math.min(1, (tCur - s0) / (s1 - s0))) : 0;
      return { barIndex: i, barFrac };
    }
  }
  return { barIndex: 0, barFrac: 0 };
}

function resolveLiveSlot(tCur) {
  if (!rev?.bars?.length) return null;
  const { barIndex, barFrac } = findBarAtTime(tCur);
  const bar = rev.bars[barIndex];
  const multirestFor = (idx) => {
    const m = measureByBar[idx];
    return m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null;
  };
  if (lastLiveSlot && (tCur - lastLiveSlot.evTime) <= 0.15 * playbackRate && (tCur - lastLiveSlot.evTime) >= -0.02) {
    if (lastLiveSlot.barIndex === barIndex || lastLiveSlot.barIndex === barIndex - 1) {
      return {
        barIndex: lastLiveSlot.barIndex,
        bar_tick: lastLiveSlot.bar_tick,
        multirest: multirestFor(lastLiveSlot.barIndex),
      };
    }
  }
  const dur = Math.max(1, bar?.duration_ticks || 1920);
  const stepTk = SUBDIV_STEP_TICKS[activeSubdiv] || 120;
  const tickFloat = barFrac * dur;
  let chosenTick = null;
  let bestDiff = Infinity;
  for (const ev of bar.events || []) {
    const diff = Math.abs(ev.bar_tick - tickFloat);
    if (diff <= stepTk * 0.55 && diff < bestDiff) {
      bestDiff = diff;
      chosenTick = ev.bar_tick;
    }
  }
  if (chosenTick === null) {
    const maxSlot = Math.max(0, Math.floor((dur - 1) / stepTk));
    const slot = Math.max(0, Math.min(maxSlot, Math.round(tickFloat / stepTk)));
    chosenTick = slot * stepTk;
  }
  return { barIndex, bar_tick: chosenTick, multirest: multirestFor(barIndex) };
}

function clearLiveHighlights() {
  for (const btn of drumBtnById.values()) btn.classList.remove('is-live');
  $('drum-flam-btn')?.classList.remove('is-live');
}

function updateLiveMonitor() {
  if (!rev?.bars?.length) return;
  updatePlayUi();
  updatePlayhead({ follow: true });
  const tCur = activeAudio().currentTime || 0;
  const { barIndex } = findBarAtTime(tCur);
  const bar = rev.bars[barIndex];
  if (bar) {
    $('drum-slot-label').textContent = t('barChoice', bar.bar_number);
  }

  const preWin = 0.012 * playbackRate;
  const postWin = 0.105 * playbackRate;
  const liveLabels = new Set();
  let hasLiveFlam = false;
  let newestSlot = null;
  const candidateBars = [barIndex];
  if (barIndex > 0 && bar && (tCur - (bar.start_seconds ?? 0)) < 0.16 * playbackRate) {
    candidateBars.unshift(barIndex - 1);
  }
  for (const bIdx of candidateBars) {
    const bObj = rev.bars[bIdx];
    if (!bObj) continue;
    for (const ev of bObj.events || []) {
      const evTime = slotToSeconds(bIdx, ev.bar_tick);
      if (evTime >= tCur - postWin && evTime <= tCur + preWin) {
        for (const lbl of ev.labels || []) liveLabels.add(lbl);
        if (ev.flam) hasLiveFlam = true;
        if (!newestSlot || evTime >= newestSlot.evTime) {
          newestSlot = { barIndex: bIdx, bar_tick: ev.bar_tick, evTime };
        }
      }
    }
  }
  if (newestSlot) lastLiveSlot = newestSlot;

  for (const [id, btn] of drumBtnById.entries()) {
    btn.classList.remove('is-on');
    btn.classList.toggle('is-live', liveLabels.has(id));
  }
  $('drum-flam-btn').classList.toggle('is-live', hasLiveFlam);
  $('drum-flam-btn').classList.remove('is-on');
}

function startPlayLoop() {
  $('drum-strip')?.classList.add('is-playing');
  renderHudOverlays();
  if (playRafId !== null) return;
  const step = () => {
    if (!isPlaying()) {
      playRafId = null;
      return;
    }
    updateLiveMonitor();
    playRafId = requestAnimationFrame(step);
  };
  playRafId = requestAnimationFrame(step);
}

function stopPlayLoop() {
  if (playRafId !== null) {
    cancelAnimationFrame(playRafId);
    playRafId = null;
  }
  $('drum-strip')?.classList.remove('is-playing');
  clearLiveHighlights();
}

async function playAt(secondsTarget) {
  const audio = activeAudio();
  if (!audio.src) return;
  const maxT = Math.max(0, (rev?.duration_seconds || audio.duration || 0) - 0.05);
  const clamped = Math.max(0, Math.min(secondsTarget, maxT));
  pendingSeekSec = null;
  lastLiveSlot = null;
  skipPauseSnap = false;
  followPausedByScroll = false;
  lastFollowedSystemKey = null;
  renderFollowBtn();
  configureAudioElement(audio);
  if (audio.readyState >= 1) audio.currentTime = clamped;
  else {
    const needsLoad = audio.preload === 'none' || audio.networkState === 0 || audio.networkState === 3;
    if (audio.preload === 'none') audio.preload = 'auto';
    await new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        if (typeof audio.removeEventListener === 'function') {
          audio.removeEventListener('loadedmetadata', onMeta);
          audio.removeEventListener('error', onErr);
        }
        resolve();
      };
      const onMeta = () => {
        audio.currentTime = clamped;
        finish();
      };
      const onErr = () => finish();
      audio.addEventListener('loadedmetadata', onMeta, { once: true });
      audio.addEventListener('error', onErr, { once: true });
      if (needsLoad && typeof audio.load === 'function') audio.load();
    });
  }
  try {
    await audio.play();
  } catch { /* autoplay or decode still warming */ }
  startPlayLoop();
  updatePlayUi();
  updatePlayhead({ follow: true, forceFollow: true });
  renderHudOverlays();
  renderDrumStrip();
}

function togglePlay() {
  const audio = activeAudio();
  if (!audio.src) return;
  if (audio.paused) {
    configureAudioElement(audio);
    if (audio.preload === 'none') audio.preload = 'auto';
    if (pendingSeekSec !== null && audio.readyState >= 1) {
      audio.currentTime = pendingSeekSec;
      pendingSeekSec = null;
    }
    lastLiveSlot = null;
    skipPauseSnap = false;
    followPausedByScroll = false;
    lastFollowedSystemKey = null;
    renderFollowBtn();
    audio.play().catch(() => {});
  } else {
    audio.pause();
  }
  updatePlayUi();
}

function switchTrack(nextTrack) {
  if (nextTrack === activeTrack) return;
  if (nextTrack === 'mix' && !rev?.audio?.mix) return;
  if (nextTrack === 'drums' && !rev?.audio?.drums) return;
  const prev = activeAudio();
  const curTime = pendingSeekSec !== null ? pendingSeekSec : (prev.currentTime || 0);
  const wasPlaying = !prev.paused && !prev.ended;
  prev.pause();
  activeTrack = nextTrack;
  const next = activeAudio();
  configureAudioElement(next);
  if (next.readyState >= 1) {
    next.currentTime = curTime;
    pendingSeekSec = null;
  } else {
    pendingSeekSec = curTime;
    if (next.preload === 'none') {
      next.preload = wasPlaying ? 'auto' : 'metadata';
      if (!wasPlaying && typeof next.load === 'function') next.load();
    }
  }
  if (wasPlaying) next.play().catch(() => {});
  renderControls();
  updatePlayUi();
}

function setSpeed(rate) {
  playbackRate = rate;
  configureAudioElement($('audio-mix'));
  configureAudioElement($('audio-drums'));
  renderControls();
}

function viewerContentWidth() {
  const viewer = $('viewer');
  if (viewer && Number.isFinite(viewer.clientWidth) && viewer.clientWidth > 0) {
    const style = typeof window.getComputedStyle === 'function' ? window.getComputedStyle(viewer) : null;
    const padL = style ? (parseFloat(style.paddingLeft) || 0) : 0;
    const padR = style ? (parseFloat(style.paddingRight) || 0) : 0;
    const inner = viewer.clientWidth - padL - padR;
    if (inner > 0) return inner;
  }
  if (Number.isFinite(window.innerWidth) && window.innerWidth > 0) {
    return Math.max(0, window.innerWidth - 16);
  }
  return PAGE_BASE_W;
}

function defaultPageZoom() {
  const availW = viewerContentWidth();
  if (!availW || availW >= PAGE_BASE_W) return 1;
  return Math.max(0.25, Math.min(1, Math.floor((availW / PAGE_BASE_W) * 100) / 100));
}

function setZoom(nextZoom, { user = true } = {}) {
  zoom = Math.max(0.25, Math.min(1.8, Math.round(nextZoom * 100) / 100));
  if (user) userAdjustedZoom = true;
  lastFollowedSystemKey = null;
  document.documentElement.style.setProperty('--zoom', String(zoom));
  $('zoom-reset').textContent = `${Math.round(zoom * 100)}%`;
}

function resetZoomToDefault() {
  userAdjustedZoom = false;
  setZoom(defaultPageZoom(), { user: false });
  const viewer = $('viewer');
  if (viewer && Number.isFinite(viewer.scrollLeft)) viewer.scrollLeft = 0;
}

function fitOverviewZoom() {
  const count = Math.max(1, rev?.render?.layout?.pages?.length || pageModels.length || 1);
  const availW = viewerContentWidth();
  if (availW < PAGE_BASE_W) {
    resetZoomToDefault();
    return;
  }
  const perRow = Math.min(4, Math.max(2, count));
  const viewerW = Math.max(360, $('viewer').clientWidth - 64);
  const fit = Math.min(0.85, Math.max(0.32, (viewerW - (perRow - 1) * 18) / (perRow * PAGE_BASE_W)));
  setZoom(fit);
}

// Diff, Undo & MuseScore Render Sync -----------------------------------------------------------

function computeClientDiff() {
  if (!rev) return { modified: 0, added: 0, deleted: 0, layout_changed: false };
  const origMap = new Map();
  for (const bar of rev.original_bars) {
    for (const ev of bar.events) origMap.set(ev.id, { barIndex: bar.bar_index, ev });
  }
  const curMap = new Map();
  for (const bar of rev.bars) {
    for (const ev of bar.events) curMap.set(ev.id, { barIndex: bar.bar_index, ev });
  }
  let deleted = 0;
  let added = 0;
  let modified = 0;
  for (const id of origMap.keys()) {
    if (!curMap.has(id)) deleted += 1;
  }
  for (const [id, cur] of curMap.entries()) {
    const orig = origMap.get(id);
    if (!orig) {
      added += 1;
    } else if (
      cur.barIndex !== orig.barIndex
      || cur.ev.bar_tick !== orig.ev.bar_tick
      || Boolean(cur.ev.flam) !== Boolean(orig.ev.flam)
      || cur.ev.labels.join(',') !== orig.ev.labels.join(',')
    ) {
      modified += 1;
    }
  }
  const autoB = (rev.auto_system_breaks || []).join(',');
  const curB = rev.system_breaks === null ? autoB : rev.system_breaks.join(',');
  const metaChanged = (
    (rev.title || '') !== (rev.original_title || '')
    || (rev.byline || '') !== (rev.original_byline || '')
  );
  return { modified, added, deleted, layout_changed: curB !== autoB, meta_changed: metaChanged };
}

function renderDiffBadge() {
  const diff = computeClientDiff();
  const parts = [];
  if (diff.modified) parts.push(t('diffModified', diff.modified));
  if (diff.added) parts.push(t('diffAdded', diff.added));
  if (diff.deleted) parts.push(t('diffDeleted', diff.deleted));
  if (diff.layout_changed) parts.push(t('layoutChanged'));
  if (diff.meta_changed) parts.push(t('metaChanged'));
  $('diff-badge').textContent = parts.length ? parts.join(' · ') : '';
  $('undo-btn').disabled = undoStack.length === 0;
  $('redo-btn').disabled = redoStack.length === 0;
  $('reset-breaks-btn').disabled = rev?.system_breaks === null;
}

function snapshot() {
  return JSON.stringify({
    title: rev.title,
    byline: rev.byline,
    bars: rev.bars,
    system_breaks: rev.system_breaks,
    selected,
    selectedOnsets,
    selectionAnchor,
    selectionFocus,
  });
}

function pushUndo() {
  undoStack.push(snapshot());
  if (undoStack.length > 80) undoStack.shift();
  redoStack = [];
}

function restoreSnapshot(snap) {
  const parsed = JSON.parse(snap);
  rev.title = parsed.title ?? rev.original_title ?? '';
  rev.byline = parsed.byline ?? '';
  rev.bars = parsed.bars;
  rev.system_breaks = parsed.system_breaks;
  if ('selected' in parsed) selected = parsed.selected;
  if ('selectedOnsets' in parsed) selectedOnsets = parsed.selectedOnsets || [];
  if ('selectionAnchor' in parsed) selectionAnchor = parsed.selectionAnchor;
  if ('selectionFocus' in parsed) selectionFocus = parsed.selectionFocus;
  if (selected && rev.bars.length) {
    selected.barIndex = Math.max(0, Math.min(rev.bars.length - 1, selected.barIndex));
    const m = measureByBar[selected.barIndex];
    selected.multirest = m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null;
  }
  pruneSelectedOnsets();
  if (selected && !isPlaying()) {
    seekAudioOnly(slotToSeconds(selected.barIndex, selected.bar_tick));
  }
  renderControls();
  renderDrumStrip();
  updatePlayhead();
  refreshDiffAndSave({ immediate: true });
}

function undo() {
  if (!undoStack.length) return;
  redoStack.push(snapshot());
  restoreSnapshot(undoStack.pop());
}

function redo() {
  if (!redoStack.length) return;
  undoStack.push(snapshot());
  restoreSnapshot(redoStack.pop());
}

function buildDraftPayload() {
  return {
    title: rev.title,
    byline: rev.byline,
    system_breaks: rev.system_breaks,
    bars: rev.bars.map((bar) => ({
      bar_index: bar.bar_index,
      subdivision: bar.subdivision,
      events: bar.events.map((ev) => ({
        id: ev.id,
        bar_tick: ev.bar_tick,
        labels: ev.labels,
        flam: Boolean(ev.flam),
        velocity: ev.velocity ?? 95,
      })),
    })),
  };
}

function pageSvgUrl(pageNum, version) {
  return withSessionQuery(
    `/api/revise/${encodeURIComponent(JOB_ID)}/page/${pageNum}.svg?v=${encodeURIComponent(version || '')}`,
  );
}

async function preloadRender(renderInfo) {
  const pages = renderInfo?.layout?.pages || [];
  const ver = renderInfo?.version || '';
  await Promise.all(pages.map((p) => new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve();
    img.onerror = () => resolve();
    img.src = pageSvgUrl(p.page, ver);
  })));
}

function applyRenderUpdate(nextRender, syncedBars = null) {
  if (!nextRender?.layout?.pages) return;
  if (syncedBars) renderedBarsSnapshot = syncedBars;
  rev.render = nextRender;
  if (selected) {
    rebuildMeasureMap();
    const m = measureByBar[selected.barIndex];
    if (m) selected.multirest = m.is_multirest ? { start: m.bar_start, end: m.bar_end } : null;
  }
  pruneSelectedOnsets();
  renderAllPages();
  updatePlayhead();
  renderDrumStrip();
}

function clearSaveRetryTimer() {
  if (saveRetryTimer) {
    clearTimeout(saveRetryTimer);
    saveRetryTimer = null;
  }
}

function hasUnsavedDraft() {
  return Boolean(saveTimer || saveRetryTimer || draftDirty || syncRunning);
}

function isRetryableSaveError(err) {
  if (err && (err.status === 400 || err.status === 403 || err.status === 404)) {
    return false;
  }
  return true;
}

function isValidDraftResponse(res) {
  if (!res || typeof res !== 'object') return false;
  if (res.updated_at === undefined || res.updated_at === null) return false;
  if (!res.revision || typeof res.revision !== 'object') return false;
  if (res.render !== undefined) {
    if (!res.render || typeof res.render !== 'object') return false;
    if (!res.render.layout || !Array.isArray(res.render.layout.pages)) return false;
  }
  return true;
}

function flushDraftKeepalive() {
  if (!rev || syncRunning || (!saveTimer && !draftDirty)) return;
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  clearSaveRetryTimer();
  let body;
  try {
    body = JSON.stringify(buildDraftPayload());
  } catch {
    return;
  }
  if (body.length <= 60000 && typeof fetch === 'function') {
    const headers = { 'X-Token': TOKEN, 'Content-Type': 'application/json' };
    if (SESSION) headers['X-Session'] = SESSION;
    try {
      Promise.resolve(fetch(`/api/revise/${encodeURIComponent(JOB_ID)}/draft`, {
        method: 'POST',
        headers,
        body,
        keepalive: true,
      })).catch(() => {});
    } catch {
      /* ignore keepalive errors during unload */
    }
    return;
  }
  void flushDraft();
}

function flushDraft() {
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  clearSaveRetryTimer();
  if (syncRunning) {
    draftDirty = true;
    return syncPromise || Promise.resolve();
  }
  if (!draftDirty) return Promise.resolve();
  syncRunning = true;
  const runner = (async () => {
    try {
      while (draftDirty) {
        draftDirty = false;
        const seq = ++renderSeq;
        const sentBars = JSON.parse(JSON.stringify(rev.bars));
        const payload = buildDraftPayload();
        setNotice(t('saving'));
        const res = await api(
          'POST',
          `/api/revise/${encodeURIComponent(JOB_ID)}/draft`,
          JSON.stringify(payload),
          { 'Content-Type': 'application/json' },
          { context: 'draft' },
        );
        if (!isValidDraftResponse(res)) {
          const invalidErr = new Error(t('saveInvalidResponse'));
          invalidErr.status = 200;
          throw invalidErr;
        }
        if (seq === renderSeq && res.render) {
          await preloadRender(res.render);
          if (seq === renderSeq) applyRenderUpdate(res.render, sentBars);
        }
        if (seq === renderSeq && batchState?.items?.length && res.revision) {
          const item = batchState.items.find((it) => it.id === JOB_ID);
          if (item) {
            item.layout_changed = Boolean(res.revision.layout_changed);
            renderBatchBar();
          }
        }
      }
      saveRetryAttempts = 0;
      clearSaveRetryTimer();
      setNotice(t('saved'));
      window.setTimeout(() => {
        if ($('notice-text').textContent === t('saved')) setNotice('');
      }, 1200);
    } catch (err) {
      draftDirty = true;
      const errMsg = formatUserError(err, { context: 'draft' });
      const triggerRetry = () => {
        clearSaveRetryTimer();
        saveRetryAttempts = 0;
        void flushDraft();
      };
      if (isRetryableSaveError(err) && saveRetryAttempts < SAVE_RETRY_DELAYS_MS.length) {
        const delayMs = SAVE_RETRY_DELAYS_MS[saveRetryAttempts];
        saveRetryAttempts += 1;
        saveRetryTimer = window.setTimeout(() => {
          saveRetryTimer = null;
          if (draftDirty && !syncRunning) void flushDraft();
        }, delayMs);
        setNotice(
          t('saveFailedRetrying', errMsg, Math.round(delayMs / 1000)),
          { isError: true, actionLabel: t('retrySave'), onAction: triggerRetry },
        );
      } else {
        setNotice(errMsg, { isError: true, actionLabel: t('retrySave'), onAction: triggerRetry });
      }
    } finally {
      syncRunning = false;
    }
  })();
  syncPromise = runner;
  return runner;
}

function refreshDiffAndSave({ immediate = false } = {}) {
  renderDiffBadge();
  renderHudOverlays();
  draftDirty = true;
  clearSaveRetryTimer();
  saveRetryAttempts = 0;
  if (saveTimer) {
    clearTimeout(saveTimer);
    saveTimer = null;
  }
  if (immediate) {
    flushDraft();
  } else {
    saveTimer = window.setTimeout(flushDraft, 450);
  }
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('beforeunload', (event) => {
    if (!hasUnsavedDraft()) return;
    flushDraftKeepalive();
    event.preventDefault();
    event.returnValue = '';
  });
  window.addEventListener('pagehide', () => {
    if (saveTimer || draftDirty) flushDraftKeepalive();
  });
  window.addEventListener('online', () => {
    if (draftDirty && !syncRunning) {
      clearSaveRetryTimer();
      saveRetryAttempts = 0;
      void flushDraft();
    }
  });
}
if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'hidden' && saveTimer) {
      void flushDraft();
    }
  });
}

// MuseScore Layout & spos Coordinate Mapping --------------------------------------------------

function rebuildMeasureMap() {
  const totalBars = rev?.bars?.length || 0;
  measureByBar = new Array(totalBars).fill(null);
  const measures = rev?.render?.layout?.measures || [];
  for (const m of measures) {
    for (let b = m.bar_start; b < m.bar_end; b += 1) {
      if (b >= 0 && b < totalBars) measureByBar[b] = m;
    }
  }
}

function buildMeasureAnchors(m) {
  const anchors = [];
  const segs = m.segments || [];
  if (segs.length > 1 && !m.is_multirest) {
    if (segs[0].frac > 0) anchors.push({ frac: 0, x: m.x });
    for (const s of segs) {
      anchors.push({ frac: s.frac, x: s.x + (s.w || 0) * 0.5 });
    }
    const last = anchors[anchors.length - 1];
    if (last.frac < 1) anchors.push({ frac: 1, x: Math.max(last.x, m.x + m.w) });
  } else {
    const padL = m.is_multirest ? 0 : m.w * 0.08;
    const padR = m.is_multirest ? m.w : m.w * 0.96;
    anchors.push({ frac: 0, x: m.x + padL }, { frac: 1, x: m.x + padR });
  }
  return anchors;
}

function fracToX(m, frac) {
  const f = Math.max(0, Math.min(1, frac));
  const anchors = buildMeasureAnchors(m);
  if (f <= anchors[0].frac) return anchors[0].x;
  for (let i = 1; i < anchors.length; i += 1) {
    const a = anchors[i - 1];
    const b = anchors[i];
    if (f <= b.frac || i === anchors.length - 1) {
      const spanF = b.frac - a.frac;
      if (spanF <= 1e-6) return b.x;
      return a.x + ((f - a.frac) / spanF) * (b.x - a.x);
    }
  }
  return anchors[anchors.length - 1].x;
}

function xToFrac(m, svgX) {
  const anchors = buildMeasureAnchors(m);
  if (svgX <= anchors[0].x) return anchors[0].frac;
  const endA = anchors[anchors.length - 1];
  if (svgX >= endA.x) return endA.frac;
  for (let i = 1; i < anchors.length; i += 1) {
    const a = anchors[i - 1];
    const b = anchors[i];
    if (svgX <= b.x || i === anchors.length - 1) {
      const spanX = b.x - a.x;
      if (spanX <= 1e-6) return b.frac;
      return Math.max(0, Math.min(1, a.frac + ((svgX - a.x) / spanX) * (b.frac - a.frac)));
    }
  }
  return 1;
}

function applyRowCount(rowIndex, rawCount, { cascade = false } = {}) {
  const layout = rev?.render?.layout;
  const rows = layout?.rows;
  const cells = layout?.measures || [];
  if (!rows) return;
  const row = rows[rowIndex];
  if (!row) return;
  const cellStart = row.cell_start ?? cells.findIndex((m) => m.bar_start >= row.bar_start);
  if (cellStart < 0) return;
  const parsed = /^\d+$/.test(String(rawCount).trim()) ? Number(rawCount) : row.count;
  const remaining = Math.max(1, cells.length - cellStart);
  const count = Math.max(1, Math.min(remaining, Math.round(parsed || row.count)));
  if (count === row.count) {
    renderAllPages();
    updatePlayhead();
    return;
  }
  pushUndo();
  const prevBreaks = rev.system_breaks !== null && rev.system_breaks !== undefined
    ? rev.system_breaks
    : rows.slice(1).map((r) => r.bar_start);
  const newEndCell = cellStart + count;
  const newEndBar = newEndCell < cells.length ? cells[newEndCell].bar_start : rev.bars.length;
  const kept = new Set(prevBreaks.filter((b) => b > 0 && b <= row.bar_start));
  if (row.bar_start > 0 && row.bar_start < rev.bars.length) kept.add(row.bar_start);
  if (cascade) {
    for (let cPos = newEndCell; cPos < cells.length; cPos += DEFAULT_BARS_PER_ROW) {
      const brk = cells[cPos]?.bar_start;
      if (brk > 0 && brk < rev.bars.length) kept.add(brk);
    }
  } else {
    if (newEndBar > 0 && newEndBar < rev.bars.length) kept.add(newEndBar);
    for (const b of prevBreaks) {
      if (b > newEndBar && b < rev.bars.length) kept.add(b);
    }
  }
  rev.system_breaks = [...kept].sort((a, b) => a - b);
  refreshDiffAndSave({ immediate: true });
}

// MuseScore SVG Page & HUD Rendering -----------------------------------------------------------

const STEP_ORDER = { C: 0, D: 1, E: 2, F: 3, G: 4, A: 5, B: 6 };

function diatonicPos(step, octave) {
  return Number(octave) * 7 + (STEP_ORDER[step] ?? 0);
}

function specStaffY(m, spec) {
  return m.y + (38 - diatonicPos(spec.step, spec.octave)) * (m.h / 8);
}

function barEventsSig(bar) {
  if (!bar?.events?.length) return '';
  return bar.events
    .map((ev) => `${ev.bar_tick}:${ev.labels.join(',')}:${ev.flam ? 1 : 0}`)
    .join('|');
}

function drawOptimisticNotehead(group, cx, cy, sp, spec, isAdded) {
  if (!isAdded) {
    const d = sp * 0.34;
    const sw = Math.max(4, sp * 0.16).toFixed(2);
    group.append(
      svgEl('circle', { class: 'hud-opt-del-bg', cx: cx.toFixed(2), cy: cy.toFixed(2), r: (sp * 0.58).toFixed(2) }),
      svgEl('line', { class: 'hud-opt-del-x', x1: (cx - d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx + d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw, 'stroke-linecap': 'round' }),
      svgEl('line', { class: 'hud-opt-del-x', x1: (cx + d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx - d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw, 'stroke-linecap': 'round' }),
    );
    return;
  }

  const sw = Math.max(4, sp * 0.16).toFixed(2);
  const cls = spec.filled === false ? 'hud-opt-add-hollow' : 'hud-opt-add';
  if (spec.notehead === 'x') {
    const d = sp * 0.42;
    group.append(
      svgEl('line', { class: 'hud-opt-add', x1: (cx - d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx + d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw, 'stroke-linecap': 'round' }),
      svgEl('line', { class: 'hud-opt-add', x1: (cx + d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx - d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw, 'stroke-linecap': 'round' }),
    );
    if (spec.openMark) {
      group.append(svgEl('circle', { class: 'hud-opt-add-hollow', cx: cx.toFixed(2), cy: (cy - sp * 0.95).toFixed(2), r: (sp * 0.28).toFixed(2), 'stroke-width': Math.max(3, sp * 0.12).toFixed(2) }));
    }
  } else if (spec.notehead === 'circle-x') {
    const r = sp * 0.48;
    const d = r * 0.65;
    group.append(
      svgEl('circle', { class: 'hud-opt-add-hollow', cx: cx.toFixed(2), cy: cy.toFixed(2), r: r.toFixed(2), 'stroke-width': sw }),
      svgEl('line', { class: 'hud-opt-add', x1: (cx - d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx + d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw }),
      svgEl('line', { class: 'hud-opt-add', x1: (cx + d).toFixed(2), y1: (cy - d).toFixed(2), x2: (cx - d).toFixed(2), y2: (cy + d).toFixed(2), 'stroke-width': sw }),
    );
  } else if (spec.notehead === 'diamond') {
    const rx = sp * 0.52;
    const ry = sp * 0.42;
    group.append(svgEl('polygon', {
      class: cls,
      points: `${cx.toFixed(2)},${(cy - ry).toFixed(2)} ${(cx + rx).toFixed(2)},${cy.toFixed(2)} ${cx.toFixed(2)},${(cy + ry).toFixed(2)} ${(cx - rx).toFixed(2)},${cy.toFixed(2)}`,
      'stroke-width': sw,
    }));
  } else if (spec.notehead === 'triangle') {
    const rx = sp * 0.48;
    const ry = sp * 0.42;
    group.append(svgEl('polygon', {
      class: 'hud-opt-add-hollow',
      points: `${cx.toFixed(2)},${(cy - ry).toFixed(2)} ${(cx + rx).toFixed(2)},${(cy + ry).toFixed(2)} ${(cx - rx).toFixed(2)},${(cy + ry).toFixed(2)}`,
      'stroke-width': sw,
    }));
  } else if (spec.notehead === 'slash') {
    const dx = sp * 0.44;
    const dy = sp * 0.36;
    group.append(svgEl('line', {
      class: 'hud-opt-add',
      x1: (cx - dx).toFixed(2),
      y1: (cy + dy).toFixed(2),
      x2: (cx + dx).toFixed(2),
      y2: (cy - dy).toFixed(2),
      'stroke-width': Math.max(5, sp * 0.26).toFixed(2),
      'stroke-linecap': 'round',
    }));
  } else {
    group.append(svgEl('ellipse', {
      class: cls,
      cx: cx.toFixed(2),
      cy: cy.toFixed(2),
      rx: (sp * 0.54).toFixed(2),
      ry: (sp * 0.36).toFixed(2),
      transform: `rotate(-18 ${cx.toFixed(2)} ${cy.toFixed(2)})`,
      'stroke-width': Math.max(3, sp * 0.1).toFixed(2),
    }));
  }
}

function drawSlotActiveRect(guidesGroup, width, measure, bar, barTick, strokeW) {
  const dur = Math.max(1, bar?.duration_ticks || 1920);
  const slotX = fracToX(measure, barTick / dur);
  const slotW = Math.min(
    Math.max(width * 0.012, measure.w * 0.055),
    Math.max(width * 0.009, (measure.w / Math.max(1, activeSubdiv)) * 0.92),
  );
  guidesGroup.append(svgEl('rect', {
    class: 'hud-slot-active',
    x: (slotX - slotW * 0.5).toFixed(2),
    y: (measure.y - measure.h * 0.35).toFixed(2),
    width: slotW.toFixed(2),
    height: (measure.h * 1.7).toFixed(2),
    rx: (width * 0.004).toFixed(2),
    'stroke-width': strokeW.toFixed(2),
  }));
}

function renderHudForPage(pageModel) {
  const { page, width, measures, guidesGroup } = pageModel;
  guidesGroup.replaceChildren();

  const stepTk = SUBDIV_STEP_TICKS[activeSubdiv] || 120;
  const guideStrokeW = Math.max(4, width * 0.0009);
  for (const m of measures) {
    if (m.is_multirest) continue;
    const bar = rev?.bars?.[m.bar_start];
    const dur = Math.max(1, bar?.duration_ticks || 1920);
    const beatTk = Math.max(1, bar?.beat_ticks || 480);
    for (let tk = 0; tk < dur; tk += stepTk) {
      const gx = fracToX(m, tk / dur);
      const isBeat = tk % beatTk === 0;
      const cls = isBeat
        ? 'hud-slot-guide hud-slot-beat'
        : ((activeSubdiv === 32 && tk % 120 !== 0) || (activeSubdiv === 24 && tk % 160 !== 0))
          ? 'hud-slot-guide hud-slot-fine'
          : 'hud-slot-guide';
      guidesGroup.append(svgEl('line', {
        class: cls,
        x1: gx.toFixed(2),
        y1: (m.y - m.h * 0.25).toFixed(2),
        x2: gx.toFixed(2),
        y2: (m.y + m.h * 1.25).toFixed(2),
        'stroke-width': (isBeat ? guideStrokeW * 1.15 : guideStrokeW).toFixed(2),
      }));
    }
  }

  if (renderedBarsSnapshot && rev?.bars) {
    for (const m of measures) {
      if (m.is_multirest) {
        let mrChanged = false;
        for (let b = m.bar_start; b < m.bar_end; b += 1) {
          if (barEventsSig(rev.bars[b]) !== barEventsSig(renderedBarsSnapshot[b])) {
            mrChanged = true;
            break;
          }
        }
        if (mrChanged) {
          guidesGroup.append(svgEl('rect', {
            class: 'hud-opt-mr',
            x: m.x.toFixed(2),
            y: (m.y - m.h * 0.25).toFixed(2),
            width: m.w.toFixed(2),
            height: (m.h * 1.5).toFixed(2),
            rx: (width * 0.004).toFixed(2),
            'stroke-width': guideStrokeW.toFixed(2),
          }));
        }
        continue;
      }

      const curBar = rev.bars[m.bar_start];
      const renBar = renderedBarsSnapshot[m.bar_start];
      if (!curBar || !renBar || barEventsSig(curBar) === barEventsSig(renBar)) continue;

      const dur = Math.max(1, curBar.duration_ticks || 1920);
      const sp = m.h / 4;
      const byTick = new Map();
      for (const ev of renBar.events || []) {
        byTick.set(ev.bar_tick, { ren: ev, cur: null });
      }
      for (const ev of curBar.events || []) {
        const entry = byTick.get(ev.bar_tick);
        if (entry) entry.cur = ev;
        else byTick.set(ev.bar_tick, { ren: null, cur: ev });
      }
      for (const [tick, { ren, cur }] of byTick.entries()) {
        const renSet = new Set(ren?.labels || []);
        const curSet = new Set(cur?.labels || []);
        const cx = fracToX(m, tick / dur);
        for (const lbl of renSet) {
          if (!curSet.has(lbl)) {
            const spec = kitById[lbl];
            if (spec) drawOptimisticNotehead(guidesGroup, cx, specStaffY(m, spec), sp, spec, false);
          }
        }
        for (const lbl of curSet) {
          if (!renSet.has(lbl)) {
            const spec = kitById[lbl];
            if (spec) drawOptimisticNotehead(guidesGroup, cx, specStaffY(m, spec), sp, spec, true);
          }
        }
        if (cur?.flam && !(ren?.flam)) {
          const flamLbl = cur.labels.find((l) => kitById[l]?.allowFlam);
          const flamSpec = flamLbl ? kitById[flamLbl] : null;
          if (flamSpec) {
            guidesGroup.append(svgEl('circle', {
              class: 'hud-opt-add',
              cx: (cx - sp * 0.9).toFixed(2),
              cy: specStaffY(m, flamSpec).toFixed(2),
              r: (sp * 0.24).toFixed(2),
            }));
          }
        }
      }
    }
  }

  const strokeW = Math.max(4, width * 0.0012);
  if (marqueeDrag?.active) {
    for (const hit of marqueeDrag.previewOnsets || []) {
      const m = measureByBar[hit.barIndex];
      if (!m || m.page !== page || m.is_multirest) continue;
      drawSlotActiveRect(guidesGroup, width, m, rev.bars[hit.barIndex], hit.bar_tick, strokeW);
    }
  } else if (!isPlaying() && selectedOnsets.length >= 2) {
    for (const hit of selectedOnsets) {
      const m = measureByBar[hit.barIndex];
      if (!m || m.page !== page || m.is_multirest) continue;
      drawSlotActiveRect(guidesGroup, width, m, rev.bars[hit.barIndex], hit.bar_tick, strokeW);
    }
  } else if (selected && !isPlaying()) {
    const selMeasure = measureByBar[selected.barIndex];
    if (selMeasure && selMeasure.page === page) {
      const bar = rev.bars[selected.barIndex];
      if (selMeasure.is_multirest) {
        guidesGroup.append(svgEl('rect', {
          class: 'hud-slot-active',
          x: selMeasure.x.toFixed(2),
          y: (selMeasure.y - selMeasure.h * 0.35).toFixed(2),
          width: selMeasure.w.toFixed(2),
          height: (selMeasure.h * 1.7).toFixed(2),
          rx: (width * 0.004).toFixed(2),
          'stroke-width': strokeW.toFixed(2),
        }));
      } else {
        drawSlotActiveRect(guidesGroup, width, selMeasure, bar, selected.bar_tick, strokeW);
      }
    }
  }
}

function renderHudOverlays() {
  for (const pm of pageModels) renderHudForPage(pm);
}

function commitHeaderEdit(field, rawValue) {
  if (!rev) return;
  const cleaned = String(rawValue || '').trim().replace(/\s+/g, ' ').slice(0, 160);
  const nextVal = field === 'title' ? (cleaned || rev.original_title || 'Untitled') : cleaned;
  const curVal = field === 'title' ? (rev.title || '') : (rev.byline || '');
  if (nextVal === curVal) return;
  pushUndo();
  rev[field] = nextVal;
  renderControls();
  refreshDiffAndSave({ immediate: true });
}

function bindDashedInputMouse(inp, { selectOnFocus = false } = {}) {
  inp.addEventListener('click', (e) => {
    e.stopPropagation();
  });
  if (!selectOnFocus) return;
  let mouseDownUnfocused = false;
  inp.addEventListener('mousedown', () => {
    mouseDownUnfocused = document.activeElement !== inp;
  });
  inp.addEventListener('focus', () => {
    if (mouseDownUnfocused || !inp.matches(':active')) inp.select();
  });
  inp.addEventListener('mouseup', (e) => {
    if (!mouseDownUnfocused) return;
    mouseDownUnfocused = false;
    e.preventDefault();
  });
}

function appendHeaderInputs(overlay, p, header) {
  const specs = [
    {
      field: 'title',
      box: header.title,
      cls: 'sheet-header-input sheet-title-input',
      value: rev.title || '',
      placeholder: t('titlePlaceholder'),
      aria: t('titleAria'),
    },
    {
      field: 'byline',
      box: header.byline,
      cls: 'sheet-header-input sheet-byline-input',
      value: rev.byline || '',
      placeholder: t('bylinePlaceholder'),
      aria: t('bylineAria'),
    },
  ];
  for (const s of specs) {
    if (!s.box) continue;
    const inp = document.createElement('input');
    inp.type = 'text';
    inp.className = s.cls;
    inp.value = s.value;
    inp.placeholder = s.placeholder;
    inp.maxLength = 160;
    inp.spellcheck = false;
    inp.autocomplete = 'off';
    inp.dataset.headerField = s.field;
    inp.setAttribute('aria-label', s.aria);
    inp.style.left = `${((s.box.x / p.width) * 100).toFixed(3)}%`;
    inp.style.top = `${((s.box.y / p.height) * 100).toFixed(3)}%`;
    inp.style.width = `${((s.box.w / p.width) * 100).toFixed(3)}%`;
    inp.style.height = `${((s.box.h / p.height) * 100).toFixed(3)}%`;
    bindDashedInputMouse(inp);
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        commitHeaderEdit(s.field, inp.value);
        inp.blur();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        inp.value = rev[s.field] || '';
        inp.blur();
      }
    });
    inp.addEventListener('blur', () => {
      if (!inp.isConnected) return;
      commitHeaderEdit(s.field, inp.value);
      inp.value = rev[s.field] || '';
    });
    overlay.append(inp);
  }
}

function renderAllPages() {
  const loader = $('viewer-loading');
  if (loader) loader.hidden = true;
  const layout = rev?.render?.layout;
  const ver = rev?.render?.version || '';
  if (!layout?.pages?.length) return;

  rebuildMeasureMap();
  const viewer = $('pages').parentElement;
  const prevScroll = viewer ? viewer.scrollTop : 0;

  const firstPage = layout.pages[0];
  document.documentElement.style.setProperty(
    '--page-ratio',
    String((firstPage.height / firstPage.width).toFixed(6)),
  );

  const host = $('pages');
  host.replaceChildren();
  pageModels = [];
  activePlayhead = { pageNum: -1, line: null };
  lastFollowedSystemKey = null;

  for (const [pageIdx, p] of layout.pages.entries()) {
    const sheet = document.createElement('div');
    sheet.className = 'sheet';
    sheet.style.height = `calc(840px * ${(p.height / p.width).toFixed(6)} * var(--zoom))`;

    const img = document.createElement('img');
    img.className = 'sheet-img';
    img.alt = `Page ${p.page}`;
    img.decoding = 'async';
    if (pageIdx === 0) {
      img.fetchPriority = 'high';
      if (typeof img.addEventListener === 'function') {
        const warmAudio = () => {
          const a = activeAudio();
          if (a && a.src && a.preload === 'none' && a.readyState < 1 && a.paused) {
            a.preload = 'metadata';
            if (typeof a.load === 'function') a.load();
          }
        };
        img.addEventListener('load', warmAudio, { once: true });
        img.addEventListener('error', warmAudio, { once: true });
      }
    }
    img.src = pageSvgUrl(p.page, ver);
    img.draggable = false;

    const hud = svgEl('svg', {
      class: 'sheet-hud',
      viewBox: `0 0 ${p.width} ${p.height}`,
      preserveAspectRatio: 'none',
    });

    const pMeasures = (layout.measures || []).filter((m) => m.page === p.page);
    const guidesGroup = svgEl('g', { class: 'hud-guides' });
    const hitsGroup = svgEl('g', { class: 'hud-hits' });
    for (const m of pMeasures) {
      const hit = svgEl('rect', {
        class: 'hud-measure-hit',
        x: m.x.toFixed(2),
        y: (m.y - m.h * 0.35).toFixed(2),
        width: m.w.toFixed(2),
        height: (m.h * 1.7).toFixed(2),
      });
      hit.addEventListener('click', (event) => handleMeasureClick(event, m, hud));
      hit.addEventListener('dblclick', (event) => handleMeasureDblClick(event, m, hud));
      hitsGroup.append(hit);
    }

    const playLine = svgEl('rect', {
      class: 'hud-playhead',
      visibility: 'hidden',
      rx: (p.width * 0.0035).toFixed(2),
      'stroke-width': Math.max(4, p.width * 0.0012).toFixed(2),
    });
    hud.append(guidesGroup, hitsGroup, playLine);

    const overlay = document.createElement('div');
    overlay.className = 'sheet-overlay';
    if (p.page === 1 && layout.header) {
      appendHeaderInputs(overlay, p, layout.header);
    }
    const pRows = (layout.rows || []).filter((r) => r.page === p.page);
    for (const row of pRows) {
      const inp = document.createElement('input');
      inp.type = 'text';
      inp.inputMode = 'numeric';
      inp.className = 'row-bars-input';
      inp.value = String(row.count);
      inp.setAttribute('aria-label', `Row ${row.row_index + 1} bars`);
      const leftPct = Math.min(94.8, (row.right_x / p.width) * 100 + 0.7);
      const topPct = ((row.y + row.h * 0.5) / p.height) * 100;
      inp.style.left = `${leftPct.toFixed(3)}%`;
      inp.style.top = `${topPct.toFixed(3)}%`;
      inp.style.width = '3.6%';
      inp.title = 'Enter：仅改本行（保留后续断行）｜ Shift+Enter：后文按 4 小节重排';
      let enterCommitted = false;
      bindDashedInputMouse(inp, { selectOnFocus: true });
      inp.addEventListener('input', () => { enterCommitted = false; });
      inp.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          enterCommitted = true;
          applyRowCount(row.row_index, inp.value, { cascade: e.shiftKey });
        }
      });
      inp.addEventListener('change', () => {
        if (enterCommitted) {
          enterCommitted = false;
          return;
        }
        if (inp.isConnected) applyRowCount(row.row_index, inp.value, { cascade: false });
      });
      overlay.append(inp);
    }

    sheet.append(img, hud, overlay);
    host.append(sheet);

    const model = {
      page: p.page,
      width: p.width,
      height: p.height,
      sheet,
      img,
      hud,
      measures: pMeasures,
      guidesGroup,
      playLine,
    };
    renderHudForPage(model);
    pageModels.push(model);
  }

  if (viewer && prevScroll > 0) viewer.scrollTop = prevScroll;
}

function updatePlayhead({ follow = false, forceFollow = false } = {}) {
  if (!rev || !pageModels.length) return;
  if (!isPlaying() && selected) {
    if (activePlayhead.line) activePlayhead.line.setAttribute('visibility', 'hidden');
    return;
  }
  const tCur = activeAudio().currentTime || 0;
  const { barIndex: activeIdx, barFrac } = findBarAtTime(tCur);
  const m = measureByBar[activeIdx];
  if (!m) {
    if (activePlayhead.line) activePlayhead.line.setAttribute('visibility', 'hidden');
    return;
  }
  if (activePlayhead.line && activePlayhead.pageNum !== m.page) {
    activePlayhead.line.setAttribute('visibility', 'hidden');
  }
  const pm = pageModels.find((p) => p.page === m.page);
  if (!pm?.playLine) return;

  let cx = m.x;
  let cw = m.w;
  if (!m.is_multirest && m.segments?.length) {
    let activeSeg = m.segments[0];
    for (const seg of m.segments) {
      if (seg.frac <= barFrac + 1e-4) activeSeg = seg;
      else break;
    }
    const pad = pm.width * 0.0035;
    const rawW = activeSeg.w > 0 ? activeSeg.w : pm.width * 0.011;
    cw = Math.max(pm.width * 0.012, rawW) + pad * 2;
    cx = Math.max(m.x, Math.min(m.x + m.w - cw, activeSeg.x + rawW * 0.5 - cw * 0.5));
  } else {
    const pad = pm.width * 0.004;
    cx = m.x + pad;
    cw = Math.max(pm.width * 0.02, m.w - pad * 2);
  }
  pm.playLine.setAttribute('x', cx.toFixed(2));
  pm.playLine.setAttribute('y', (m.y - m.h * 0.55).toFixed(2));
  pm.playLine.setAttribute('width', cw.toFixed(2));
  pm.playLine.setAttribute('height', (m.h * 2.1).toFixed(2));
  pm.playLine.setAttribute('visibility', 'visible');
  activePlayhead = { pageNum: m.page, line: pm.playLine };
  if ((follow || forceFollow) && isPlaying()) {
    scrollToPlayhead(m, pm, cx, cw, { force: forceFollow });
  }
}

// Click Handling & Drum Panel ------------------------------------------------------------------

function clientToSvgX(svg, clientX, clientY) {
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  const mat = svg.getScreenCTM();
  if (!mat) return 0;
  return pt.matrixTransform(mat.inverse()).x;
}

function resolveMeasureClick(event, measure, hudSvg) {
  const svgX = clientToSvgX(hudSvg, event.clientX, event.clientY);
  const frac = xToFrac(measure, svgX);

  if (measure.is_multirest) {
    const count = Math.max(1, measure.bar_end - measure.bar_start);
    const offset = Math.min(count - 1, Math.max(0, Math.floor(frac * count)));
    return {
      barIndex: measure.bar_start + offset,
      bar_tick: 0,
      multirest: { start: measure.bar_start, end: measure.bar_end },
    };
  }

  const barIndex = measure.bar_start;
  const bar = rev.bars[barIndex];
  if (!bar) return null;

  const pm = pageModels.find((p) => p.page === measure.page);
  const hitThresh = Math.min(
    Math.max(55, (pm?.width || 9921) * 0.011),
    Math.max(14, (measure.w / Math.max(1, activeSubdiv)) * 0.42),
  );
  let chosenTick = null;
  let bestDist = Infinity;
  for (const col of bar.events) {
    const exX = fracToX(measure, col.bar_tick / Math.max(1, bar.duration_ticks));
    const dist = Math.abs(exX - svgX);
    if (dist < hitThresh && dist < bestDist) {
      bestDist = dist;
      chosenTick = col.bar_tick;
    }
  }
  if (chosenTick === null) {
    const tickFloat = frac * bar.duration_ticks;
    const stepTk = SUBDIV_STEP_TICKS[activeSubdiv] || 120;
    const maxSlot = Math.max(0, Math.floor((bar.duration_ticks - 1) / stepTk));
    const slot = Math.max(0, Math.min(maxSlot, Math.round(tickFloat / stepTk)));
    chosenTick = slot * stepTk;
  }

  return { barIndex, bar_tick: chosenTick, multirest: null };
}

function prefersReducedMotion() {
  return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
}

function scrollBehavior(smooth = true) {
  return smooth && !prefersReducedMotion() ? 'smooth' : 'auto';
}

function verticalScrollContext() {
  const viewer = $('viewer');
  if (!viewer) return null;
  const vRect = viewer.getBoundingClientRect();
  if (viewer.scrollHeight > viewer.clientHeight + 2) {
    return {
      isViewer: true,
      viewer,
      vRect,
      visTop: vRect.top,
      visBot: vRect.bottom,
      scrollTop: viewer.scrollTop,
      maxScroll: Math.max(0, viewer.scrollHeight - viewer.clientHeight),
      scrollToTop(top, smooth = true) {
        viewer.scrollTo({ top, behavior: scrollBehavior(smooth) });
      },
    };
  }
  const ctrlBottom = $('control-bar')?.getBoundingClientRect().bottom ?? 0;
  const visTop = Math.max(0, ctrlBottom);
  const visBot = window.innerHeight || document.documentElement.clientHeight || vRect.bottom;
  const doc = document.documentElement;
  return {
    isViewer: false,
    viewer,
    vRect,
    visTop,
    visBot,
    scrollTop: window.scrollY || window.pageYOffset || doc.scrollTop || 0,
    maxScroll: Math.max(0, doc.scrollHeight - visBot),
    scrollToTop(top, smooth = true) {
      window.scrollTo({ top, behavior: scrollBehavior(smooth) });
    },
  };
}

function scrollToPlayhead(m, pm, cx, cw, { force = false } = {}) {
  if (!autoFollow || followPausedByScroll || !m || !pm?.sheet) return;
  const ctx = verticalScrollContext();
  if (!ctx) return;
  const sRect = pm.sheet.getBoundingClientRect();
  const scaleY = sRect.height / Math.max(1, pm.height);
  const sysKey = `${m.page}:${Math.round(m.y)}`;
  let nextTop = null;
  if (force || sysKey !== lastFollowedSystemKey) {
    lastFollowedSystemKey = sysKey;
    const slotTop = sRect.top + (m.y - m.h * 0.5) * scaleY;
    const slotBot = sRect.top + (m.y + m.h * 1.5) * scaleY;
    const visH = Math.max(120, ctx.visBot - ctx.visTop);
    const marginTop = Math.min(40, visH * 0.10);
    const marginBottom = Math.min(130, visH * 0.26);
    if (slotTop < ctx.visTop + marginTop || slotBot > ctx.visBot - marginBottom) {
      const targetTop = ctx.visTop + Math.min(96, visH * 0.20);
      const clampedTop = Math.max(0, Math.min(ctx.maxScroll, ctx.scrollTop + slotTop - targetTop));
      if (Math.abs(clampedTop - ctx.scrollTop) > 4) nextTop = clampedTop;
    }
  }

  let nextLeft = null;
  const viewer = ctx.viewer;
  if (viewer && viewer.scrollWidth > viewer.clientWidth + 2) {
    const scaleX = sRect.width / Math.max(1, pm.width);
    const playLeft = sRect.left + cx * scaleX;
    const playRight = sRect.left + (cx + cw) * scaleX;
    const hPad = Math.min(80, viewer.clientWidth * 0.14);
    const nowMs = performance.now();
    if (
      (playLeft < ctx.vRect.left + hPad || playRight > ctx.vRect.right - hPad)
      && (force || nowMs - lastHScrollAt >= 200)
    ) {
      const playCenter = (playLeft + playRight) * 0.5;
      const targetCenter = ctx.vRect.left + viewer.clientWidth * 0.5;
      const candidateLeft = Math.max(
        0,
        Math.min(viewer.scrollWidth - viewer.clientWidth, viewer.scrollLeft + (playCenter - targetCenter)),
      );
      if (Math.abs(candidateLeft - viewer.scrollLeft) > 8) {
        nextLeft = candidateLeft;
        lastHScrollAt = nowMs;
      }
    }
  }

  if (nextTop === null && nextLeft === null) return;
  if (ctx.isViewer) {
    const opts = { behavior: scrollBehavior(true) };
    if (nextTop !== null) opts.top = nextTop;
    if (nextLeft !== null) opts.left = nextLeft;
    viewer.scrollTo(opts);
  } else {
    if (nextTop !== null) ctx.scrollToTop(nextTop, true);
    if (nextLeft !== null && viewer) viewer.scrollTo({ left: nextLeft, behavior: scrollBehavior(true) });
  }
}

function ensureSlotVisible(barIndex) {
  const m = measureByBar[barIndex];
  const pm = m ? pageModels.find((p) => p.page === m.page) : null;
  const ctx = verticalScrollContext();
  if (!ctx || !m || !pm?.sheet) return;
  const sRect = pm.sheet.getBoundingClientRect();
  const scaleY = sRect.height / Math.max(1, pm.height);
  const slotTop = sRect.top + (m.y - m.h * 0.5) * scaleY;
  const slotBot = sRect.top + (m.y + m.h * 1.5) * scaleY;
  if (slotTop < ctx.visTop + 16) {
    ctx.scrollToTop(Math.max(0, Math.min(ctx.maxScroll, ctx.scrollTop + slotTop - ctx.visTop - 48)), true);
  } else if (slotBot > ctx.visBot - 16) {
    ctx.scrollToTop(Math.max(0, Math.min(ctx.maxScroll, ctx.scrollTop + slotBot - ctx.visBot + 48)), true);
  }
}

function clearMultiSelection() {
  selectedOnsets = [];
  selectionAnchor = null;
  selectionFocus = null;
}

function pruneSelectedOnsets() {
  if (!rev?.bars?.length || !selectedOnsets.length) {
    selectedOnsets = [];
    selectionAnchor = null;
    selectionFocus = null;
    return;
  }
  const seen = new Set();
  const next = [];
  for (const item of selectedOnsets) {
    const bar = rev.bars[item.barIndex];
    const col = bar?.events?.find((c) => c.bar_tick === item.bar_tick);
    if (!col?.labels?.length) continue;
    const key = `${item.barIndex}:${item.bar_tick}`;
    if (seen.has(key)) continue;
    seen.add(key);
    next.push({ barIndex: item.barIndex, bar_tick: item.bar_tick });
  }
  next.sort((a, b) => a.barIndex - b.barIndex || a.bar_tick - b.bar_tick);
  if (next.length === 1) {
    const only = next[0];
    const m = measureByBar[only.barIndex];
    selected = {
      barIndex: only.barIndex,
      bar_tick: only.bar_tick,
      multirest: m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null,
    };
    selectedOnsets = [];
    selectionAnchor = null;
    selectionFocus = null;
    return;
  }
  selectedOnsets = next;
  if (next.length >= 2) {
    selected = { barIndex: next[0].barIndex, bar_tick: next[0].bar_tick, multirest: null };
    const hasAnchor = selectionAnchor && seen.has(`${selectionAnchor.barIndex}:${selectionAnchor.bar_tick}`);
    const hasFocus = selectionFocus && seen.has(`${selectionFocus.barIndex}:${selectionFocus.bar_tick}`);
    if (!hasAnchor) selectionAnchor = { ...next[0] };
    if (!hasFocus) selectionFocus = { ...next[next.length - 1] };
  } else {
    selectionAnchor = null;
    selectionFocus = null;
  }
}

function getSelectedOnsetCols() {
  pruneSelectedOnsets();
  const cols = [];
  for (const item of selectedOnsets) {
    const bar = rev.bars[item.barIndex];
    const col = bar?.events?.find((c) => c.bar_tick === item.bar_tick);
    if (bar && col?.labels?.length) {
      cols.push({ bar, col, barIndex: item.barIndex, bar_tick: item.bar_tick });
    }
  }
  return cols;
}

function commonLabelsForCols(cols) {
  if (!cols.length) return new Set();
  const common = new Set(cols[0].col.labels || []);
  for (let i = 1; i < cols.length; i += 1) {
    const cur = new Set(cols[i].col.labels || []);
    for (const lbl of common) {
      if (!cur.has(lbl)) common.delete(lbl);
    }
  }
  return common;
}

function collectOnsetsInViewerRect(minX, minY, maxX, maxY) {
  const viewer = $('viewer');
  if (!viewer || !rev?.bars?.length || !pageModels.length) return [];
  const vRect = viewer.getBoundingClientRect();
  const originLeft = vRect.left + viewer.clientLeft - viewer.scrollLeft;
  const originTop = vRect.top + viewer.clientTop - viewer.scrollTop;

  const seen = new Set();
  const found = [];
  for (const pm of pageModels) {
    if (!pm.sheet || !pm.measures?.length) continue;
    const sRect = pm.sheet.getBoundingClientRect();
    const sx0 = sRect.left - originLeft;
    const sy0 = sRect.top - originTop;
    const sx1 = sx0 + sRect.width;
    const sy1 = sy0 + sRect.height;
    if (maxX < sx0 || minX > sx1 || maxY < sy0 || minY > sy1) continue;

    const scaleX = pm.width / Math.max(1, sRect.width);
    const scaleY = pm.height / Math.max(1, sRect.height);
    const svgMinX = (minX - sx0) * scaleX;
    const svgMaxX = (maxX - sx0) * scaleX;
    const svgMinY = (minY - sy0) * scaleY;
    const svgMaxY = (maxY - sy0) * scaleY;

    for (const m of pm.measures) {
      if (m.is_multirest) continue;
      if (svgMaxX < m.x || svgMinX > m.x + m.w) continue;
      if (svgMaxY < m.y - m.h * 0.45 || svgMinY > m.y + m.h * 1.45) continue;

      const bar = rev.bars[m.bar_start];
      if (!bar?.events?.length) continue;
      const dur = Math.max(1, bar.duration_ticks || 1920);
      const halfW = Math.min(
        Math.max(pm.width * 0.006, m.w * 0.024),
        Math.max(pm.width * 0.004, (m.w / Math.max(1, activeSubdiv)) * 0.42),
      );
      const yTop = m.y - m.h * 0.35;
      const yBot = m.y + m.h * 1.35;
      if (svgMaxY < yTop || svgMinY > yBot) continue;

      for (const col of bar.events) {
        if (!col.labels?.length) continue;
        const cx = fracToX(m, col.bar_tick / dur);
        if (svgMaxX < cx - halfW || svgMinX > cx + halfW) continue;
        const key = `${m.bar_start}:${col.bar_tick}`;
        if (seen.has(key)) continue;
        seen.add(key);
        found.push({ barIndex: m.bar_start, bar_tick: col.bar_tick });
      }
    }
  }
  found.sort((a, b) => a.barIndex - b.barIndex || a.bar_tick - b.bar_tick);
  return found;
}

function selectSlot(barIndex, barTick, { scroll = false } = {}) {
  if (!rev?.bars?.length) return;
  clearMultiSelection();
  const idx = Math.max(0, Math.min(rev.bars.length - 1, barIndex));
  const bar = rev.bars[idx];
  const maxTick = Math.max(0, (bar?.duration_ticks || 1920) - 1);
  const clampedTick = Math.max(0, Math.min(maxTick, barTick));
  const m = measureByBar[idx];
  selected = {
    barIndex: idx,
    bar_tick: clampedTick,
    multirest: m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null,
  };
  seekAudioOnly(slotToSeconds(idx, clampedTick));
  renderHudOverlays();
  updatePlayhead();
  renderDrumStrip();
  if (scroll) ensureSlotVisible(idx);
}

function handleMeasureClick(event, measure, hudSvg) {
  event.stopPropagation();
  if (suppressNextClick) return;
  const slot = resolveMeasureClick(event, measure, hudSvg);
  if (!slot) return;
  if (event.shiftKey) {
    event.preventDefault();
    if (isPlaying()) {
      const tCur = activeAudio().currentTime || 0;
      if (!selected) selected = resolveLiveSlot(tCur);
      stopPlayLoop();
      skipPauseSnap = true;
      activeAudio().pause();
    }
    toggleOnsetSelectionAtSlot(slot);
    return;
  }
  clearMultiSelection();
  if (isPlaying()) {
    selected = slot;
    playAt(slotToSeconds(slot.barIndex, slot.bar_tick));
  } else {
    selectSlot(slot.barIndex, slot.bar_tick);
  }
}

function handleMeasureDblClick(event, measure, hudSvg) {
  event.preventDefault();
  event.stopPropagation();
  clearMultiSelection();
  const slot = resolveMeasureClick(event, measure, hudSvg);
  if (!slot) return;
  selected = slot;
  playAt(slotToSeconds(slot.barIndex, slot.bar_tick));
}

function ensureEditSelection() {
  if (!rev?.bars?.length) return null;
  if (isPlaying()) {
    const tCur = activeAudio().currentTime || 0;
    selected = resolveLiveSlot(tCur);
    stopPlayLoop();
    skipPauseSnap = true;
    activeAudio().pause();
  } else if (!selected) {
    const m = measureByBar[0];
    selected = {
      barIndex: 0,
      bar_tick: 0,
      multirest: m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null,
    };
  }
  return selected;
}

function stepSelection(dir, { jumpToEvent = false } = {}) {
  if (!rev?.bars?.length) return;
  if (isPlaying()) {
    const tCur = activeAudio().currentTime || 0;
    selected = resolveLiveSlot(tCur);
    stopPlayLoop();
    skipPauseSnap = true;
    activeAudio().pause();
  }
  if (selectedOnsets.length >= 2) {
    const edge = dir > 0 ? selectedOnsets[selectedOnsets.length - 1] : selectedOnsets[0];
    selected = { barIndex: edge.barIndex, bar_tick: edge.bar_tick, multirest: null };
  }
  if (!selected) {
    selectSlot(0, 0, { scroll: true });
    return;
  }

  if (jumpToEvent) {
    const curBar = rev.bars[selected.barIndex];
    if (dir > 0) {
      const nextSame = (curBar?.events || []).find((ev) => ev.bar_tick > selected.bar_tick);
      if (nextSame) {
        selectSlot(selected.barIndex, nextSame.bar_tick, { scroll: true });
        return;
      }
      for (let b = selected.barIndex + 1; b < rev.bars.length; b += 1) {
        if (rev.bars[b].events?.length) {
          selectSlot(b, rev.bars[b].events[0].bar_tick, { scroll: true });
          return;
        }
      }
    } else {
      const curEvs = curBar?.events || [];
      for (let i = curEvs.length - 1; i >= 0; i -= 1) {
        if (curEvs[i].bar_tick < selected.bar_tick) {
          selectSlot(selected.barIndex, curEvs[i].bar_tick, { scroll: true });
          return;
        }
      }
      for (let b = selected.barIndex - 1; b >= 0; b -= 1) {
        const evs = rev.bars[b].events;
        if (evs?.length) {
          selectSlot(b, evs[evs.length - 1].bar_tick, { scroll: true });
          return;
        }
      }
    }
    return;
  }

  const stepTk = SUBDIV_STEP_TICKS[activeSubdiv] || 120;
  const nextSlot = stepBarGrid(selected.barIndex, selected.bar_tick, dir, stepTk);
  if (nextSlot) {
    selectSlot(nextSlot.barIndex, nextSlot.bar_tick, { scroll: true });
  }
}

function stepBarGrid(barIndex, barTick, dir, stepTk) {
  const bar = rev?.bars?.[barIndex];
  if (!bar) return null;
  const dur = Math.max(1, bar.duration_ticks || 1920);
  const nextTick = dir > 0
    ? (Math.floor(barTick / stepTk) + 1) * stepTk
    : (Math.ceil(barTick / stepTk) - 1) * stepTk;
  if (nextTick >= dur) {
    if (barIndex + 1 >= rev.bars.length) return null;
    return { barIndex: barIndex + 1, bar_tick: 0 };
  }
  if (nextTick < 0) {
    if (barIndex <= 0) return null;
    const prevDur = Math.max(1, rev.bars[barIndex - 1]?.duration_ticks || 1920);
    const lastSlot = Math.max(0, Math.floor((prevDur - 1) / stepTk)) * stepTk;
    return { barIndex: barIndex - 1, bar_tick: lastSlot };
  }
  return { barIndex, bar_tick: nextTick };
}

function findSelectedCol() {
  if (!selected || !rev) return null;
  const bar = rev.bars[selected.barIndex];
  if (!bar) return null;
  return bar.events.find((col) => col.bar_tick === selected.bar_tick) || null;
}

function listAllOnsets() {
  const all = [];
  if (!rev?.bars?.length) return all;
  for (let b = 0; b < rev.bars.length; b += 1) {
    for (const ev of rev.bars[b]?.events || []) {
      if (ev.labels?.length) all.push({ barIndex: b, bar_tick: ev.bar_tick });
    }
  }
  return all;
}

function findOnsetIdx(all, target) {
  if (!target) return -1;
  return all.findIndex((o) => o.barIndex === target.barIndex && o.bar_tick === target.bar_tick);
}

function toggleOnsetSelectionAtSlot(targetSlot) {
  if (!rev?.bars?.length || !targetSlot) return;
  const bar = rev.bars[targetSlot.barIndex];
  const hasOnset = Boolean(
    bar?.events?.some((c) => c.bar_tick === targetSlot.bar_tick && c.labels?.length),
  );
  if (!hasOnset) return;

  let cur = [];
  if (selectedOnsets.length >= 2) {
    pruneSelectedOnsets();
    cur = selectedOnsets.map((o) => ({ barIndex: o.barIndex, bar_tick: o.bar_tick }));
  } else if (selected && findSelectedCol()?.labels?.length) {
    cur = [{ barIndex: selected.barIndex, bar_tick: selected.bar_tick }];
  }

  const target = { barIndex: targetSlot.barIndex, bar_tick: targetSlot.bar_tick };
  const wasPresent = cur.some(
    (o) => o.barIndex === target.barIndex && o.bar_tick === target.bar_tick,
  );
  const next = wasPresent
    ? cur.filter((o) => !(o.barIndex === target.barIndex && o.bar_tick === target.bar_tick))
    : [...cur, target].sort((a, b) => a.barIndex - b.barIndex || a.bar_tick - b.bar_tick);

  if (next.length >= 2) {
    selectedOnsets = next;
    const anchorInNext = selectionAnchor && next.some(
      (o) => o.barIndex === selectionAnchor.barIndex && o.bar_tick === selectionAnchor.bar_tick,
    );
    selectionAnchor = { ...(anchorInNext ? selectionAnchor : next[0]) };
    selectionFocus = { ...(wasPresent ? next[next.length - 1] : target) };
    selected = { barIndex: next[0].barIndex, bar_tick: next[0].bar_tick, multirest: null };
    seekAudioOnly(slotToSeconds(next[0].barIndex, next[0].bar_tick));
    renderHudOverlays();
    updatePlayhead();
    renderDrumStrip();
    return;
  }
  if (next.length === 1) {
    selectSlot(next[0].barIndex, next[0].bar_tick);
    return;
  }
  selectSlot(target.barIndex, target.bar_tick);
}

function extendOnsetRangeSelection(dir) {
  if (!rev?.bars?.length) return;
  if (isPlaying()) {
    const tCur = activeAudio().currentTime || 0;
    selected = resolveLiveSlot(tCur);
    stopPlayLoop();
    skipPauseSnap = true;
    activeAudio().pause();
  }
  const all = listAllOnsets();
  if (!all.length) return;

  let anchorIdx = -1;
  let nextFocusIdx = -1;
  if (selectedOnsets.length >= 2) {
    pruneSelectedOnsets();
    if (selectedOnsets.length >= 2) {
      anchorIdx = findOnsetIdx(all, selectionAnchor);
      if (anchorIdx < 0) anchorIdx = findOnsetIdx(all, selectedOnsets[0]);
      let focusIdx = findOnsetIdx(all, selectionFocus);
      if (focusIdx < 0) focusIdx = findOnsetIdx(all, selectedOnsets[selectedOnsets.length - 1]);
      if (anchorIdx < 0 || focusIdx < 0) return;
      nextFocusIdx = Math.max(0, Math.min(all.length - 1, focusIdx + dir));
      if (nextFocusIdx === focusIdx) return;
    }
  }
  if (anchorIdx < 0) {
    if (selected) {
      const curIdx = findOnsetIdx(all, selected);
      if (curIdx >= 0) {
        anchorIdx = curIdx;
        nextFocusIdx = Math.max(0, Math.min(all.length - 1, curIdx + dir));
        if (nextFocusIdx === curIdx) return;
      } else {
        const hit = dir > 0
          ? all.find((o) => (
            o.barIndex > selected.barIndex
            || (o.barIndex === selected.barIndex && o.bar_tick > selected.bar_tick)
          ))
          : [...all].reverse().find((o) => (
            o.barIndex < selected.barIndex
            || (o.barIndex === selected.barIndex && o.bar_tick < selected.bar_tick)
          ));
        if (hit) selectSlot(hit.barIndex, hit.bar_tick, { scroll: true });
        return;
      }
    } else {
      const fallback = all[dir > 0 ? 0 : all.length - 1];
      selectSlot(fallback.barIndex, fallback.bar_tick, { scroll: true });
      return;
    }
  }

  const lo = Math.min(anchorIdx, nextFocusIdx);
  const hi = Math.max(anchorIdx, nextFocusIdx);
  if (lo === hi) {
    selectSlot(all[lo].barIndex, all[lo].bar_tick, { scroll: true });
    return;
  }
  selectedOnsets = all.slice(lo, hi + 1);
  selectionAnchor = { ...all[anchorIdx] };
  selectionFocus = { ...all[nextFocusIdx] };
  selected = { barIndex: selectedOnsets[0].barIndex, bar_tick: selectedOnsets[0].bar_tick, multirest: null };
  seekAudioOnly(slotToSeconds(selectedOnsets[0].barIndex, selectedOnsets[0].bar_tick));
  renderHudOverlays();
  updatePlayhead();
  renderDrumStrip();
  ensureSlotVisible(selectionFocus.barIndex);
}

function mergeColumns(existing, incoming) {
  const conflicts = new Set();
  for (const lbl of incoming.labels || []) {
    for (const conflict of mutexMap[lbl] || []) conflicts.add(conflict);
  }
  const seen = new Set();
  const merged = [];
  for (const lbl of [...(existing.labels || []).filter((l) => !conflicts.has(l)), ...(incoming.labels || [])]) {
    if (!seen.has(lbl)) {
      seen.add(lbl);
      merged.push(lbl);
    }
  }
  existing.labels = merged.sort((a, b) => (kitOrder[a] ?? 999) - (kitOrder[b] ?? 999));
  existing.flam = Boolean(existing.flam || incoming.flam) && existing.labels.some((l) => kitById[l]?.allowFlam);
  existing.velocity = Math.max(existing.velocity ?? 95, incoming.velocity ?? 95);
  if (existing.origin !== 'model' && incoming.origin === 'model') {
    existing.id = incoming.id;
    existing.origin = incoming.origin;
    existing.source_time_seconds = incoming.source_time_seconds;
  }
}

function shiftSelectedOnsets(dir) {
  if (!ensureEditSelection()) return;
  let targets = [];
  if (selectedOnsets.length >= 2) {
    targets = getSelectedOnsetCols();
  } else {
    const col = findSelectedCol();
    if (!col) return;
    targets = [{ bar: rev.bars[selected.barIndex], col, barIndex: selected.barIndex, bar_tick: selected.bar_tick }];
  }
  if (!targets.length) return;

  const stepTk = SUBDIV_STEP_TICKS[activeSubdiv] || 120;
  const plan = [];
  for (const src of targets) {
    const dst = stepBarGrid(src.barIndex, src.bar_tick, dir, stepTk);
    if (!dst) return;
    plan.push({ src, dst });
  }

  const anchorAtEnd = (
    targets.length >= 2
    && selectionAnchor
    && selectionAnchor.barIndex === targets[targets.length - 1].barIndex
    && selectionAnchor.bar_tick === targets[targets.length - 1].bar_tick
  );

  pushUndo();
  const movedSet = new Set(targets.map((t) => t.col));
  const touchedBars = new Set();
  for (const t of targets) {
    touchedBars.add(t.barIndex);
  }
  for (const bIdx of touchedBars) {
    rev.bars[bIdx].events = (rev.bars[bIdx].events || []).filter((c) => !movedSet.has(c));
  }

  for (const { src, dst } of plan) {
    const dstBar = rev.bars[dst.barIndex];
    src.col.bar_tick = dst.bar_tick;
    const existing = (dstBar.events || []).find((c) => c.bar_tick === dst.bar_tick);
    if (existing) {
      mergeColumns(existing, src.col);
    } else {
      dstBar.events.push(src.col);
    }
    const barStep = SUBDIV_STEP_TICKS[dstBar.subdivision] || 120;
    if (dst.bar_tick % barStep !== 0) dstBar.subdivision = activeSubdiv;
    touchedBars.add(dst.barIndex);
  }
  for (const bIdx of touchedBars) {
    rev.bars[bIdx].events.sort((a, b) => a.bar_tick - b.bar_tick);
  }

  const hitSeen = new Set();
  const newHits = [];
  for (const { dst } of plan) {
    const key = `${dst.barIndex}:${dst.bar_tick}`;
    if (hitSeen.has(key)) continue;
    hitSeen.add(key);
    newHits.push({ barIndex: dst.barIndex, bar_tick: dst.bar_tick });
  }
  newHits.sort((a, b) => a.barIndex - b.barIndex || a.bar_tick - b.bar_tick);
  if (newHits.length === 1) {
    const h = newHits[0];
    clearMultiSelection();
    const m = measureByBar[h.barIndex];
    selected = {
      barIndex: h.barIndex,
      bar_tick: h.bar_tick,
      multirest: m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null,
    };
    seekAudioOnly(slotToSeconds(h.barIndex, h.bar_tick));
    ensureSlotVisible(h.barIndex);
  } else {
    selectedOnsets = newHits;
    selectionAnchor = { ...(anchorAtEnd ? newHits[newHits.length - 1] : newHits[0]) };
    selectionFocus = { ...(anchorAtEnd ? newHits[0] : newHits[newHits.length - 1]) };
    selected = { barIndex: newHits[0].barIndex, bar_tick: newHits[0].bar_tick, multirest: null };
    seekAudioOnly(slotToSeconds(newHits[0].barIndex, newHits[0].bar_tick));
    ensureSlotVisible(dir > 0 ? newHits[newHits.length - 1].barIndex : newHits[0].barIndex);
  }

  renderDrumStrip();
  updatePlayUi();
  updatePlayhead();
  refreshDiffAndSave();
}

function toggleLabelAtSelection(labelId) {
  if (!ensureEditSelection()) return;
  const multiCols = getSelectedOnsetCols();
  if (multiCols.length >= 2) {
    const common = commonLabelsForCols(multiCols);
    const removing = common.has(labelId);
    const conflicts = new Set(mutexMap[labelId] || []);
    pushUndo();
    for (const { bar, col } of multiCols) {
      if (removing) {
        col.labels = col.labels.filter((l) => l !== labelId);
      } else if (!col.labels.includes(labelId)) {
        col.labels = [...col.labels.filter((l) => !conflicts.has(l)), labelId]
          .sort((a, b) => (kitOrder[a] ?? 999) - (kitOrder[b] ?? 999));
      }
      if (!col.labels.length) {
        bar.events = bar.events.filter((c) => c !== col);
      } else if (!col.labels.some((l) => kitById[l]?.allowFlam)) {
        col.flam = false;
      }
    }
    pruneSelectedOnsets();
    renderDrumStrip();
    updatePlayUi();
    updatePlayhead();
    refreshDiffAndSave();
    return;
  }

  const bar = rev.bars[selected.barIndex];
  if (!bar) return;
  pushUndo();
  let col = bar.events.find((c) => c.bar_tick === selected.bar_tick);
  if (!col) {
    bar.subdivision = activeSubdiv;
    col = {
      id: `h-${selected.barIndex}-${selected.bar_tick}-${nextHumanSeq++}`,
      bar_tick: selected.bar_tick,
      labels: [labelId],
      flam: false,
      velocity: 100,
      origin: 'human',
      source_time_seconds: null,
      grid_time_seconds: null,
    };
    bar.events.push(col);
    bar.events.sort((a, b) => a.bar_tick - b.bar_tick);
  } else {
    const idx = col.labels.indexOf(labelId);
    if (idx >= 0) {
      col.labels = col.labels.filter((l) => l !== labelId);
    } else {
      const conflicts = new Set(mutexMap[labelId] || []);
      col.labels = [...col.labels.filter((l) => !conflicts.has(l)), labelId]
        .sort((a, b) => (kitOrder[a] ?? 999) - (kitOrder[b] ?? 999));
    }
    if (!col.labels.length) {
      bar.events = bar.events.filter((c) => c !== col);
    } else if (!col.labels.some((l) => kitById[l]?.allowFlam)) {
      col.flam = false;
    }
  }
  renderDrumStrip();
  updatePlayUi();
  updatePlayhead();
  refreshDiffAndSave();
}

function rebuildDrumStripButtons() {
  if (!rev?.kit) return;
  drumBtnById = new Map();
  coreKitIds = [];

  const coreHost = $('drum-core');
  const coreBtns = [];

  let coreIdx = 0;
  for (const spec of rev.kit) {
    if (spec.group !== 'core') continue;
    const name = lang === 'zh' ? spec.zh : spec.en;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'drum-pill';
    btn.dataset.drumId = spec.id;

    const labelSpan = document.createElement('span');
    labelSpan.textContent = name;
    btn.append(labelSpan);

    coreIdx += 1;
    coreKitIds.push(spec.id);
    if (coreIdx <= 10) {
      const keyLabel = coreIdx === 10 ? '0' : String(coreIdx);
      const keySpan = document.createElement('span');
      keySpan.className = 'drum-key';
      keySpan.textContent = keyLabel;
      btn.append(keySpan);
      btn.title = t('drumKeyTip', name, keyLabel);
    } else {
      btn.title = name;
    }

    btn.addEventListener('click', () => toggleLabelAtSelection(spec.id));
    drumBtnById.set(spec.id, btn);
    coreBtns.push(btn);
  }

  coreHost.replaceChildren(...coreBtns);
}

function renderDrumStrip() {
  const strip = $('drum-strip');
  if (!strip || !rev?.bars?.length) return;
  strip.setAttribute('aria-label', t('drumStripAria'));

  const flamBtn = $('drum-flam-btn');
  const clearBtn = $('drum-clear-btn');
  const flamLabel = t('flamShort');
  if (flamBtn.dataset.label !== flamLabel) {
    flamBtn.dataset.label = flamLabel;
    const lblSpan = document.createElement('span');
    lblSpan.textContent = flamLabel;
    const keySpan = document.createElement('span');
    keySpan.className = 'drum-key';
    keySpan.textContent = 'F';
    flamBtn.replaceChildren(lblSpan, keySpan);
  }
  flamBtn.title = t('flamTip');
  clearBtn.textContent = t('clearShort');
  clearBtn.title = t('clearTip');

  if (isPlaying()) {
    strip.classList.add('is-playing');
    flamBtn.disabled = false;
    flamBtn.setAttribute('aria-pressed', 'false');
    clearBtn.disabled = false;
    updateLiveMonitor();
    return;
  }

  strip.classList.remove('is-playing');
  const multiCols = getSelectedOnsetCols();
  const slotEl = $('drum-slot-label');
  if (multiCols.length >= 2) {
    slotEl.textContent = t('multiChoice', multiCols.length);
    slotEl.title = t('multiNavTip');
    const commonLabels = commonLabelsForCols(multiCols);
    for (const [id, btn] of drumBtnById.entries()) {
      btn.classList.remove('is-live');
      btn.classList.toggle('is-on', commonLabels.has(id));
    }
    const flamEligible = multiCols.filter(({ col }) => col.labels.some((l) => kitById[l]?.allowFlam));
    const allFlamOn = flamEligible.length > 0 && flamEligible.every(({ col }) => Boolean(col.flam));
    flamBtn.classList.remove('is-live');
    flamBtn.classList.toggle('is-on', allFlamOn);
    flamBtn.setAttribute('aria-pressed', String(allFlamOn));
    flamBtn.disabled = flamEligible.length === 0;
    clearBtn.disabled = false;
    return;
  }

  if (!selected) {
    const m = measureByBar[0];
    selected = {
      barIndex: 0,
      bar_tick: 0,
      multirest: m?.is_multirest ? { start: m.bar_start, end: m.bar_end } : null,
    };
  }
  const bar = rev.bars[selected.barIndex] || rev.bars[0];
  const col = findSelectedCol();
  slotEl.textContent = t('barChoice', bar.bar_number);
  slotEl.title = t('slotNavTip');

  const activeLabels = new Set(col ? col.labels : []);
  for (const [id, btn] of drumBtnById.entries()) {
    btn.classList.remove('is-live');
    btn.classList.toggle('is-on', activeLabels.has(id));
  }

  const allowFlam = Boolean(col && col.labels.some((l) => kitById[l]?.allowFlam));
  const flamOn = Boolean(col?.flam);
  flamBtn.classList.remove('is-live');
  flamBtn.classList.toggle('is-on', flamOn);
  flamBtn.setAttribute('aria-pressed', String(flamOn));
  flamBtn.disabled = !col || !allowFlam;
  clearBtn.disabled = !col;
}

const SUN_ICON = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
const MOON_ICON = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

function effectiveTheme() {
  return themePref === 'light' || themePref === 'dark'
    ? themePref
    : (themeQuery?.matches ? 'dark' : 'light');
}

function renderThemeBtn() {
  const btn = $('theme-btn');
  if (!btn) return;
  const isDark = effectiveTheme() === 'dark';
  btn.innerHTML = isDark ? SUN_ICON : MOON_ICON;
  const tip = isDark ? t('themeLightTip') : t('themeDarkTip');
  btn.title = tip;
  btn.setAttribute('aria-label', tip);
}

function applyTheme(nextPref, { persist = false } = {}) {
  themePref = nextPref === 'light' || nextPref === 'dark' ? nextPref : null;
  if (themePref) {
    document.documentElement.dataset.theme = themePref;
    if (persist) store.set('theme', themePref);
  } else {
    delete document.documentElement.dataset.theme;
  }
  renderThemeBtn();
}

function toggleTheme() {
  applyTheme(effectiveTheme() === 'dark' ? 'light' : 'dark', { persist: true });
}

function renderFollowBtn() {
  const btn = $('follow-btn');
  if (!btn) return;
  const isPaused = autoFollow && followPausedByScroll;
  btn.textContent = t('follow');
  btn.classList.toggle('is-active', autoFollow && !isPaused);
  btn.classList.toggle('is-paused', isPaused);
  btn.setAttribute('aria-pressed', String(autoFollow));
  btn.title = isPaused ? t('followTipPaused') : (autoFollow ? t('followTipOn') : t('followTipOff'));
}

function toggleAutoFollow() {
  if (autoFollow && followPausedByScroll) {
    followPausedByScroll = false;
    lastFollowedSystemKey = null;
    renderFollowBtn();
    if (isPlaying()) updatePlayhead({ follow: true, forceFollow: true });
    return;
  }
  autoFollow = !autoFollow;
  store.set('autoFollow', autoFollow ? '1' : '0');
  followPausedByScroll = false;
  lastFollowedSystemKey = null;
  renderFollowBtn();
  if (autoFollow && isPlaying()) updatePlayhead({ follow: true, forceFollow: true });
}

function renderControls() {
  const loader = $('viewer-loading');
  if (loader && !loader.hidden) loader.textContent = t('loadingScore');
  if (!rev) return;
  $('song-title').textContent = rev.title || rev.name || '';
  document.title = `${rev.title || rev.name || 'Revise'} · AutoDrum`;
  $('track-mix').textContent = t('mix');
  $('track-drums').textContent = t('drums');
  $('track-mix').hidden = !rev.audio.mix;
  $('track-mix').classList.toggle('is-active', activeTrack === 'mix');
  $('track-drums').classList.toggle('is-active', activeTrack === 'drums');
  for (const btn of document.querySelectorAll('#speed-seg button')) {
    btn.classList.toggle('is-active', Number(btn.dataset.speed) === playbackRate);
  }
  $('zoom-overview').textContent = t('overview');
  renderFollowBtn();
  for (const btn of document.querySelectorAll('#subdiv-seg button')) {
    const sv = Number(btn.dataset.subdiv);
    btn.textContent = t('subdivLabels')[sv] || String(sv);
    btn.title = t('subdivTips')[sv] || '';
    btn.classList.toggle('is-active', sv === activeSubdiv);
  }
  $('undo-btn').textContent = t('undo');
  $('redo-btn').textContent = t('redo');
  $('reset-breaks-btn').textContent = t('resetBreaks');
  $('guide-btn').textContent = t('guideBtn');
  $('guide-btn').title = t('guideTip');
  $('export-btn').textContent = t('exportBtn');
  $('lang-btn').textContent = lang === 'zh' ? 'EN' : '中文';
  renderThemeBtn();
  if (!$('export-modal').hidden) renderExportModalLabels();
  if (!$('guide-modal').hidden) renderGuideModal();
  const titleInp = document.querySelector('.sheet-title-input');
  if (titleInp && document.activeElement !== titleInp) {
    titleInp.value = rev.title || '';
    titleInp.placeholder = t('titlePlaceholder');
    titleInp.setAttribute('aria-label', t('titleAria'));
  }
  const bylineInp = document.querySelector('.sheet-byline-input');
  if (bylineInp && document.activeElement !== bylineInp) {
    bylineInp.value = rev.byline || '';
    bylineInp.placeholder = t('bylinePlaceholder');
    bylineInp.setAttribute('aria-label', t('bylineAria'));
  }
  renderDiffBadge();
  updatePlayUi();
}

// Actions & Modal ------------------------------------------------------------------------------

async function syncPendingDraft() {
  if (saveTimer || saveRetryTimer || draftDirty) {
    await flushDraft();
  } else if (syncPromise) {
    await syncPromise;
  }
}

function renderExportModalLabels() {
  $('modal-title').textContent = t('modalTitle');
  $('modal-saveto-label').textContent = t('modalSaveTo');
  $('modal-outdir').textContent = rev?.out_dir || '';
  $('modal-outdir-line').hidden = Boolean(rev?.hosted) || !rev?.out_dir;
  $('modal-purposes-label').textContent = t('modalPurposes');
  $('purpose-read-label').textContent = t('purposeRead');
  $('purpose-edit-label').textContent = t('purposeEdit');
  $('purpose-daw-label').textContent = t('purposeDaw');
  $('purpose-dev-label').textContent = t('purposeDev');
  $('modal-video-label').textContent = t('modalVideoSection');
  $('video-full-label').textContent = t('videoFullLabel');
  $('video-full-hint').textContent = t('videoFullHint');
  $('video-strip-label').textContent = t('videoStripLabel');
  const vCap = rev?.video || {};
  const canStrip = Boolean(vCap.available || vCap.can_fetch);
  $('video-strip-hint').textContent = vCap.available
    ? t('videoStripHintLocal')
    : (vCap.can_fetch ? t('videoStripHintFetch') : t('videoStripHintUnavailable'));
  const hasAnyAudio = Boolean(rev?.audio?.mix || rev?.audio?.drums);
  $('video-full-cb').disabled = !hasAnyAudio;
  $('video-full-wrap').classList.toggle('is-disabled', !hasAnyAudio);
  $('video-strip-cb').disabled = !canStrip;
  $('video-strip-wrap').classList.toggle('is-disabled', !canStrip);
  if (!canStrip) $('video-strip-cb').checked = false;
  $('video-track-label').textContent = t('videoTrackLabel');
  $('video-track-mix').textContent = t('mix');
  $('video-track-drums').textContent = t('drums');
  $('video-track-mix').disabled = !rev?.audio?.mix;
  $('video-track-drums').disabled = !rev?.audio?.drums;
  for (const btn of document.querySelectorAll('#video-track-seg button')) {
    btn.classList.toggle('is-active', btn.dataset.videoTrack === videoAudioTrack);
  }
  $('video-res-label').textContent = t('videoResLabel');
  for (const btn of document.querySelectorAll('#video-res-seg button')) {
    btn.classList.toggle('is-active', btn.dataset.videoRes === videoResolution);
  }
  const anyVideoChecked = [...document.querySelectorAll('input[name="export-video"]:checked')].length > 0;
  $('modal-video-opts').hidden = !anyVideoChecked;
  $('modal-contrib-label').textContent = t('modalContribOpt');
  $('modal-privacy').textContent = t('modalPrivacy');
  $('modal-all-verified-label').textContent = t('modalAllVerified');
  $('modal-user-label').textContent = t('modalUserLabel');
  $('contrib-user').placeholder = t('modalUserHint');
  $('modal-export').textContent = t('modalExport');
  $('modal-score-label').textContent = t('modalScoreLabel');
  $('modal-contrib-res-label').textContent = t('modalContribLabel');
  $('modal-score-reveal').textContent = t('reveal');

  const diff = computeClientDiff();
  const parts = [];
  if (diff.modified) parts.push(t('diffModified', diff.modified));
  if (diff.added) parts.push(t('diffAdded', diff.added));
  if (diff.deleted) parts.push(t('diffDeleted', diff.deleted));
  if (diff.layout_changed) parts.push(t('layoutChanged'));
  if (diff.meta_changed) parts.push(t('metaChanged'));
  $('modal-summary').textContent = parts.length ? parts.join(' · ') : t('noChanges');
}

function renderGuideModal() {
  $('guide-title').textContent = t('guideTitle');
  const body = $('guide-body');
  const sectionNodes = [];
  for (const section of t('guideSections')) {
    const secEl = document.createElement('section');
    secEl.className = 'guide-section';
    const heading = document.createElement('div');
    heading.className = 'guide-section-title';
    heading.textContent = section.title;
    secEl.append(heading);

    const list = document.createElement('dl');
    list.className = 'guide-list';
    for (const item of section.items) {
      const dt = document.createElement('dt');
      dt.className = 'guide-key';
      item.keys.forEach((keyLabel, idx) => {
        if (idx > 0) {
          const sep = document.createElement('span');
          sep.className = 'guide-sep';
          sep.textContent = '/';
          dt.append(sep);
        }
        const kbd = document.createElement('kbd');
        kbd.className = 'guide-kbd';
        kbd.textContent = keyLabel;
        dt.append(kbd);
      });
      const dd = document.createElement('dd');
      dd.className = 'guide-desc';
      dd.textContent = item.desc;
      list.append(dt, dd);
    }
    secEl.append(list);
    sectionNodes.push(secEl);
  }
  body.replaceChildren(...sectionNodes);
}

function openGuideModal() {
  if ($('export-modal')) $('export-modal').hidden = true;
  renderGuideModal();
  $('guide-modal').hidden = false;
}

function closeGuideModal() {
  $('guide-modal').hidden = true;
}

function openExportModal() {
  if ($('guide-modal')) $('guide-modal').hidden = true;
  const active = new Set(rev?.purposes?.length ? rev.purposes : ['read']);
  for (const cb of document.querySelectorAll('input[name="export-purpose"]')) {
    cb.checked = active.has(cb.value);
  }
  for (const cb of document.querySelectorAll('input[name="export-video"]')) {
    cb.checked = false;
  }
  videoAudioTrack = (activeTrack === 'drums' && rev?.audio?.drums)
    ? 'drums'
    : (rev?.audio?.mix ? 'mix' : 'drums');
  videoResolution = rev?.hosted ? '720p' : (store.get('videoRes') || '1080p');
  if (videoResolution !== '720p' && videoResolution !== '1080p') videoResolution = '1080p';
  const contribCb = $('export-contrib-cb');
  contribCb.checked = false;
  $('contrib-all-verified-cb').checked = false;
  $('modal-contrib-fields').hidden = true;
  $('contrib-user').value = store.get('contrib_user') || '';
  $('modal-status').textContent = '';
  $('modal-status').classList.remove('error');
  $('modal-result').hidden = true;
  $('modal-score-result').hidden = true;
  $('modal-score-links').replaceChildren();
  $('modal-score-links').hidden = true;
  $('modal-video-result').hidden = true;
  $('modal-video-res-list').replaceChildren();
  $('modal-contrib-result').hidden = true;
  $('modal-reveal-block').hidden = true;
  renderExportModalLabels();
  $('export-modal').hidden = false;
}

function triggerBrowserDownload(url) {
  const a = document.createElement('a');
  a.href = url;
  a.setAttribute('download', '');
  a.hidden = true;
  document.body.append(a);
  a.click();
  a.remove();
}

function hostedScoreDownloadLinks(res) {
  const baseUrl = res?.download_url || '';
  const rawList = Array.isArray(res?.download_files) && res.download_files.length
    ? res.download_files
    : (Array.isArray(res?.files) ? res.files : []).map((name) => ({
      name,
      url: baseUrl ? `${baseUrl}?file=${encodeURIComponent(String(name || ''))}` : '',
    }));
  const nonVideo = [];
  for (const entry of rawList) {
    const name = String(entry?.name || '');
    const ext = name.split('.').pop().toLowerCase();
    if (!name || ext === 'mp4') continue;
    nonVideo.push({ entry, ext });
  }
  const byExt = new Map();
  for (const { entry, ext } of nonVideo) {
    if (!byExt.has(ext)) byExt.set(ext, []);
    byExt.get(ext).push(entry);
  }
  const items = [];
  for (const [ext, group] of byExt.entries()) {
    items.push({
      label: FORMATS[ext] || ext.toUpperCase(),
      url: (group.length > 1 && baseUrl)
        ? `${baseUrl}?ext=${encodeURIComponent(ext)}`
        : String(group[0]?.url || ''),
    });
  }
  return { showAllZip: nonVideo.length > 1, items };
}

function scoreFormatLabels(files) {
  const seen = new Set();
  const labels = [];
  for (const raw of Array.isArray(files) ? files : []) {
    const name = String(raw || '');
    const dot = name.lastIndexOf('.');
    if (dot < 0) continue;
    const ext = name.slice(dot + 1).toLowerCase();
    if (!ext || ext === 'mp4' || seen.has(ext)) continue;
    seen.add(ext);
    labels.push(FORMATS[ext] || ext.toUpperCase());
  }
  return labels;
}

async function runUnifiedExport() {
  const btn = $('modal-export');
  const statusEl = $('modal-status');
  const purposes = [...document.querySelectorAll('input[name="export-purpose"]:checked')]
    .map((el) => el.value);
  const videoModes = [...document.querySelectorAll('input[name="export-video"]:checked')]
    .map((el) => el.value);
  const includeContrib = $('export-contrib-cb').checked;

  statusEl.classList.remove('error');
  if (!purposes.length && !videoModes.length && !includeContrib) {
    statusEl.textContent = t('modalNothingSelected');
    statusEl.classList.add('error');
    return;
  }

  btn.disabled = true;
  $('modal-result').hidden = true;
  $('modal-score-result').hidden = true;
  $('modal-score-links').replaceChildren();
  $('modal-score-links').hidden = true;
  $('modal-video-result').hidden = true;
  $('modal-video-res-list').replaceChildren();
  $('modal-contrib-result').hidden = true;
  $('modal-reveal-block').hidden = true;

  let activeContext = 'draft';
  let pendingAutoDownloadUrl = '';
  let localRevealPath = '';
  const updateLocalReveal = (path) => {
    if (rev?.hosted || !path || localRevealPath) return;
    localRevealPath = path;
    const revealBtn = $('modal-score-reveal');
    revealBtn.hidden = false;
    revealBtn.onclick = () => revealPathInHost(localRevealPath, (msg, isError) => {
      statusEl.textContent = isError ? formatUserError(msg, { context: 'reveal' }) : msg;
      statusEl.classList.toggle('error', isError);
    });
    $('modal-reveal-block').hidden = false;
  };
  try {
    await syncPendingDraft();
    const payload = buildDraftPayload();

    if (purposes.length > 0) {
      activeContext = 'engrave';
      statusEl.textContent = t('modalExportingScore');
      const res = await api(
        'POST',
        `/api/revise/${encodeURIComponent(JOB_ID)}/engrave`,
        JSON.stringify({ ...payload, purposes }),
        { 'Content-Type': 'application/json' },
        { context: 'engrave' },
      );
      if (rev && Array.isArray(res.purposes)) rev.purposes = res.purposes;
      if (res.render) {
        await preloadRender(res.render);
        applyRenderUpdate(res.render, JSON.parse(JSON.stringify(rev.bars)));
      }
      const dlEl = $('modal-score-download');
      const linksEl = $('modal-score-links');
      const pathEl = $('modal-score-path');
      if (rev?.hosted) {
        const { showAllZip, items } = hostedScoreDownloadLinks(res);
        pathEl.textContent = '';
        pathEl.hidden = true;
        $('modal-score-reveal').hidden = true;
        $('modal-reveal-block').hidden = true;
        if (showAllZip) {
          const dlUrl = withSessionQuery(res.download_url || res.primary_download_url || '');
          dlEl.href = dlUrl || '#';
          dlEl.setAttribute('download', '');
          dlEl.textContent = t('modalDownloadZip');
          dlEl.hidden = !dlUrl;
          const linkNodes = items.map((item) => {
            const a = document.createElement('a');
            a.className = 'plain-link';
            a.href = withSessionQuery(item.url || '#');
            a.setAttribute('download', '');
            a.textContent = item.label;
            return a;
          });
          linksEl.replaceChildren(...linkNodes);
          linksEl.hidden = linkNodes.length === 0;
          if (dlUrl && !videoModes.length) pendingAutoDownloadUrl = dlUrl;
        } else {
          const singleItem = items[0] || null;
          const singleUrl = withSessionQuery(
            singleItem?.url || res.primary_download_url || res.download_url || '',
          );
          dlEl.href = singleUrl || '#';
          dlEl.setAttribute('download', '');
          dlEl.textContent = singleItem ? `${t('modalDownload')} (${singleItem.label})` : t('modalDownload');
          dlEl.hidden = !singleUrl;
          linksEl.replaceChildren();
          linksEl.hidden = true;
          if (singleUrl && !videoModes.length) pendingAutoDownloadUrl = singleUrl;
        }
      } else {
        const labels = scoreFormatLabels(res.files);
        const text = labels.length ? labels.join(' · ') : (res.path || rev?.out_dir || '');
        pathEl.textContent = text;
        pathEl.hidden = !text;
        updateLocalReveal(res.path || '');
        linksEl.replaceChildren();
        linksEl.hidden = true;
        dlEl.hidden = true;
      }
      const warnText = res.warning ? formatUserError(res.warning, { context: 'engrave' }) : '';
      $('modal-score-warn').textContent = warnText;
      $('modal-score-warn').hidden = !warnText;
      $('modal-score-result').hidden = false;
      // Show already-completed score output immediately so a subsequent failure won't hide it.
      $('modal-result').hidden = false;
    }

    if (videoModes.length > 0) {
      activeContext = 'video';
      statusEl.textContent = t('modalVideoEngraving');
      const vres = await apiStream(
        'POST',
        `/api/revise/${encodeURIComponent(JOB_ID)}/video`,
        JSON.stringify({
          ...payload,
          modes: videoModes,
          audio_track: videoAudioTrack,
          resolution: videoResolution,
        }),
        { 'Content-Type': 'application/json' },
        {
          context: 'video',
          onEvent: (ev) => {
            if (!ev || ev.type !== 'progress') return;
            if (ev.phase === 'queued') {
              statusEl.textContent = t('modalVideoQueued');
            } else if (ev.phase === 'fetching_video') {
              statusEl.textContent = t('modalVideoFetching');
            } else if (ev.phase === 'engraving_score') {
              statusEl.textContent = t('modalVideoEngraving');
            } else if (ev.phase === 'rendering_full_score' || ev.phase === 'rendering_video_strip') {
              const pct = Number(ev.percent) || 0;
              if (pct >= 99) {
                statusEl.textContent = t('modalVideoFinalizing');
              } else {
                const modeLabel = ev.phase === 'rendering_video_strip'
                  ? t('videoStripLabel')
                  : t('videoFullLabel');
                statusEl.textContent = t('modalVideoRendering', modeLabel, pct);
              }
            }
          },
        },
      );
      if (rev && vres.video) {
        rev.video = vres.video;
        renderExportModalLabels();
      }
      const listEl = $('modal-video-res-list');
      const rowNodes = [];
      const items = Array.isArray(vres.videos) ? vres.videos : [];
      for (const item of items) {
        const line = document.createElement('div');
        line.className = 'modal-result-line';
        const lbl = document.createElement('span');
        lbl.className = 'modal-label';
        lbl.textContent = item.mode === 'video_strip' ? t('videoStripLabel') : t('videoFullLabel');
        if (rev?.hosted) {
          line.append(lbl);
          if (item.download_url) {
            const itemDlUrl = withSessionQuery(item.download_url);
            const link = document.createElement('a');
            link.className = 'plain-link';
            link.href = itemDlUrl;
            link.setAttribute('download', '');
            link.textContent = t('modalVideoDownload');
            line.append(link);
          }
          if (item.size_bytes) {
            const sizeEl = document.createElement('span');
            sizeEl.className = 'note';
            sizeEl.textContent = `(${megabytes(item.size_bytes)})`;
            line.append(sizeEl);
          }
        } else {
          const metaEl = document.createElement('span');
          metaEl.textContent = item.size_bytes ? `MP4 (${megabytes(item.size_bytes)})` : 'MP4';
          line.append(lbl, metaEl);
          updateLocalReveal(item.path || '');
        }
        rowNodes.push(line);
      }
      listEl.replaceChildren(...rowNodes);
      $('modal-video-result').hidden = rowNodes.length === 0;
      $('modal-result').hidden = false;
      if (rev?.hosted && items.length === 1 && !purposes.length && items[0].download_url) {
        pendingAutoDownloadUrl = withSessionQuery(items[0].download_url);
      }
    }

    if (includeContrib) {
      activeContext = 'contrib';
      statusEl.textContent = t('modalExportingContrib');
      const allBarsVerified = $('contrib-all-verified-cb').checked;
      const contributor = $('contrib-user').value.trim();
      store.set('contrib_user', contributor);
      const zres = await apiStream(
        'POST',
        `/api/revise/${encodeURIComponent(JOB_ID)}/contrib`,
        JSON.stringify({ ...payload, contributor, all_bars_verified: allBarsVerified }),
        { 'Content-Type': 'application/json' },
        {
          context: 'contrib',
          onEvent: (ev) => {
            if (!ev || ev.type !== 'progress') return;
            if (ev.phase === 'packing') {
              statusEl.textContent = t('modalPackingContrib');
            } else if (
              (ev.phase === 'uploading' || ev.phase === 'finalizing')
              && Number(ev.total_bytes) > 0
            ) {
              statusEl.textContent = t(
                'modalExportingContribProgress',
                ev.sent_bytes,
                ev.total_bytes,
                ev.phase === 'finalizing',
              );
            } else {
              statusEl.textContent = t('modalExportingContrib');
            }
          },
        },
      );
      $('modal-contrib-msg').textContent = t('modalContribDone', zres.id);
      $('modal-contrib-size').textContent = `(${megabytes(zres.size_bytes)})`;
      $('modal-contrib-result').hidden = false;
      $('modal-result').hidden = false;
    }

    statusEl.textContent = t('modalDone');
    if (pendingAutoDownloadUrl) triggerBrowserDownload(pendingAutoDownloadUrl);
  } catch (err) {
    statusEl.textContent = formatUserError(err, { context: activeContext });
    statusEl.classList.add('error');
  } finally {
    btn.disabled = false;
  }
}

// Bootstrap & Listeners ------------------------------------------------------------------------

function bindEvents() {
  const brandLink = document.querySelector('#rev-header .brand');
  if (brandLink && SESSION) {
    brandLink.href = withSessionQuery('/');
  }
  $('play-btn').addEventListener('click', togglePlay);
  $('track-mix').addEventListener('click', () => switchTrack('mix'));
  $('track-drums').addEventListener('click', () => switchTrack('drums'));
  for (const btn of document.querySelectorAll('#speed-seg button')) {
    btn.addEventListener('click', () => setSpeed(Number(btn.dataset.speed)));
  }
  $('zoom-out').addEventListener('click', () => setZoom(zoom - 0.12));
  $('zoom-in').addEventListener('click', () => setZoom(zoom + 0.12));
  $('zoom-reset').addEventListener('click', resetZoomToDefault);
  $('zoom-overview').addEventListener('click', fitOverviewZoom);
  let lastViewportWidth = window.innerWidth;
  window.addEventListener('resize', () => {
    if (window.innerWidth === lastViewportWidth) return;
    lastViewportWidth = window.innerWidth;
    if (!userAdjustedZoom) {
      setZoom(defaultPageZoom(), { user: false });
    }
  });
  $('follow-btn')?.addEventListener('click', toggleAutoFollow);
  window.addEventListener('wheel', (event) => {
    if (event.ctrlKey || event.metaKey) return;
    if (
      isPlaying()
      && autoFollow
      && !followPausedByScroll
      && (Math.abs(event.deltaY) >= 4 || Math.abs(event.deltaX) >= 4)
    ) {
      followPausedByScroll = true;
      renderFollowBtn();
    }
  }, { passive: true });
  window.addEventListener('touchmove', () => {
    if (isPlaying() && autoFollow && !followPausedByScroll) {
      followPausedByScroll = true;
      renderFollowBtn();
    }
  }, { passive: true });
  for (const btn of document.querySelectorAll('#subdiv-seg button')) {
    btn.addEventListener('click', () => {
      const next = Number(btn.dataset.subdiv);
      if (!SUBDIV_STEP_TICKS[next] || next === activeSubdiv) return;
      activeSubdiv = next;
      store.set('subdiv', String(next));
      renderControls();
      renderHudOverlays();
      renderDrumStrip();
    });
  }
  $('viewer').addEventListener('wheel', (event) => {
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      setZoom(zoom + (event.deltaY < 0 ? 0.08 : -0.08));
    }
  }, { passive: false });

  $('viewer').addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'touch' || e.button !== 0 || e.shiftKey || !rev?.bars?.length || !$('export-modal').hidden) return;
    if (e.target.closest('input, textarea, button, a, select, label')) return;
    const viewer = $('viewer');
    const vRect = viewer.getBoundingClientRect();
    if (e.clientX >= vRect.left + viewer.clientWidth || e.clientY >= vRect.top + viewer.clientHeight) {
      return;
    }
    const startX = e.clientX - vRect.left - viewer.clientLeft + viewer.scrollLeft;
    const startY = e.clientY - vRect.top - viewer.clientTop + viewer.scrollTop;
    marqueeDrag = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startX,
      startY,
      active: false,
      previewOnsets: [],
    };
  });

  window.addEventListener('pointermove', (e) => {
    if (!marqueeDrag || e.pointerId !== marqueeDrag.pointerId) return;
    if (!marqueeDrag.active) {
      if (Math.hypot(e.clientX - marqueeDrag.startClientX, e.clientY - marqueeDrag.startClientY) < 5) {
        return;
      }
      marqueeDrag.active = true;
      document.body.classList.add('is-marquee');
      if (isPlaying()) {
        stopPlayLoop();
        skipPauseSnap = true;
        activeAudio().pause();
      }
    }
    const viewer = $('viewer');
    const box = $('marquee-box');
    const vRect = viewer.getBoundingClientRect();
    const rawX = e.clientX - vRect.left - viewer.clientLeft + viewer.scrollLeft;
    const rawY = e.clientY - vRect.top - viewer.clientTop + viewer.scrollTop;
    const curX = Math.max(0, Math.min(viewer.scrollWidth, rawX));
    const curY = Math.max(0, Math.min(viewer.scrollHeight, rawY));
    const minX = Math.min(marqueeDrag.startX, curX);
    const maxX = Math.max(marqueeDrag.startX, curX);
    const minY = Math.min(marqueeDrag.startY, curY);
    const maxY = Math.max(marqueeDrag.startY, curY);
    box.style.left = `${minX}px`;
    box.style.top = `${minY}px`;
    box.style.width = `${maxX - minX}px`;
    box.style.height = `${maxY - minY}px`;
    box.hidden = false;
    marqueeDrag.previewOnsets = collectOnsetsInViewerRect(minX, minY, maxX, maxY);
    renderHudOverlays();
  });

  function finishMarqueeDrag(e, cancelled = false) {
    if (!marqueeDrag || e.pointerId !== marqueeDrag.pointerId) return;
    const drag = marqueeDrag;
    marqueeDrag = null;
    $('marquee-box').hidden = true;
    document.body.classList.remove('is-marquee');
    if (!drag.active) return;

    suppressNextClick = true;
    window.setTimeout(() => { suppressNextClick = false; }, 0);
    if (cancelled) {
      renderHudOverlays();
      return;
    }
    const hits = drag.previewOnsets || [];
    if (hits.length === 1) {
      selectSlot(hits[0].barIndex, hits[0].bar_tick);
    } else if (hits.length >= 2) {
      selectedOnsets = hits;
      selectionAnchor = { ...hits[0] };
      selectionFocus = { ...hits[hits.length - 1] };
      selected = { barIndex: hits[0].barIndex, bar_tick: hits[0].bar_tick, multirest: null };
      seekAudioOnly(slotToSeconds(hits[0].barIndex, hits[0].bar_tick));
      renderHudOverlays();
      updatePlayhead();
      renderDrumStrip();
    } else {
      clearMultiSelection();
      renderHudOverlays();
      renderDrumStrip();
    }
  }

  window.addEventListener('pointerup', (e) => finishMarqueeDrag(e, false));
  window.addEventListener('pointercancel', (e) => finishMarqueeDrag(e, true));

  $('viewer').addEventListener('click', (e) => {
    if (suppressNextClick || e.shiftKey || !selectedOnsets.length) return;
    if (e.target.closest('.hud-measure-hit, input, textarea, button, a')) return;
    clearMultiSelection();
    renderHudOverlays();
    renderDrumStrip();
  });

  $('undo-btn').addEventListener('click', undo);
  $('redo-btn').addEventListener('click', redo);
  $('reset-breaks-btn').addEventListener('click', () => {
    if (!rev || rev.system_breaks === null) return;
    pushUndo();
    rev.system_breaks = null;
    refreshDiffAndSave({ immediate: true });
  });
  $('guide-btn').addEventListener('click', openGuideModal);
  $('guide-close').addEventListener('click', closeGuideModal);
  $('guide-modal').addEventListener('click', (e) => {
    if (e.target === $('guide-modal')) closeGuideModal();
  });
  $('export-btn').addEventListener('click', openExportModal);
  $('lang-btn').addEventListener('click', () => {
    lang = lang === 'zh' ? 'en' : 'zh';
    store.set('lang', lang);
    renderControls();
    rebuildDrumStripButtons();
    renderDrumStrip();
  });
  $('theme-btn').addEventListener('click', toggleTheme);
  window.addEventListener('storage', (event) => {
    if (event.key === 'theme') {
      applyTheme(event.newValue === 'light' || event.newValue === 'dark' ? event.newValue : null);
    }
  });
  themeQuery?.addEventListener?.('change', () => {
    if (!themePref) renderThemeBtn();
  });

  $('drum-flam-btn').addEventListener('click', () => {
    if (!ensureEditSelection()) return;
    const multiCols = getSelectedOnsetCols();
    if (multiCols.length >= 2) {
      const flamEligible = multiCols.filter(({ col }) => col.labels.some((l) => kitById[l]?.allowFlam));
      if (!flamEligible.length) {
        renderDrumStrip();
        renderHudOverlays();
        updatePlayUi();
        updatePlayhead();
        return;
      }
      const nextFlam = !flamEligible.every(({ col }) => Boolean(col.flam));
      pushUndo();
      for (const { col } of flamEligible) col.flam = nextFlam;
      renderDrumStrip();
      updatePlayUi();
      updatePlayhead();
      refreshDiffAndSave();
      return;
    }

    const col = findSelectedCol();
    const allowFlam = Boolean(col && col.labels.some((l) => kitById[l]?.allowFlam));
    if (!col || !allowFlam) {
      renderDrumStrip();
      renderHudOverlays();
      updatePlayUi();
      updatePlayhead();
      return;
    }
    pushUndo();
    col.flam = !col.flam;
    renderDrumStrip();
    updatePlayUi();
    updatePlayhead();
    refreshDiffAndSave();
  });
  $('drum-clear-btn').addEventListener('click', () => {
    if (!ensureEditSelection()) return;
    const multiCols = getSelectedOnsetCols();
    if (multiCols.length >= 2) {
      const ticksByBar = new Map();
      for (const item of multiCols) {
        let set = ticksByBar.get(item.barIndex);
        if (!set) {
          set = new Set();
          ticksByBar.set(item.barIndex, set);
        }
        set.add(item.bar_tick);
      }
      pushUndo();
      for (const [bIdx, ticks] of ticksByBar.entries()) {
        const b = rev.bars[bIdx];
        if (b?.events) b.events = b.events.filter((c) => !ticks.has(c.bar_tick));
      }
      selected = { barIndex: multiCols[0].barIndex, bar_tick: multiCols[0].bar_tick, multirest: null };
      clearMultiSelection();
      renderDrumStrip();
      updatePlayUi();
      updatePlayhead();
      refreshDiffAndSave();
      return;
    }

    const bar = rev.bars[selected.barIndex];
    if (!bar?.events?.some((c) => c.bar_tick === selected.bar_tick)) {
      renderDrumStrip();
      renderHudOverlays();
      updatePlayUi();
      updatePlayhead();
      return;
    }
    pushUndo();
    bar.events = bar.events.filter((c) => c.bar_tick !== selected.bar_tick);
    renderDrumStrip();
    updatePlayUi();
    updatePlayhead();
    refreshDiffAndSave();
  });

  for (const cb of document.querySelectorAll('input[name="export-video"]')) {
    cb.addEventListener('change', () => {
      const anyChecked = [...document.querySelectorAll('input[name="export-video"]:checked')].length > 0;
      $('modal-video-opts').hidden = !anyChecked;
    });
  }
  for (const btn of document.querySelectorAll('#video-track-seg button')) {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      videoAudioTrack = btn.dataset.videoTrack;
      renderExportModalLabels();
    });
  }
  for (const btn of document.querySelectorAll('#video-res-seg button')) {
    btn.addEventListener('click', () => {
      videoResolution = btn.dataset.videoRes;
      if (!rev?.hosted) store.set('videoRes', videoResolution);
      renderExportModalLabels();
    });
  }
  $('export-contrib-cb').addEventListener('change', (e) => {
    $('modal-contrib-fields').hidden = !e.target.checked;
  });
  $('modal-close').addEventListener('click', () => { $('export-modal').hidden = true; });
  $('export-modal').addEventListener('click', (e) => {
    if (e.target === $('export-modal')) $('export-modal').hidden = true;
  });
  $('modal-export').addEventListener('click', runUnifiedExport);

  document.addEventListener('keydown', (e) => {
    const tag = e.target?.tagName;
    const typing = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT';
    if (e.key === 'Escape') {
      if (!$('guide-modal').hidden) {
        closeGuideModal();
        return;
      }
      if (!$('export-modal').hidden) {
        $('export-modal').hidden = true;
        return;
      }
      if (selectedOnsets.length) {
        clearMultiSelection();
        renderHudOverlays();
        renderDrumStrip();
      }
      return;
    }
    if (typing || !$('export-modal').hidden) return;
    if ((e.key === '?' || e.key === '？') && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      if ($('guide-modal').hidden) openGuideModal();
      else closeGuideModal();
      return;
    }
    if (!$('guide-modal').hidden) return;
    const navDir = (
      e.key === 'ArrowRight' || e.code === 'Period' || e.key === '.' || e.key === '。'
        ? 1
        : (e.key === 'ArrowLeft' || e.code === 'Comma' || e.key === ',' || e.key === '，'
          ? -1
          : 0)
    );
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlay();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      if (e.shiftKey) redo();
      else undo();
    } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'y') {
      e.preventDefault();
      redo();
    } else if (navDir !== 0) {
      const dir = navDir;
      if (e.altKey && !e.metaKey && !e.ctrlKey && !e.shiftKey) {
        e.preventDefault();
        shiftSelectedOnsets(dir);
      } else if (e.shiftKey && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        extendOnsetRangeSelection(dir);
      } else if ((e.metaKey || e.ctrlKey) && !e.shiftKey && !e.altKey) {
        e.preventDefault();
        stepSelection(dir, { jumpToEvent: true });
      } else if (!e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) {
        e.preventDefault();
        stepSelection(dir, { jumpToEvent: false });
      }
    } else if (/^Digit([0-9])$/.test(e.code) && !e.metaKey && !e.ctrlKey && !e.altKey) {
      const digit = Number(e.code.slice(5));
      const idx = digit === 0 ? 9 : digit - 1;
      const id = coreKitIds[idx];
      if (id) {
        e.preventDefault();
        toggleLabelAtSelection(id);
      }
    } else if (e.code === 'KeyF' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      $('drum-flam-btn').click();
    } else if ((e.key === 'Delete' || e.key === 'Backspace') && (selected || selectedOnsets.length)) {
      e.preventDefault();
      $('drum-clear-btn').click();
    } else if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !$('batch-bar').hidden) {
      e.preventDefault();
      $('batch-approve-btn').click();
    } else if (e.key === 'PageUp' || e.key === 'PageDown' || e.key === 'Home' || e.key === 'End') {
      if (isPlaying() && autoFollow && !followPausedByScroll) {
        followPausedByScroll = true;
        renderFollowBtn();
      }
    }
  });

  for (const a of [$('audio-mix'), $('audio-drums')]) {
    a.addEventListener('timeupdate', () => {
      if (a !== activeAudio() || isPlaying()) return;
      updatePlayUi();
      updatePlayhead();
    });
    a.addEventListener('play', () => {
      if (a !== activeAudio()) return;
      followPausedByScroll = false;
      lastFollowedSystemKey = null;
      renderFollowBtn();
      updatePlayUi();
      startPlayLoop();
      updatePlayhead({ follow: true, forceFollow: true });
      renderDrumStrip();
    });
    a.addEventListener('pause', () => {
      if (a !== activeAudio()) return;
      stopPlayLoop();
      followPausedByScroll = false;
      lastFollowedSystemKey = null;
      renderFollowBtn();
      if (skipPauseSnap) {
        skipPauseSnap = false;
      } else {
        clearMultiSelection();
        selected = resolveLiveSlot(a.currentTime || 0);
      }
      updatePlayUi();
      renderHudOverlays();
      updatePlayhead();
      renderDrumStrip();
    });
    a.addEventListener('ended', () => {
      if (a !== activeAudio()) return;
      stopPlayLoop();
      followPausedByScroll = false;
      lastFollowedSystemKey = null;
      renderFollowBtn();
      updatePlayUi();
      renderHudOverlays();
      updatePlayhead();
      renderDrumStrip();
    });
    a.addEventListener('loadedmetadata', () => {
      if (a !== activeAudio()) return;
      if (pendingSeekSec !== null) {
        a.currentTime = pendingSeekSec;
        pendingSeekSec = null;
      }
      updatePlayUi();
    });
  }
  $('batch-unapproved-only').checked = store.get('batchUnapprovedOnly') === '1';
  $('batch-unapproved-only').addEventListener('change', (e) => {
    store.set('batchUnapprovedOnly', e.target.checked ? '1' : '0');
    renderBatchBar();
  });
  $('batch-select').addEventListener('change', (e) => {
    if (e.target.value && e.target.value !== JOB_ID) navigateToBatchSong(e.target.value);
  });
  $('batch-prev-btn').addEventListener('click', () => {
    const { prevId } = batchNavNeighbors();
    if (prevId) navigateToBatchSong(prevId);
  });
  $('batch-next-btn').addEventListener('click', () => {
    const { nextId } = batchNavNeighbors();
    if (nextId) navigateToBatchSong(nextId);
  });
  $('batch-approve-btn').addEventListener('click', toggleApproveCurrentBatchSong);
}

function visibleBatchItems() {
  const items = batchState?.items || [];
  if (!$('batch-unapproved-only')?.checked) return items;
  return items.filter((it) => !it.layout_approved || it.id === JOB_ID);
}

function batchNavNeighbors() {
  const list = visibleBatchItems();
  const idx = list.findIndex((it) => it.id === JOB_ID);
  if (idx < 0 || list.length <= 1) return { prevId: null, nextId: null };
  return {
    prevId: idx > 0 ? list[idx - 1].id : null,
    nextId: idx + 1 < list.length ? list[idx + 1].id : null,
  };
}

function renderBatchBar() {
  const items = batchState?.items || [];
  const bar = $('batch-bar');
  if (!bar || items.length <= 1) {
    if (bar) bar.hidden = true;
    return;
  }
  bar.hidden = false;
  const sel = $('batch-select');
  const visible = visibleBatchItems();
  const indexById = new Map(items.map((it, idx) => [it.id, idx]));
  sel.replaceChildren();
  for (const item of visible) {
    const opt = document.createElement('option');
    const globalIdx = indexById.get(item.id) ?? 0;
    const mark = item.layout_approved ? '✓' : (item.layout_changed ? '✎' : '○');
    const byline = item.byline ? ` — ${item.byline}` : '';
    opt.value = item.id;
    opt.textContent = `[${String(globalIdx + 1).padStart(2, '0')}/${items.length}] ${mark} ${item.title}${byline}`;
    sel.append(opt);
  }
  sel.value = JOB_ID;

  const approvedCnt = items.filter((it) => it.layout_approved).length;
  $('batch-progress').textContent = `已确认 ${approvedCnt} / ${items.length}`;

  const { prevId, nextId } = batchNavNeighbors();
  $('batch-prev-btn').disabled = !prevId;
  $('batch-next-btn').disabled = !nextId;

  const isApproved = Boolean(rev?.layout_approved);
  const approveBtn = $('batch-approve-btn');
  approveBtn.classList.toggle('is-approved', isApproved);
  approveBtn.textContent = isApproved ? '✓ 已确认排版（点击取消）' : '✓ 确认排版并下一首';
  approveBtn.title = isApproved ? '取消本曲确认状态' : '确认本曲排版并跳到下一首未确认曲目 (Cmd/Ctrl+Enter)';
}

async function navigateToBatchSong(targetId) {
  if (!targetId || targetId === JOB_ID) return;
  await flushDraft();
  if (draftDirty) return;
  location.href = `/revise/${encodeURIComponent(targetId)}`;
}

async function toggleApproveCurrentBatchSong() {
  if (!rev) return;
  const btn = $('batch-approve-btn');
  btn.disabled = true;
  try {
    await flushDraft();
    const nextState = !Boolean(rev.layout_approved);
    const res = await api(
      'POST',
      `/api/revise/${encodeURIComponent(JOB_ID)}/approve`,
      JSON.stringify({ approved: nextState }),
      { 'Content-Type': 'application/json' },
    );
    rev.layout_approved = Boolean(res.layout_approved);
    if (batchState?.items) {
      const item = batchState.items.find((it) => it.id === JOB_ID);
      if (item) {
        item.layout_approved = rev.layout_approved;
        item.layout_changed = Boolean(res.revision?.layout_changed);
      }
      batchState.approved_count = res.approved_count ?? batchState.approved_count;
    }
    renderBatchBar();
    if (nextState) {
      if (res.next_unapproved_id) {
        location.href = `/revise/${encodeURIComponent(res.next_unapproved_id)}`;
        return;
      }
      setNotice(`全部 ${res.total_count} 首已完成排版确认`);
    } else {
      setNotice('已取消本曲确认状态');
    }
  } catch (err) {
    setNotice(formatUserError(err, { context: 'load' }), { isError: true });
  } finally {
    btn.disabled = false;
  }
}

async function init() {
  applyTheme(themePref);
  bindEvents();
  resetZoomToDefault();
  const loader = $('viewer-loading');
  if (loader) {
    loader.textContent = t('loadingScore');
    loader.hidden = false;
  }
  try {
    const [revData, batchData] = await Promise.all([
      api('GET', `/api/revise/${encodeURIComponent(JOB_ID)}`, undefined, {}, { context: 'load' }),
      SESSION ? Promise.resolve(null) : api('GET', '/api/revise/batch').catch(() => null),
    ]);
    rev = revData;
    batchState = batchData;
    renderedBarsSnapshot = JSON.parse(JSON.stringify(rev.bars));
    kitById = Object.fromEntries(rev.kit.map((s) => [s.id, s]));
    kitOrder = Object.fromEntries(rev.kit.map((s, idx) => [s.id, idx]));
    mutexMap = {};
    for (const grp of rev.mutex_groups || []) {
      for (const id of grp) {
        mutexMap[id] = [...new Set([...(mutexMap[id] || []), ...grp.filter((x) => x !== id)])];
      }
    }
    if (rev.audio.mix) {
      $('audio-mix').src = withSessionQuery(`/api/revise/${encodeURIComponent(JOB_ID)}/audio/mix`);
      activeTrack = 'mix';
    }
    if (rev.audio.drums) {
      $('audio-drums').src = withSessionQuery(`/api/revise/${encodeURIComponent(JOB_ID)}/audio/drums`);
      if (!rev.audio.mix) activeTrack = 'drums';
    }
    renderControls();
    renderBatchBar();
    rebuildDrumStripButtons();
    if (!userAdjustedZoom) setZoom(defaultPageZoom(), { user: false });
    renderAllPages();
    if (loader) loader.hidden = true;
    if (rev.bars?.length) {
      const m0 = measureByBar[0];
      selected = {
        barIndex: 0,
        bar_tick: 0,
        multirest: m0?.is_multirest ? { start: m0.bar_start, end: m0.bar_end } : null,
      };
    }
    renderHudOverlays();
    updatePlayhead();
    renderDrumStrip();
  } catch (err) {
    if (loader) loader.hidden = true;
    setNotice(formatUserError(err, { context: 'load' }), { isError: true });
  }
}

init();

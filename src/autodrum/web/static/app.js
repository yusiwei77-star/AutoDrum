'use strict';

let activeToken = document.querySelector('meta[name=token]').content;
let activeSid = document.querySelector('meta[name=session]')?.content || '';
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
      const nextUrl = `${window.location.pathname || '/'}${qs ? `?${qs}` : ''}${window.location.hash || ''}`;
      window.history.replaceState(null, '', nextUrl);
    }
  }
} catch {
  /* ignore history errors */
}
const STAGES = ['AudioPrep', 'BarDecoder', 'DrumUNet', 'RhythmQuant', 'ScoreCraft'];
// Kept in step with AUDIO_EXTENSIONS in server.py; videos are read for their sound.
const EXTENSIONS = [
  'mp3', 'wav', 'flac', 'm4a', 'aac', 'ogg', 'opus', 'aif', 'aiff', 'wma', 'caf',
  'mp4', 'mov', 'mkv', 'webm',
];
const AUDIO = new RegExp(`\\.(${EXTENSIONS.join('|')})$`, 'i');
const VIDEO_EXT = /\.(mp4|mov|mkv|webm)$/i;
const DEVICES = { mps: 'MPS', cuda: 'CUDA', cpu: 'CPU' };
const FORMATS = {
  musicxml: 'MusicXML', mid: 'MIDI', pdf: 'PDF', png: 'PNG', mscz: 'MuseScore', json: 'JSON', mp4: 'MP4',
};
const ON_MAC = /Mac/.test(navigator.platform);

const TEXT = {
  zh: {
    drop: '拖入歌曲或文件夹', dropHosted: '拖入歌曲文件', chooseFiles: '选择文件', chooseFolder: '选择文件夹',
    formats: '音频：MP3、WAV、FLAC、M4A、AAC、OGG、Opus、AIFF、WMA、CAF · 视频：MP4、MOV、MKV、WebM（支持导出视频鼓谱）',
    link: '链接', linkHint: '粘贴 B站、YouTube 链接', addLink: '添加',
    resolving: '正在解析链接…',
    skippedFiles: (names) => `已跳过不支持的文件：${names.slice(0, 3).join('、')}`
      + (names.length > 3 ? ` 等 ${names.length} 个` : ''),
    input: '输入', song: '完整歌曲', drums: '已是鼓轨', saveTo: '保存到',
    purpose: '用途', read: '看谱', edit: '改谱', daw: '编曲', dev: '开发',
    videoExportHint: '动态鼓谱视频（MP4）可在扒谱完成后进入「修订鼓谱」导出',
    removeCacheTip: '移除此记录并清理本地修订缓存（已导出的乐谱文件不受影响）',
    removeCacheTipHosted: '移除此记录并删除服务器上的乐谱、视频和修订记录',
    clearHistory: '清空历史',
    clearHistoryTip: '清空已完成与失败记录并清理本地修订缓存（已导出的乐谱文件不受影响）',
    clearHistoryTipHosted: '清空已完成与失败记录并删除服务器上的乐谱、视频和修订记录',
    historySummary: (n, sizeText) => (sizeText ? `历史记录 · ${n} 首 · 缓存 ${sizeText}` : `已完成 · ${n} 首`),
    confirmRemoveEdited: (name) => `“${name}”包含已保存的修订记录，移除后将删除本地修订缓存（已导出的乐谱文件会保留）。确定移除吗？`,
    confirmRemoveHosted: (name, hasEdits) => (
      hasEdits
        ? `“${name}”包含已保存的修订记录。移除后，服务器上的乐谱、视频和修订记录将被删除，请提前下载需要保留的文件。确定移除吗？`
        : `移除“${name}”后，服务器上的乐谱、视频和修订记录将被删除，请提前下载需要保留的文件。确定移除吗？`
    ),
    confirmClearHistory: (n, sizeText, editedCount) => {
      const cachePart = sizeText ? `并释放约 ${sizeText} 本地修订缓存` : '';
      const editPart = editedCount > 0 ? `其中有 ${editedCount} 首包含修订记录，` : '';
      return `确定清空全部 ${n} 条历史记录${cachePart}吗？${editPart}已导出的乐谱文件都会保留。`;
    },
    confirmClearHistoryHosted: (n, editedCount) => (
      `确定清空全部 ${n} 条记录吗？`
      + `${editedCount > 0 ? `其中有 ${editedCount} 首包含修订记录，` : ''}`
      + '清空后，服务器上的乐谱、视频和修订记录将被删除，请提前下载需要保留的文件。'
    ),
    clearedHistory: (n, sizeText) => (
      sizeText
        ? `已清理 ${n} 条记录（释放 ${sizeText} 缓存，已导出的乐谱文件不受影响）`
        : `已清理 ${n} 条记录`
    ),
    clearedHistoryHosted: (n) => `已清空 ${n} 条记录`,
    change: '更改…', start: '开始扒谱', remove: '移除',
    byline: '署名', bylineHint: '比如：扒谱 张三', titleLabel: '标题',
    editTitle: '改标题', titleHint: '谱面标题和文件名',
    files: (n, size) => `${n} 个文件 · ${size}`,
    linksCount: (n) => `${n} 个链接`,
    sourceNames: { youtube: 'YouTube', bilibili: 'B站', direct: '直链' },
    uploading: (i, n) => `上传中 ${i}/${n}`,
    uploadingProgress: (i, n, pct, sent, total) => (
      n > 1 ? `上传中 ${i}/${n} · ${pct}% (${sent} / ${total})` : `上传中 ${pct}% (${sent} / ${total})`
    ),
    uploadingVerifying: (i, n) => (n > 1 ? `正在校验音频 ${i}/${n}…` : '正在校验音频…'),
    submitting: (i, n) => `提交中 ${i}/${n}`,
    cancelUpload: '取消',
    uploadCancelled: '已取消上传',
    uploadCancelledRemaining: (n) => `已取消上传，剩余 ${n} 首已保留在列表中`,
    uploadStallTimeout: '上传长时间无进展，已自动中止，请检查网络后重试',
    uploadVerifyTimeout: '音频校验超时，已核对服务器状态且未发现重复任务，请重试',
    uploadRecoveredAfterDrop: '网络抖动但服务器已收到任务，已自动同步列表',
    uploadWaitingSlot: (done, total) => `已提交 ${done}/${total} 首，等待当前任务完成后自动继续…`,
    uploadRateLimitWait: (sec, rem) => {
      const s = Math.max(1, Math.ceil(sec));
      const m = Math.floor(s / 60);
      const r = s % 60;
      const dur = m > 0 ? (r > 0 ? `${m} 分 ${r} 秒` : `${m} 分钟`) : `${s} 秒`;
      return `触发上传频率限制，${dur}后自动继续（剩余 ${rem} 首）…`;
    },
    uploadBusyWait: (sec, rem) => {
      const s = Math.max(1, Math.ceil(sec));
      return `服务器繁忙，${s} 秒后自动重试（剩余 ${rem} 首）…`;
    },
    loading: (i, n, step) => `加载模型 ${i}/${n} · ${step}`,
    ready: (device) => `就绪 · ${device}`,
    loadFailed: (msg) => `模型加载失败：${msg}`,
    queued: '等待', downloading: '下载中', running: '处理中', done: '完成', error: '失败', skipped: '跳过',
    museScoreNote: '本机还没有 MuseScore，可先运行 autodrum --setup 预装，或首次生成时自动下载', noPurpose: '至少选一种用途',
    downloadingMuseScore: '正在下载 MuseScore',
    pickUnsupported: '这台电脑上没法弹出文件夹选择框，请直接填写路径',
    reload: '页面已过期，请刷新',
    savedTo: '保存在', reveal: ON_MAC ? '在访达中显示' : '打开所在文件夹',
    copyPath: '复制路径',
    pathCopied: (p) => `已复制路径：${p}`,
    revealUnsupportedCopied: (p) => `当前环境无法自动弹出文件夹，已复制路径：${p}`,
    revealUnsupported: (p) => `当前环境无法自动弹出文件夹，请手动打开：${p}`,
    bars: (n) => `${n}\u00a0小节`, hits: (n) => `${n}\u00a0次击打`, notes: (n) => `${n}\u00a0音符`,
    straight: '无摇摆', swing16: '16\u00a0分摇摆', swing8: '8\u00a0分摇摆感',
    reason: { mel: '频谱输入', bars: '已提供小节', 'no-score': '未生成乐谱' },
    invalid: 'MusicXML 校验未通过',
    revise: '修订鼓谱',
    revised: '已修订',
    diffModified: (n) => `改\u00a0${n}`,
    diffAdded: (n) => `增\u00a0${n}`,
    diffDeleted: (n) => `删\u00a0${n}`,
    layoutChanged: '已调换行',
    metaChanged: '已改标题/署名',
    exportedScore: '已重出谱',
    exportedContrib: '已上传贡献包',
    revHistory: (n) => `修订历史 (${n})`,
    revActionEngrave: '重新生成乐谱',
    revActionVideo: '导出动态鼓谱',
    revActionContrib: '上传贡献包',
    noEventChanges: '无音符改动',
    themeLightTip: '切换到浅色模式',
    themeDarkTip: '切换到深色模式',
    githubTip: 'GitHub 开源仓库',
    hostedSummary: (parts) => `公开试用 · ${parts.join(' · ')} · 结果保留 1 小时`,
    hostedSizeLimit: (max) => `单文件 ≤ ${max}`,
    hostedDurLimit: (min) => `时长 ≤ ${min} 分钟`,
    tooLarge: (size, max) => `文件过大（${size}，上限 ${max}）`,
    tooLong: (actualMin, maxMin) => `音频时长超出限制（约 ${actualMin} 分钟，单曲上限 ${maxMin} 分钟），建议截取片段后重试`,
    downloadAll: '打包下载全部 (.zip)',
    downloadFile: '下载结果',
    videoFullMp4: '全谱面 MP4',
    videoStripMp4: '视频鼓谱 MP4',
    donateLead: '在线算力由作者个人承担 · ',
    donateBtn: '请作者喝杯咖啡',
    donateTitle: '支持 AutoDrum 在线算力',
    donateDesc: '本地版免费开源；如果帮到了你，欢迎随缘打赏支持云端 GPU 与带宽费用。',
    donateClose: '关闭',
    donateLabels: { wechat: '微信支付', alipay: '支付宝' },
    donateThanksTitle: '谢谢你的心意 ☕',
    donateThanksBody: '感谢支持 AutoDrum 在线算力，愿你今天练鼓顺手、拍子稳稳当当。',
    donateThanksDate: (m, d) => `${m}月${d}日`,
    feedbackLead: '使用中遇到问题或有建议 · ',
    feedbackBtn: '提交反馈',
    feedbackTitle: '反馈与建议',
    feedbackDesc: '欢迎反馈扒谱误差、网页问题或功能建议，无需填写联系方式。',
    feedbackPlaceholder: '写下你遇到的问题或想法…',
    feedbackSubmit: '提交反馈',
    feedbackSending: '提交中…',
    feedbackEmpty: '请先输入反馈内容',
    feedbackTooLong: (max) => `内容请控制在 ${max} 字以内`,
    feedbackRateLimit: (min) => `提交过于频繁，请约 ${min} 分钟后再试`,
    feedbackFailed: '提交失败，请稍后重试',
    feedbackSubmittedTitle: '收到你的反馈了 ✉️',
    feedbackSubmittedBody: '感谢反馈！作者回复后，会在你下次打开本浏览器页面时弹出提醒。',
    feedbackReplyTitle: '收到作者回复 💬',
    feedbackQuote: (s) => `关于「${s}」`,
  },
  en: {
    drop: 'Drop songs or folders here', dropHosted: 'Drop song files here',
    chooseFiles: 'Choose files', chooseFolder: 'Choose folder',
    formats: 'Audio: MP3, WAV, FLAC, M4A, AAC, OGG, Opus, AIFF, WMA, CAF · Video: MP4, MOV, MKV, WebM (supports video score export)',
    link: 'Link', linkHint: 'Paste a Bilibili or YouTube link', addLink: 'Add',
    resolving: 'Checking link…',
    skippedFiles: (names) => `Skipped unsupported files: ${names.slice(0, 3).join(', ')}`
      + (names.length > 3 ? ` and ${names.length - 3} more` : ''),
    input: 'Input', song: 'Full song', drums: 'Drum track only', saveTo: 'Save to',
    purpose: 'Files for', read: 'Reading', edit: 'Editing', daw: 'Arranging', dev: 'Development',
    videoExportHint: 'Dynamic score videos (MP4) can be exported in "Revise score" after transcription',
    removeCacheTip: 'Remove record and clear local revision cache (exported score files are kept)',
    removeCacheTipHosted: 'Remove record and delete scores, videos, and revision history from the server',
    clearHistory: 'Clear history',
    clearHistoryTip: 'Clear finished/failed records and local revision cache (exported score files are kept)',
    clearHistoryTipHosted: 'Clear finished/failed records and delete scores, videos, and revision history from the server',
    historySummary: (n, sizeText) => (sizeText ? `History · ${n} song${n === 1 ? '' : 's'} · ${sizeText} cache` : `Finished · ${n} song${n === 1 ? '' : 's'}`),
    confirmRemoveEdited: (name) => `"${name}" has saved revisions. Removing it deletes the local revision cache (exported score files are kept). Remove anyway?`,
    confirmRemoveHosted: (name, hasEdits) => (
      hasEdits
        ? `"${name}" has saved revisions. Removing it deletes the score, videos, and revision history from the server—download anything you want to keep first. Remove anyway?`
        : `Removing "${name}" deletes the score, videos, and revision history from the server—download anything you want to keep first. Remove anyway?`
    ),
    confirmClearHistory: (n, sizeText, editedCount) => {
      const cachePart = sizeText ? ` and free ${sizeText} of local revision cache` : '';
      const editPart = editedCount > 0 ? ` ${editedCount} include saved revisions.` : '';
      return `Clear all ${n} finished record${n === 1 ? '' : 's'}${cachePart}?${editPart} Exported score files are kept.`;
    },
    confirmClearHistoryHosted: (n, editedCount) => (
      `Clear all ${n} record${n === 1 ? '' : 's'}?`
      + `${editedCount > 0 ? ` ${editedCount} include saved revisions.` : ''}`
      + ' This deletes the scores, videos, and revision history from the server—download anything you want to keep first.'
    ),
    clearedHistory: (n, sizeText) => (
      sizeText
        ? `Cleared ${n} record${n === 1 ? '' : 's'} (freed ${sizeText} cache; exported files kept)`
        : `Cleared ${n} record${n === 1 ? '' : 's'}`
    ),
    clearedHistoryHosted: (n) => `Cleared ${n} record${n === 1 ? '' : 's'}`,
    change: 'Change…', start: 'Transcribe', remove: 'Remove',
    byline: 'Byline', bylineHint: 'e.g. Transcribed by Alex', titleLabel: 'Title',
    editTitle: 'Edit title', titleHint: 'Score title and file name',
    files: (n, size) => `${n} file${n === 1 ? '' : 's'} · ${size}`,
    linksCount: (n) => `${n} link${n === 1 ? '' : 's'}`,
    sourceNames: { youtube: 'YouTube', bilibili: 'Bilibili', direct: 'Direct' },
    uploading: (i, n) => `Uploading ${i}/${n}`,
    uploadingProgress: (i, n, pct, sent, total) => (
      n > 1 ? `Uploading ${i}/${n} · ${pct}% (${sent} / ${total})` : `Uploading ${pct}% (${sent} / ${total})`
    ),
    uploadingVerifying: (i, n) => (n > 1 ? `Checking audio ${i}/${n}…` : 'Checking audio…'),
    submitting: (i, n) => `Submitting ${i}/${n}`,
    cancelUpload: 'Cancel',
    uploadCancelled: 'Upload cancelled',
    uploadCancelledRemaining: (n) => `Upload cancelled; ${n} file${n === 1 ? '' : 's'} kept in queue`,
    uploadStallTimeout: 'Upload stalled with no progress and was stopped; check your connection and retry',
    uploadVerifyTimeout: 'Audio verification timed out (checked server—no duplicate job found); please retry',
    uploadRecoveredAfterDrop: 'Connection blipped, but the server received the job and the list has been synced',
    uploadWaitingSlot: (done, total) => `Submitted ${done}/${total} — waiting for an active job to finish…`,
    uploadRateLimitWait: (sec, rem) => {
      const s = Math.max(1, Math.ceil(sec));
      const m = Math.floor(s / 60);
      const r = s % 60;
      const dur = m > 0 ? (r > 0 ? `${m}m ${r}s` : `${m}m`) : `${s}s`;
      return `Upload rate limit reached — resuming in ${dur} (${rem} left)…`;
    },
    uploadBusyWait: (sec, rem) => {
      const s = Math.max(1, Math.ceil(sec));
      return `Server is busy — retrying in ${s}s (${rem} left)…`;
    },
    loading: (i, n, step) => `Loading models ${i}/${n} · ${step}`,
    ready: (device) => `Ready · ${device}`,
    loadFailed: (msg) => `Models failed to load: ${msg}`,
    queued: 'Waiting', downloading: 'Downloading', running: 'Running', done: 'Done', error: 'Failed', skipped: 'Skipped',
    museScoreNote: 'MuseScore is not installed yet; run autodrum --setup or let the first run download it',
    downloadingMuseScore: 'Downloading MuseScore',
    noPurpose: 'Choose at least one',
    pickUnsupported: 'No folder dialog on this computer; type the path instead',
    reload: 'This page is out of date; reload it',
    savedTo: 'Saved to', reveal: ON_MAC ? 'Show in Finder' : 'Show in folder',
    copyPath: 'Copy path',
    pathCopied: (p) => `Path copied: ${p}`,
    revealUnsupportedCopied: (p) => `Cannot open folder here; copied path: ${p}`,
    revealUnsupported: (p) => `Cannot open folder here; open manually: ${p}`,
    bars: (n) => `${n}\u00a0bars`, hits: (n) => `${n}\u00a0hits`, notes: (n) => `${n}\u00a0notes`,
    straight: 'straight', swing16: '16th swing', swing8: '8th swing feel',
    reason: { mel: 'mel input', bars: 'bars given', 'no-score': 'no score' },
    invalid: 'MusicXML did not validate',
    revise: 'Revise score',
    revised: 'Revised',
    diffModified: (n) => `${n}\u00a0edited`,
    diffAdded: (n) => `+${n}`,
    diffDeleted: (n) => `-${n}`,
    layoutChanged: 'custom breaks',
    metaChanged: 'header edited',
    exportedScore: 'score updated',
    exportedContrib: 'contrib uploaded',
    revHistory: (n) => `History (${n})`,
    revActionEngrave: 'Re-engraved score',
    revActionVideo: 'Exported dynamic video',
    revActionContrib: 'Uploaded contribution',
    noEventChanges: 'no note edits',
    themeLightTip: 'Switch to light mode',
    themeDarkTip: 'Switch to dark mode',
    githubTip: 'GitHub repository',
    hostedSummary: (parts) => `Public demo · ${parts.join(' · ')} · results kept for 1 h`,
    hostedSizeLimit: (max) => `File ≤ ${max}`,
    hostedDurLimit: (min) => `Duration ≤ ${min} min`,
    tooLarge: (size, max) => `File too large (${size}, max ${max})`,
    tooLong: (actualMin, maxMin) => `Audio is too long (${actualMin} min; max ${maxMin} min); trim to a shorter clip and retry`,
    downloadAll: 'Download all (.zip)',
    downloadFile: 'Download',
    videoFullMp4: 'Full-score MP4',
    videoStripMp4: 'Video+score MP4',
    donateLead: 'Hosted GPU is self-funded by the author · ',
    donateBtn: 'Buy me a coffee',
    donateTitle: 'Support AutoDrum',
    donateDesc: 'AutoDrum is free and open-source locally; tips help cover hosted GPU & bandwidth.',
    donateClose: 'Close',
    donateLabels: { wechat: 'WeChat Pay', alipay: 'Alipay' },
    donateThanksTitle: 'Thank you for the coffee ☕',
    donateThanksBody: 'Thanks for supporting AutoDrum’s hosted GPU—wishing you crisp grooves and steady time today.',
    donateThanksDate: (m, d) => (
      `${['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][m - 1]} ${d}`
    ),
    feedbackLead: 'Issues or suggestions? · ',
    feedbackBtn: 'Send feedback',
    feedbackTitle: 'Feedback',
    feedbackDesc: 'Share transcription issues, bugs, or feature ideas—no contact info needed.',
    feedbackPlaceholder: 'Describe an issue or share an idea…',
    feedbackSubmit: 'Send',
    feedbackSending: 'Sending…',
    feedbackEmpty: 'Please enter your feedback first',
    feedbackTooLong: (max) => `Please keep feedback within ${max} characters`,
    feedbackRateLimit: (min) => `Too many submissions—please try again in about ${min} min`,
    feedbackFailed: 'Could not send feedback—please try again',
    feedbackSubmittedTitle: 'Got your feedback ✉️',
    feedbackSubmittedBody: 'Thanks for writing! When the author replies, it will pop up right here next time you visit in this browser.',
    feedbackReplyTitle: 'Reply from the author 💬',
    feedbackQuote: (s) => `Re: “${s}”`,
  },
};

const $ = (id) => document.getElementById(id);
const store = {
  get(key) { try { return localStorage.getItem(key); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch { /* private window */ } },
};

let lang = store.get('lang') || (navigator.language.startsWith('zh') ? 'zh' : 'en');
const themeQuery = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
let themePref = store.get('theme');
function loadInitialState() {
  const defaults = {
    jobs: [], warmup: {}, musescore: true, offline: false, hosted: false,
    url_downloads: true, max_upload_bytes: null, max_duration_seconds: null, max_active_jobs: null, output_dir: '',
    donate: [],
    feedback: false,
  };
  const node = $('initial-state');
  if (!node) return defaults;
  try {
    const parsed = JSON.parse(node.textContent || '{}');
    if (parsed && typeof parsed === 'object') return { ...defaults, ...parsed };
  } catch { /* fallback to defaults */ }
  return defaults;
}

let state = loadInitialState();
let skew = typeof state.now === 'number' ? state.now - Date.now() / 1000 : 0;
let pending = [];
let uploading = false;
let resolving = false;
const expandedHistory = new Set();

const t = (key, ...args) => {
  const value = TEXT[lang][key];
  return typeof value === 'function' ? value(...args) : value;
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? '' : value);
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) node.append(child);
  }
  return node;
}

// Number and unit are joined by a no-break space so lines only wrap at the " · " separators.
const NB = ' ';

function seconds(value) {
  if (value === null || value === undefined) return '';
  if (value < 1) return `${Math.max(1, Math.round(value * 1000))}${NB}ms`;
  if (value < 10) return `${value.toFixed(1)}${NB}s`;
  if (value < 60) return `${Math.round(value)}${NB}s`;
  return clock(value);
}

function clock(value) {
  const total = Math.round(value);
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`;
}

function megabytes(bytes) {
  return bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

const now = () => Date.now() / 1000 + skew;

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
  const auth = { 'X-Token': activeToken };
  if (activeSid) auth['X-Session'] = activeSid;
  const context = opts.context || '';
  let response;
  try {
    response = await fetch(path, {
      method,
      headers: { ...auth, ...headers },
      body,
      ...(opts.keepalive ? { keepalive: true } : {}),
    });
  } catch (err) {
    throw new Error(formatUserError(err, { context }));
  }
  const data = await response.json().catch(() => ({}));
  const rawRetry = Number(data.retry_after);
  const hdrRetry = Number(response.headers?.get?.('Retry-After'));
  const retryAfter = Number.isFinite(rawRetry) && rawRetry > 0
    ? Math.ceil(rawRetry)
    : (Number.isFinite(hdrRetry) && hdrRetry > 0 ? Math.ceil(hdrRetry) : null);
  if (response.status === 403) {
    const err = new Error(formatUserError(data.error || t('reload'), { status: response.status, context }));
    err.status = response.status;
    err.code = data.code || '';
    err.retryAfter = retryAfter;
    err.rawError = data.error || '';
    throw err;
  }
  if (!response.ok) {
    const err = new Error(formatUserError(data.error || response.statusText || `HTTP ${response.status}`, {
      status: response.status,
      context,
    }));
    err.status = response.status;
    err.code = data.code || '';
    err.retryAfter = retryAfter;
    err.rawError = data.error || '';
    throw err;
  }
  return data;
}

function parseJsonSafe(raw) {
  if (!raw) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

function uploadFileWithProgress(path, file, headers = {}, onProgress = null, opts = {}) {
  const signal = opts?.signal || null;
  const stallTimeoutMs = Number.isFinite(opts?.stallTimeoutMs) ? opts.stallTimeoutMs : 30000;
  const verifyTimeoutMs = Number.isFinite(opts?.verifyTimeoutMs) ? opts.verifyTimeoutMs : 45000;
  const makeErr = (msg, extra = {}) => {
    const err = new Error(msg);
    Object.assign(err, extra);
    return err;
  };
  if (signal?.aborted) {
    return Promise.reject(makeErr(t('uploadCancelled'), {
      code: 'cancelled', cancelled: true, phase: 'uploading',
    }));
  }
  if (typeof XMLHttpRequest !== 'function') {
    return api('POST', path, file, headers, { context: 'upload' });
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let settled = false;
    let phase = 'uploading';
    let lastLoaded = 0;
    let timer = null;
    let abortReason = null;

    const clearTimer = () => {
      if (timer !== null && typeof clearTimeout === 'function') {
        clearTimeout(timer);
      }
      timer = null;
    };
    const cleanup = () => {
      clearTimer();
      if (signal && typeof signal.removeEventListener === 'function') {
        signal.removeEventListener('abort', onSignalAbort);
      }
    };
    const handleFailure = () => {
      if (settled) return;
      settled = true;
      cleanup();
      if (abortReason === 'cancelled') {
        reject(makeErr(t('uploadCancelled'), {
          code: 'cancelled', cancelled: true, phase,
        }));
        return;
      }
      if (abortReason === 'stall') {
        reject(makeErr(t('uploadStallTimeout'), {
          code: 'stall_timeout', phase: 'uploading', uncertain: false,
        }));
        return;
      }
      if (abortReason === 'verify_timeout') {
        reject(makeErr(t('uploadVerifyTimeout'), {
          code: 'verify_timeout', phase: 'verifying', uncertain: true,
        }));
        return;
      }
      reject(makeErr(formatUserError(
        new TypeError('Failed to fetch'), { context: 'upload' },
      ), { code: 'network', phase, uncertain: phase === 'verifying' }));
    };
    const armTimer = (ms, reason) => {
      clearTimer();
      if (ms > 0 && typeof setTimeout === 'function') {
        timer = setTimeout(() => {
          if (settled) return;
          abortReason = reason;
          if (typeof xhr.abort === 'function') xhr.abort();
          else handleFailure();
        }, ms);
      }
    };
    const onSignalAbort = () => {
      if (settled) return;
      abortReason = 'cancelled';
      if (typeof xhr.abort === 'function') xhr.abort();
      else handleFailure();
    };
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener('abort', onSignalAbort);
    }

    xhr.open('POST', path, true);
    if (activeToken) xhr.setRequestHeader('X-Token', activeToken);
    if (activeSid) xhr.setRequestHeader('X-Session', activeSid);
    for (const [key, val] of Object.entries(headers)) xhr.setRequestHeader(key, val);
    const totalFallback = Number(file?.size) || 0;
    if (xhr.upload) {
      xhr.upload.onprogress = (e) => {
        const total = e.lengthComputable && e.total > 0 ? e.total : totalFallback;
        const loaded = total > 0 ? Math.min(total, e.loaded || 0) : (e.loaded || 0);
        const nextPhase = total > 0 && loaded >= total ? 'verifying' : 'uploading';
        if (nextPhase === 'verifying') {
          if (phase !== 'verifying') {
            phase = 'verifying';
            armTimer(verifyTimeoutMs, 'verify_timeout');
          }
        } else if (loaded > lastLoaded) {
          lastLoaded = loaded;
          armTimer(stallTimeoutMs, 'stall');
        }
        if (typeof onProgress === 'function') {
          onProgress({ loaded, total, phase: nextPhase });
        }
      };
      xhr.upload.onload = () => {
        phase = 'verifying';
        armTimer(verifyTimeoutMs, 'verify_timeout');
        if (typeof onProgress === 'function') {
          onProgress({ loaded: totalFallback, total: totalFallback, phase: 'verifying' });
        }
      };
    }
    xhr.onload = () => {
      if (settled) return;
      settled = true;
      cleanup();
      const data = parseJsonSafe(xhr.responseText);
      const rawRetry = Number(data.retry_after);
      const hdrVal = typeof xhr.getResponseHeader === 'function'
        ? xhr.getResponseHeader('Retry-After')
        : '';
      const hdrRetry = Number(hdrVal);
      const retryAfter = Number.isFinite(rawRetry) && rawRetry > 0
        ? Math.ceil(rawRetry)
        : (Number.isFinite(hdrRetry) && hdrRetry > 0 ? Math.ceil(hdrRetry) : null);
      if (xhr.status === 403) {
        reject(makeErr(formatUserError(data.error || t('reload'), {
          status: xhr.status, context: 'upload',
        }), {
          status: xhr.status, code: data.code || '', retryAfter, rawError: data.error || '',
        }));
        return;
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        reject(makeErr(formatUserError(data.error || xhr.statusText || `HTTP ${xhr.status}`, {
          status: xhr.status, context: 'upload',
        }), {
          status: xhr.status, code: data.code || '', retryAfter, rawError: data.error || '',
        }));
        return;
      }
      resolve(data);
    };
    xhr.onerror = handleFailure;
    xhr.onabort = handleFailure;
    xhr.ontimeout = handleFailure;
    armTimer(stallTimeoutMs, 'stall');
    xhr.send(file);
  });
}

// Results -------------------------------------------------------------------------------------

// Each line is a list of short facts shown as "a · b · c"; a plain string (an error) may wrap freely.
function stageLines(name, stage) {
  const info = stage.info || {};
  if (stage.state === 'running') {
    if (name === 'ScoreCraft' && info.substep === 'downloading_musescore') {
      return [t('downloadingMuseScore')];
    }
    return [];
  }
  if (stage.state === 'skipped') return [[t('reason')[info.reason] || '']];
  if (stage.state === 'error') return [formatUserError(info.message || '', { context: name })];
  if (stage.state !== 'done') return [];
  if (name === 'AudioPrep') return Number.isFinite(info.duration) ? [[clock(info.duration)]] : [];
  if (name === 'BarDecoder') {
    if (!Array.isArray(info.meter) || info.meter.length < 2 || !Number.isFinite(info.bpm) || !Number.isFinite(info.bars)) {
      return [];
    }
    return [[`${info.meter[0]}/${info.meter[1]}`, `${Math.round(info.bpm)}${NB}BPM`, t('bars', info.bars)]];
  }
  if (name === 'DrumUNet') return Number.isFinite(info.hits) ? [[t('hits', info.hits)]] : [];
  if (name === 'RhythmQuant') {
    if (!Number.isFinite(info.notes)) return [];
    const feel = info.swing === 'SW16' ? t('swing16') : (info.swing === 'SW8' || info.swing8) ? t('swing8') : t('straight');
    return [[t('notes', info.notes), feel]];
  }
  if (name === 'ScoreCraft') {
    const kinds = (info.files || []).map((file) => FORMATS[file.split('.').pop()] || file);
    return [[...new Set(kinds)], info.valid === false ? [t('invalid')] : null];
  }
  return [];
}

function lineView(line) {
  if (typeof line === 'string') return el('div', { class: 'stage-info' }, line);
  const parts = line.flatMap((fact, i) => [i ? `${NB}· ` : null, el('span', { class: 'fact' }, fact)]);
  return el('div', { class: 'stage-info' }, parts);
}

function stageView(name, stage) {
  let time = null;
  if (stage.state === 'running') {
    time = el('span', { class: 'stage-time', 'data-since': stage.started }, seconds(now() - stage.started));
  } else if (stage.state === 'done') {
    const timeText = stage.seconds !== null && stage.seconds !== undefined ? `✓ ${seconds(stage.seconds)}` : '✓';
    time = el('span', { class: 'stage-time' }, timeText);
  } else if (stage.state === 'skipped' || stage.state === 'error') {
    time = el('span', { class: 'stage-time' }, t(stage.state));
  }
  return el('li', { class: 'stage', 'data-state': stage.state },
    el('div', { class: 'stage-name' }, name, time),
    stageLines(name, stage).filter((line) => line && line.length).map(lineView));
}

// Finder selects the score rather than the JSON when both were written.
function revealTarget(files) {
  return files.find((file) => !file.endsWith('.json')) || files[0];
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

async function revealFile(filePath, fallbackDir) {
  try {
    const res = await api(
      'POST',
      '/api/reveal',
      JSON.stringify({ path: filePath }),
      { 'Content-Type': 'application/json' },
      { context: 'reveal' },
    );
    if (res && res.status === 'unsupported') {
      const target = res.path || fallbackDir || filePath;
      const copied = await copyText(target);
      say(copied ? t('revealUnsupportedCopied', target) : t('revealUnsupported', target), !copied);
    }
  } catch (err) {
    say(err.message, true);
  }
}

function formatClockTime(ts, withSeconds = false) {
  if (!ts) return '';
  const date = new Date(ts * 1000);
  const hh = String(date.getHours()).padStart(2, '0');
  const mm = String(date.getMinutes()).padStart(2, '0');
  if (!withSeconds) return `${hh}:${mm}`;
  return `${hh}:${mm}:${String(date.getSeconds()).padStart(2, '0')}`;
}

function diffParts(diff) {
  const parts = [];
  if (diff.modified) parts.push(t('diffModified', diff.modified));
  if (diff.added) parts.push(t('diffAdded', diff.added));
  if (diff.deleted) parts.push(t('diffDeleted', diff.deleted));
  if (diff.layout_changed) parts.push(t('layoutChanged'));
  if (diff.meta_changed) parts.push(t('metaChanged'));
  return parts;
}

function revisionView(job) {
  const rev = job.revision || {};
  const history = Array.isArray(rev.history) ? rev.history : [];
  const parts = diffParts(rev);
  const hasEdits = parts.length > 0 || rev.exported_score || rev.exported_contrib || history.length > 0;
  if (!hasEdits && !rev.updated_at) return null;

  const summaryParts = [t('revised'), ...parts];
  if (rev.updated_at) summaryParts.push(formatClockTime(rev.updated_at, false));
  if (rev.exported_score) summaryParts.push(t('exportedScore'));
  if (rev.exported_contrib) summaryParts.push(t('exportedContrib'));

  const isExpanded = expandedHistory.has(job.id);
  const historyList = isExpanded && history.length
    ? el('ul', { class: 'rev-history' }, [...history].reverse().map((item) => {
      const action = item.action === 'contrib'
        ? t('revActionContrib')
        : (item.action === 'video' ? t('revActionVideo') : t('revActionEngrave'));
      const dParts = diffParts(item.diff || {});
      const diffText = dParts.length ? dParts.join(` ${NB}· `) : t('noEventChanges');
      return el('li', { class: 'rev-item' },
        el('span', { class: 'rev-time' }, formatClockTime(item.timestamp, true)),
        el('span', { class: 'rev-action' }, action),
        el('span', {}, diffText),
        item.submission_id
          ? el('span', { class: 'path' }, `#${String(item.submission_id).slice(0, 8)}`)
          : null);
    }))
    : null;

  return el('div', { class: 'job-rev' },
    el('div', { class: 'rev-summary' },
      el('span', {}, summaryParts.join(` ${NB}· `)),
      history.length ? el('button', {
        type: 'button', class: 'plain rev-toggle',
        onclick: () => {
          if (expandedHistory.has(job.id)) expandedHistory.delete(job.id);
          else expandedHistory.add(job.id);
          renderJobs();
        },
      }, t('revHistory', history.length)) : null),
    historyList);
}

async function removeJob(job) {
  const hasEdits = job.status === 'done' && diffParts(job.revision || {}).length > 0;
  if (state.hosted) {
    if (job.status === 'done' && !window.confirm(t('confirmRemoveHosted', job.filename, hasEdits))) {
      return;
    }
  } else if (hasEdits && !window.confirm(t('confirmRemoveEdited', job.filename))) {
    return;
  }
  try {
    await api('DELETE', `/api/jobs/${encodeURIComponent(job.id)}`, undefined, {}, { context: 'remove' });
  } catch (err) {
    say(err.message, true);
  }
}

async function clearHistory() {
  const finished = state.jobs.filter((job) => job.status === 'done' || job.status === 'error');
  if (!finished.length) return;
  const totalBytes = state.hosted
    ? 0
    : finished.reduce((sum, job) => sum + (Number(job.cache_bytes) || 0), 0);
  const editedCount = finished.filter(
    (job) => job.status === 'done' && diffParts(job.revision || {}).length > 0,
  ).length;
  const sizeText = totalBytes > 0 ? megabytes(totalBytes) : '';
  const confirmMsg = state.hosted
    ? t('confirmClearHistoryHosted', finished.length, editedCount)
    : t('confirmClearHistory', finished.length, sizeText, editedCount);
  if (!window.confirm(confirmMsg)) return;
  try {
    const res = await api(
      'POST',
      '/api/jobs/clear',
      '{}',
      { 'Content-Type': 'application/json' },
      { context: 'clear' },
    );
    if (res && res.removed > 0) {
      const freedText = res.freed_bytes > 0 ? megabytes(res.freed_bytes) : '';
      say(state.hosted
        ? t('clearedHistoryHosted', res.removed)
        : t('clearedHistory', res.removed, freedText));
    }
  } catch (err) {
    say(err.message, true);
  }
}

function withHostedSid(url) {
  if (!state.hosted || !activeSid || !url) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}sid=${encodeURIComponent(activeSid)}`;
}

function hostedDownloadItems(job) {
  const files = Array.isArray(job?.download_files) ? job.download_files : [];
  const nonVideo = [];
  const videos = [];
  for (const f of files) {
    const ext = String(f.name || '').split('.').pop().toLowerCase();
    if (ext === 'mp4') videos.push(f);
    else nonVideo.push({ file: f, ext });
  }
  const byExt = new Map();
  for (const { file, ext } of nonVideo) {
    if (!byExt.has(ext)) byExt.set(ext, []);
    byExt.get(ext).push(file);
  }
  const items = [];
  for (const [ext, group] of byExt.entries()) {
    items.push({
      label: FORMATS[ext] || ext.toUpperCase(),
      url: group.length > 1
        ? `${job.download_url}?ext=${encodeURIComponent(ext)}`
        : group[0].url,
    });
  }
  if (videos.length === 1) {
    items.push({ label: FORMATS.mp4, url: videos[0].url });
  } else if (videos.length > 1) {
    for (const v of videos) {
      const name = String(v.name || '');
      const label = /-dynamic-score\.mp4$/i.test(name)
        ? t('videoFullMp4')
        : (/-video-score\.mp4$/i.test(name) ? t('videoStripMp4') : FORMATS.mp4);
      items.push({ label, url: v.url });
    }
  }
  return { showAllZip: nonVideo.length > 1, items };
}

function jobView(job) {
  let elapsed = null;
  if (job.status === 'downloading' && job.download_started !== null && job.download_started !== undefined) {
    elapsed = el('span', { class: 'job-time', 'data-since': job.download_started }, seconds(now() - job.download_started));
  } else if (job.started !== null && job.finished === null) {
    elapsed = el('span', { class: 'job-time', 'data-since': job.started }, seconds(now() - job.started));
  } else if (job.started !== null) {
    elapsed = el('span', { class: 'job-time' }, seconds(job.finished - job.started));
  }
  const foot = [];
  if (job.status === 'queued') {
    foot.push(el('button', {
      type: 'button', class: 'plain',
      onclick: () => removeJob(job),
    }, t('remove')));
  }
  if (job.status === 'done') {
    if (state.hosted) {
      if (job.download_url) {
        const { showAllZip, items } = hostedDownloadItems(job);
        if (showAllZip) {
          foot.push(el('a', {
            class: 'plain-link',
            href: withHostedSid(job.download_url),
            download: true,
          }, t('downloadAll')));
        }
        for (const item of items) {
          foot.push(el('a', {
            class: 'plain-link',
            href: withHostedSid(item.url),
            download: true,
          }, (!showAllZip && items.length === 1) ? `${t('downloadFile')} (${item.label})` : item.label));
        }
      }
    } else {
      foot.push(el('span', {}, t('savedTo'), ' ', el('span', { class: 'path' }, job.out_dir)));
      if (job.files && job.files.length) {
        foot.push(el('button', {
          type: 'button', class: 'plain',
          onclick: () => revealFile(revealTarget(job.files), job.out_dir),
        }, t('reveal')));
      }
      foot.push(el('button', {
        type: 'button', class: 'plain',
        onclick: async () => {
          const ok = await copyText(job.out_dir);
          say(ok ? t('pathCopied', job.out_dir) : t('revealUnsupported', job.out_dir), !ok);
        },
      }, t('copyPath')));
    }
    if (job.revision && job.revision.revisable) {
      foot.push(el('a', {
        class: 'plain-link',
        href: withHostedSid(`/revise/${encodeURIComponent(job.id)}`),
        target: '_blank',
        rel: 'noopener',
      }, t('revise')));
    }
  }
  const stagesFailed = STAGES.some((name) => job.stages[name].state === 'error');
  if (job.error && !stagesFailed) foot.push(el('span', { class: 'error-text' }, formatUserError(job.error, { context: 'job' })));
  if (job.warning) foot.push(el('span', { class: 'error-text' }, formatUserError(job.warning, { context: 'engrave' })));
  if (job.status === 'done' || job.status === 'error') {
    foot.push(el('button', {
      type: 'button',
      class: 'plain job-remove',
      title: state.hosted ? t('removeCacheTipHosted') : t('removeCacheTip'),
      onclick: () => removeJob(job),
    }, t('remove')));
  }

  return el('article', { class: 'job', 'data-status': job.status },
    el('div', { class: 'job-head' },
      el('span', { class: 'job-name', title: job.source_url || job.filename }, job.filename),
      el('span', { class: 'job-state' }, t(job.status)),
      elapsed),
    el('ol', { class: 'stages' }, STAGES.map((name) => stageView(name, job.stages[name]))),
    foot.length ? el('div', { class: 'job-foot' }, foot) : null,
    job.status === 'done' ? revisionView(job) : null);
}

// Page ----------------------------------------------------------------------------------------

function renderStatus() {
  const warmup = state.warmup || {};
  const status = $('status');
  status.classList.toggle('error', warmup.state === 'error');
  if (!warmup.total) status.textContent = '';
  else if (warmup.state === 'ready') status.textContent = t('ready', DEVICES[warmup.device] || warmup.device);
  else if (warmup.state === 'error') status.textContent = t('loadFailed', formatUserError(warmup.error, { context: '' }));
  else status.textContent = t('loading', Math.min(warmup.done + 1, warmup.total), warmup.total, warmup.step || '…');
}

function sourceLabel(source) {
  return t('sourceNames')[source] || source || '';
}

function linkSummary(item) {
  const parts = [sourceLabel(item.source)];
  if (item.duration !== null && item.duration !== undefined) parts.push(clock(item.duration));
  return parts.filter(Boolean).join(` ${NB}· `);
}

// Rebuilt only when the list itself changes, so a title being typed keeps its focus.
function renderPending() {
  const box = $('pending');
  box.replaceChildren();
  if (pending.length) {
    for (const item of pending) {
      const title = uploading
        ? el('span', { class: 'name' }, item.title.trim() || item.stem)
        : el('input', {
          class: 'title', type: 'text', value: item.title, placeholder: item.stem,
          spellcheck: 'false', autocomplete: 'off', 'aria-label': t('titleLabel'),
          title: t('titleHint'), oninput: (event) => { item.title = event.target.value; },
        });
      const meta = item.type === 'url' ? linkSummary(item) : megabytes(item.file.size);
      box.append(el('div', { class: 'item' },
        title,
        el('span', { class: 'path', title: item.path }, item.path),
        el('span', {}, meta),
        uploading ? null : el('button', {
          type: 'button', class: 'plain',
          onclick: () => { title.focus(); title.select(); },
        }, t('editTitle')),
        uploading ? null : el('button', {
          type: 'button', class: 'plain',
          onclick: () => { pending = pending.filter((p) => p !== item); renderPending(); },
        }, t('remove'))));
    }
    const fileItems = pending.filter((item) => item.type !== 'url');
    const urlItems = pending.filter((item) => item.type === 'url');
    const summary = [];
    if (fileItems.length) {
      const size = fileItems.reduce((sum, item) => sum + item.file.size, 0);
      summary.push(t('files', fileItems.length, megabytes(size)));
    }
    if (urlItems.length) summary.push(t('linksCount', urlItems.length));
    box.append(el('div', { class: 'total' }, summary.join(' · ')));
  }
  renderStart();
}

const urlDownloadsAllowed = () => (state.hosted ? Boolean(state.url_downloads) : !state.offline);

function renderAddUrl() {
  $('add-url').disabled = uploading || resolving || !urlDownloadsAllowed() || !$('url').value.trim();
}

function renderStart() {
  const hasInput = pending.length > 0 || (urlDownloadsAllowed() && $('url').value.trim().length > 0);
  $('start').disabled = uploading || resolving || sessionResolving || !hasInput || !chosenPurposes().length;
  const cancelBtn = $('cancel-upload');
  if (cancelBtn) cancelBtn.hidden = !uploading;
}

function renderJobs() {
  const nodes = [];
  const finished = state.jobs.filter((job) => job.status === 'done' || job.status === 'error');
  if (finished.length) {
    const totalBytes = state.hosted
      ? 0
      : finished.reduce((sum, job) => sum + (Number(job.cache_bytes) || 0), 0);
    const sizeText = totalBytes > 0 ? megabytes(totalBytes) : '';
    nodes.push(
      el('div', { class: 'jobs-bar' },
        el('span', {}, t('historySummary', finished.length, sizeText)),
        el('button', {
          type: 'button',
          class: 'plain',
          title: state.hosted ? t('clearHistoryTipHosted') : t('clearHistoryTip'),
          onclick: clearHistory,
        }, t('clearHistory'))),
    );
  }
  nodes.push(...state.jobs.map(jobView));
  $('jobs').replaceChildren(...nodes);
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

function renderHostedNote() {
  const elNote = $('hosted-note');
  if (!elNote) return;
  if (!state.hosted) {
    elNote.hidden = true;
    elNote.textContent = '';
    return;
  }
  const parts = [];
  if (state.max_upload_bytes) parts.push(t('hostedSizeLimit', megabytes(state.max_upload_bytes)));
  if (state.max_duration_seconds) {
    parts.push(t('hostedDurLimit', Math.round((state.max_duration_seconds / 60) * 10) / 10));
  }
  elNote.textContent = t('hostedSummary', parts);
  elNote.hidden = false;
}

function donateKeys() {
  if (!state.hosted || !Array.isArray(state.donate)) return [];
  return state.donate.filter((key) => key === 'wechat' || key === 'alipay');
}

function renderDonateGrid() {
  const grid = $('donate-grid');
  if (!grid) return;
  const labels = t('donateLabels') || {};
  grid.replaceChildren(
    ...donateKeys().map((key) => {
      const label = labels[key] || key;
      return el(
        'div',
        { class: 'donate-card' },
        el(
          'div',
          { class: 'donate-qr' },
          el('img', { src: `/api/donate/${key}`, alt: label, loading: 'lazy' }),
        ),
        el('div', { class: 'donate-label' }, label),
      );
    }),
  );
}

const DONATE_THANKS_MIN_MS = 5000;
const DONATE_THANKS_MAX_RELOAD_MS = 30 * 60 * 1000;
const DONATE_OPEN_AT_KEY = 'autodrum_donate_opened_at';
const DONATE_THANKED_DAY_KEY = 'autodrum_donate_thanked_day';
const DONATE_DAILY_CACHE = new Map();
const DONATE_DAILY_INFLIGHT = new Map();
let donateOpenedAt = null;
let donateThanksDateObj = null;

function localDateKey(d = new Date()) {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${y}-${m}-${day}`;
}

function localMonthDayKey(d = new Date()) {
  const m = String(d.getMonth() + 1).padStart(2, '0');
  const day = String(d.getDate()).padStart(2, '0');
  return `${m}-${day}`;
}

function readDonateOpenedAt() {
  if (typeof sessionStorage === 'undefined') return null;
  try {
    const raw = sessionStorage.getItem(DONATE_OPEN_AT_KEY);
    if (!raw) return null;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? n : null;
  } catch {
    return null;
  }
}

function writeDonateOpenedAt(ts) {
  if (typeof sessionStorage === 'undefined') return;
  try {
    sessionStorage.setItem(DONATE_OPEN_AT_KEY, String(ts));
  } catch {
    /* private mode or storage full */
  }
}

function clearDonateOpenedAt() {
  if (typeof sessionStorage === 'undefined') return;
  try {
    sessionStorage.removeItem(DONATE_OPEN_AT_KEY);
  } catch {
    /* storage unavailable */
  }
}

function prefetchDonateDaily(d = new Date()) {
  if (!donateKeys().length || typeof fetch !== 'function') return null;
  const dayKey = localMonthDayKey(d);
  if (DONATE_DAILY_CACHE.has(dayKey)) return Promise.resolve(DONATE_DAILY_CACHE.get(dayKey));
  if (DONATE_DAILY_INFLIGHT.has(dayKey)) return DONATE_DAILY_INFLIGHT.get(dayKey);
  let req;
  try {
    req = Promise.resolve(fetch(`/api/donate/daily?day=${encodeURIComponent(dayKey)}`));
  } catch {
    return null;
  }
  const done = req
    .then((resp) => (resp && resp.ok ? resp.json() : null))
    .then((payload) => {
      if (payload && typeof payload.zh === 'string' && typeof payload.en === 'string') {
        const entry = { zh: payload.zh, en: payload.en };
        DONATE_DAILY_CACHE.set(dayKey, entry);
        const card = $('donate-thanks');
        if (card && !card.hidden && localMonthDayKey(donateThanksDateObj || new Date()) === dayKey) {
          renderDonateThanks();
        }
        return entry;
      }
      return null;
    })
    .catch(() => null)
    .finally(() => {
      DONATE_DAILY_INFLIGHT.delete(dayKey);
    });
  DONATE_DAILY_INFLIGHT.set(dayKey, done);
  return done;
}

function getDonateThanksCopy(d = new Date()) {
  const dailyBody = DONATE_DAILY_CACHE.get(localMonthDayKey(d))?.[lang];
  return {
    title: t('donateThanksTitle'),
    body: dailyBody || t('donateThanksBody'),
    dateText: t('donateThanksDate', d.getMonth() + 1, d.getDate()),
  };
}

function hideDonateThanks() {
  const card = $('donate-thanks');
  if (card) card.hidden = true;
}

function renderDonateThanks() {
  const card = $('donate-thanks');
  if (!card) return;
  if (!donateKeys().length) {
    card.hidden = true;
    return;
  }
  const d = donateThanksDateObj || new Date();
  const copy = getDonateThanksCopy(d);
  const titleEl = $('donate-thanks-title');
  const dateEl = $('donate-thanks-date');
  const bodyEl = $('donate-thanks-body');
  const closeEl = $('donate-thanks-close');
  if (titleEl) titleEl.textContent = copy.title;
  if (dateEl) dateEl.textContent = copy.dateText;
  if (bodyEl) bodyEl.textContent = copy.body;
  if (closeEl) closeEl.setAttribute('aria-label', t('donateClose'));
}

function showDonateThanks(d = new Date()) {
  const card = $('donate-thanks');
  if (!card) return;
  donateThanksDateObj = d;
  renderDonateThanks();
  card.hidden = false;
  prefetchDonateDaily(d);
}

function maybeShowDonateThanks(openedAt) {
  if (!openedAt || !donateKeys().length) return;
  const elapsed = Date.now() - openedAt;
  if (elapsed < DONATE_THANKS_MIN_MS) return;
  const today = localDateKey();
  if (store.get(DONATE_THANKED_DAY_KEY) === today) return;
  store.set(DONATE_THANKED_DAY_KEY, today);
  showDonateThanks(new Date());
}

function renderDonate() {
  const footer = $('donate-footer');
  const donateRow = $('donate-row');
  const modal = $('donate-modal');
  const closeBtn = $('donate-close');
  if (!footer || !modal) return;
  const keys = donateKeys();
  if (donateRow) donateRow.hidden = keys.length === 0;
  footer.hidden = keys.length === 0 && !state.hosted;
  if (closeBtn) closeBtn.setAttribute('aria-label', t('donateClose'));
  if (!keys.length) {
    modal.hidden = true;
    hideDonateThanks();
    return;
  }
  if (!modal.hidden) renderDonateGrid();
  if (modal.hidden && donateOpenedAt === null) {
    const savedAt = readDonateOpenedAt();
    if (savedAt !== null) {
      clearDonateOpenedAt();
      const elapsed = Date.now() - savedAt;
      if (elapsed >= DONATE_THANKS_MIN_MS && elapsed <= DONATE_THANKS_MAX_RELOAD_MS) {
        maybeShowDonateThanks(savedAt);
      }
    }
  }
  renderDonateThanks();
}

function openDonateModal() {
  const modal = $('donate-modal');
  if (!modal || !donateKeys().length) return;
  donateOpenedAt = Date.now();
  writeDonateOpenedAt(donateOpenedAt);
  hideDonateThanks();
  prefetchDonateDaily(new Date());
  renderDonateGrid();
  modal.hidden = false;
  const body = $('donate-body');
  if (body) body.scrollTop = 0;
  $('donate-close')?.focus();
}

function closeDonateModal() {
  const modal = $('donate-modal');
  if (!modal || modal.hidden) return;
  modal.hidden = true;
  const openedAt = donateOpenedAt ?? readDonateOpenedAt();
  donateOpenedAt = null;
  clearDonateOpenedAt();
  maybeShowDonateThanks(openedAt);
}

// Feedback (hosted only) ----------------------------------------------------------------------

const FEEDBACK_CLIENT_KEY = 'autodrum_feedback_client';
const FEEDBACK_ACKED_KEY = 'autodrum_feedback_acked';
const FEEDBACK_MAX_CHARS = 1000;
const FEEDBACK_POLL_MIN_MS = 30000;

let feedbackClientId = null;
let feedbackSending = false;
let feedbackStatusError = '';
let feedbackReplyQueue = [];
let feedbackToast = null;
let feedbackLastCheckAt = 0;
let feedbackCheckInflight = null;
let feedbackAckedIds = new Set();

function loadFeedbackAckedIds() {
  try {
    const raw = JSON.parse(store.get(FEEDBACK_ACKED_KEY) || '[]');
    if (Array.isArray(raw)) {
      return new Set(raw.filter((id) => typeof id === 'string' && id).slice(-50));
    }
  } catch { /* ignore malformed storage */ }
  return new Set();
}

function saveFeedbackAckedId(id) {
  if (!id) return;
  feedbackAckedIds.add(id);
  const recent = [...feedbackAckedIds].slice(-50);
  feedbackAckedIds = new Set(recent);
  store.set(FEEDBACK_ACKED_KEY, JSON.stringify(recent));
}

function isFeedbackEnabled() {
  return Boolean(state.hosted && state.feedback !== false);
}

function readFeedbackClientId() {
  const val = store.get(FEEDBACK_CLIENT_KEY);
  return typeof val === 'string' && /^[A-Za-z0-9_-]{16,64}$/.test(val) ? val : null;
}

function writeFeedbackClientId(id) {
  if (typeof id !== 'string' || !/^[A-Za-z0-9_-]{16,64}$/.test(id)) return;
  feedbackClientId = id;
  store.set(FEEDBACK_CLIENT_KEY, id);
}

function formatFeedbackSnippet(text) {
  const collapsed = String(text || '').replace(/\s+/g, ' ').trim();
  if (collapsed.length <= 42) return collapsed;
  return `${collapsed.slice(0, 42)}…`;
}

function setFeedbackStatus(text, isError = false) {
  const node = $('feedback-status');
  if (!node) return;
  node.textContent = text || '';
  node.classList.toggle('error', Boolean(text && isError));
}

function updateFeedbackFormState() {
  const input = $('feedback-input');
  const count = $('feedback-count');
  const submitBtn = $('feedback-submit');
  if (input) input.placeholder = t('feedbackPlaceholder');
  const len = input ? input.value.length : 0;
  if (count) count.textContent = `${len} / ${FEEDBACK_MAX_CHARS}`;
  if (submitBtn) {
    submitBtn.disabled = feedbackSending;
    submitBtn.textContent = feedbackSending ? t('feedbackSending') : t('feedbackSubmit');
  }
}

function donateThanksVisible() {
  const card = $('donate-thanks');
  return Boolean(card && !card.hidden);
}

function renderFeedbackToast() {
  const card = $('feedback-toast');
  if (!card) return;
  const closeEl = $('feedback-toast-close');
  if (closeEl) closeEl.setAttribute('aria-label', t('donateClose'));
  if (!feedbackToast || !isFeedbackEnabled()) {
    card.hidden = true;
    return;
  }
  if (feedbackToast.kind === 'reply' && donateThanksVisible()) {
    card.hidden = true;
    return;
  }
  const titleEl = $('feedback-toast-title');
  const dateEl = $('feedback-toast-date');
  const quoteEl = $('feedback-toast-quote');
  const bodyEl = $('feedback-toast-body');
  if (feedbackToast.kind === 'submitted') {
    const d = feedbackToast.date || new Date();
    if (titleEl) titleEl.textContent = t('feedbackSubmittedTitle');
    if (dateEl) dateEl.textContent = t('donateThanksDate', d.getMonth() + 1, d.getDate());
    if (quoteEl) {
      quoteEl.textContent = '';
      quoteEl.hidden = true;
    }
    if (bodyEl) bodyEl.textContent = t('feedbackSubmittedBody');
  } else if (feedbackToast.kind === 'reply') {
    const item = feedbackToast.item || {};
    const ts = Number(item.replied_at);
    const d = Number.isFinite(ts) && ts > 0 ? new Date(ts * 1000) : new Date();
    const snippet = formatFeedbackSnippet(item.text);
    if (titleEl) titleEl.textContent = t('feedbackReplyTitle');
    if (dateEl) dateEl.textContent = t('donateThanksDate', d.getMonth() + 1, d.getDate());
    if (quoteEl) {
      if (snippet) {
        quoteEl.textContent = t('feedbackQuote', snippet);
        quoteEl.hidden = false;
      } else {
        quoteEl.textContent = '';
        quoteEl.hidden = true;
      }
    }
    if (bodyEl) bodyEl.textContent = String(item.reply || '');
  }
  card.hidden = false;
}

function maybeShowNextFeedbackToast() {
  if (!isFeedbackEnabled()) return;
  if (feedbackToast) {
    renderFeedbackToast();
    return;
  }
  if (donateThanksVisible()) return;
  while (feedbackReplyQueue.length > 0) {
    const next = feedbackReplyQueue.shift();
    if (!next || !next.id || feedbackAckedIds.has(next.id)) continue;
    feedbackToast = { kind: 'reply', item: next };
    renderFeedbackToast();
    return;
  }
}

function enqueueFeedbackReplies(items) {
  if (!Array.isArray(items) || !items.length) return;
  const known = new Set(feedbackReplyQueue.map((it) => it && it.id));
  if (feedbackToast?.kind === 'reply' && feedbackToast.item?.id) {
    known.add(feedbackToast.item.id);
  }
  for (const item of items) {
    if (!item || typeof item !== 'object') continue;
    const id = typeof item.id === 'string' ? item.id : '';
    const reply = typeof item.reply === 'string' ? item.reply.trim() : '';
    if (!id || !reply || feedbackAckedIds.has(id) || known.has(id)) continue;
    known.add(id);
    feedbackReplyQueue.push(item);
  }
  maybeShowNextFeedbackToast();
}

function ackFeedbackReply(id) {
  if (!id) return;
  const cid = feedbackClientId || readFeedbackClientId();
  const headers = { 'Content-Type': 'application/json' };
  if (cid) headers['X-Feedback-Client'] = cid;
  Promise.resolve(waitForSessionReady())
    .then(() => api('POST', '/api/feedback/ack', JSON.stringify({ id }), headers, { keepalive: true }))
    .catch(() => { /* local acked cache prevents immediate re-popup */ });
}

function dismissFeedbackToast() {
  const current = feedbackToast;
  feedbackToast = null;
  const card = $('feedback-toast');
  if (card) card.hidden = true;
  if (current?.kind === 'reply' && current.item?.id) {
    saveFeedbackAckedId(current.item.id);
    ackFeedbackReply(current.item.id);
  }
  maybeShowNextFeedbackToast();
}

function renderFeedback() {
  const footer = $('donate-footer');
  const row = $('feedback-row');
  const modal = $('feedback-modal');
  const closeBtn = $('feedback-close');
  const enabled = isFeedbackEnabled();
  if (row) row.hidden = !enabled;
  if (footer) footer.hidden = !enabled && donateKeys().length === 0;
  if (closeBtn) closeBtn.setAttribute('aria-label', t('donateClose'));
  if (!enabled) {
    if (modal) modal.hidden = true;
    const card = $('feedback-toast');
    if (card) card.hidden = true;
    return;
  }
  updateFeedbackFormState();
  if (feedbackStatusError) setFeedbackStatus(feedbackStatusError, true);
  renderFeedbackToast();
}

function openFeedbackModal() {
  const modal = $('feedback-modal');
  if (!modal || !isFeedbackEnabled()) return;
  feedbackStatusError = '';
  setFeedbackStatus('');
  updateFeedbackFormState();
  modal.hidden = false;
  const body = $('feedback-body');
  if (body) body.scrollTop = 0;
  $('feedback-input')?.focus();
}

function closeFeedbackModal() {
  const modal = $('feedback-modal');
  if (!modal || modal.hidden) return;
  modal.hidden = true;
  feedbackStatusError = '';
  setFeedbackStatus('');
}

async function submitFeedback() {
  if (feedbackSending || !isFeedbackEnabled()) return;
  const input = $('feedback-input');
  const text = (input?.value || '').replace(/\r\n?/g, '\n').trim();
  if (!text) {
    feedbackStatusError = t('feedbackEmpty');
    setFeedbackStatus(feedbackStatusError, true);
    input?.focus();
    return;
  }
  if (text.length > FEEDBACK_MAX_CHARS) {
    feedbackStatusError = t('feedbackTooLong', FEEDBACK_MAX_CHARS);
    setFeedbackStatus(feedbackStatusError, true);
    return;
  }
  feedbackSending = true;
  feedbackStatusError = '';
  setFeedbackStatus('');
  updateFeedbackFormState();
  try {
    await waitForSessionReady();
    const cid = feedbackClientId || readFeedbackClientId();
    const headers = { 'Content-Type': 'application/json' };
    if (cid) headers['X-Feedback-Client'] = cid;
    const res = await api(
      'POST',
      '/api/feedback',
      JSON.stringify({ text, lang }),
      headers,
      { context: 'feedback' },
    );
    if (res && res.client_id) writeFeedbackClientId(res.client_id);
    if (input) input.value = '';
    closeFeedbackModal();
    hideDonateThanks();
    feedbackToast = { kind: 'submitted', date: new Date() };
    renderFeedbackToast();
  } catch (err) {
    if (err?.code === 'feedback_rate_limit') {
      const waitMin = Math.max(1, Math.ceil((err.retryAfter || 60) / 60));
      feedbackStatusError = t('feedbackRateLimit', waitMin);
    } else if (err?.code === 'feedback_empty') {
      feedbackStatusError = t('feedbackEmpty');
    } else if (err?.code === 'feedback_too_long') {
      feedbackStatusError = t('feedbackTooLong', FEEDBACK_MAX_CHARS);
    } else {
      feedbackStatusError = t('feedbackFailed');
    }
    setFeedbackStatus(feedbackStatusError, true);
  } finally {
    feedbackSending = false;
    updateFeedbackFormState();
  }
}

function checkFeedbackReplies(opts = {}) {
  const force = Boolean(opts.force);
  if (!isFeedbackEnabled() || typeof fetch !== 'function') return null;
  const cid = feedbackClientId || readFeedbackClientId();
  if (!cid) return null;
  const nowMs = Date.now();
  if (!force && nowMs - feedbackLastCheckAt < FEEDBACK_POLL_MIN_MS) return null;
  if (feedbackCheckInflight) return feedbackCheckInflight;
  feedbackLastCheckAt = nowMs;
  const headers = { 'X-Feedback-Client': cid };
  let req;
  try {
    req = Promise.resolve(fetch('/api/feedback/replies', { cache: 'no-store', headers }));
  } catch {
    return null;
  }
  const done = req
    .then((resp) => (resp && resp.ok ? resp.json() : null))
    .then((data) => {
      if (!data || typeof data !== 'object') return;
      if (data.client_id) writeFeedbackClientId(data.client_id);
      if (Array.isArray(data.replies) && data.replies.length) {
        enqueueFeedbackReplies(data.replies);
      }
    })
    .catch(() => { /* ignore transient network hiccup */ })
    .finally(() => {
      feedbackCheckInflight = null;
    });
  feedbackCheckInflight = done;
  return done;
}

function initFeedback(bootState) {
  feedbackAckedIds = loadFeedbackAckedIds();
  if (!isFeedbackEnabled()) return;
  if (bootState && typeof bootState.feedback_client_id === 'string' && bootState.feedback_client_id) {
    writeFeedbackClientId(bootState.feedback_client_id);
    if (Array.isArray(bootState.feedback_replies) && bootState.feedback_replies.length) {
      enqueueFeedbackReplies(bootState.feedback_replies);
    }
    return;
  }
  const saved = readFeedbackClientId();
  if (saved) {
    feedbackClientId = saved;
    void checkFeedbackReplies({ force: true });
  }
}

function render() {
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  for (const node of document.querySelectorAll('[data-t]')) node.textContent = t(node.dataset.t);
  $('lang').textContent = lang === 'zh' ? 'EN' : '中文';
  renderThemeBtn();
  const gh = $('github-link');
  if (gh) {
    gh.hidden = !state.hosted;
    const tip = t('githubTip');
    gh.title = tip;
    gh.setAttribute('aria-label', tip);
  }
  $('drop-label').textContent = t(state.hosted ? 'dropHosted' : 'drop');
  $('pick-dir').hidden = Boolean(state.hosted);
  $('url-row').hidden = !urlDownloadsAllowed();
  $('out-row').hidden = Boolean(state.hosted);
  $('url').placeholder = t('linkHint');
  renderHostedNote();
  const purposes = chosenPurposes();
  const needsMuseScore = purposes.includes('read') || purposes.includes('edit');
  $('purpose-note').textContent = !purposes.length ? t('noPurpose')
    : needsMuseScore && !state.musescore ? t('museScoreNote') : '';
  // Only the score files (看谱, 改谱) print a title and byline.
  $('byline-row').hidden = !needsMuseScore;
  $('byline').placeholder = t('bylineHint');
  renderAddUrl();
  renderStatus();
  renderStart();
  renderJobs();
  renderDonate();
  renderFeedback();
}

function tick() {
  for (const node of document.querySelectorAll('[data-since]')) {
    node.textContent = seconds(now() - Number(node.dataset.since));
  }
}

function say(text, isError = false) {
  const message = $('message');
  const displayText = text ? (isError ? formatUserError(text) : text) : '';
  message.textContent = displayText;
  message.classList.toggle('error', isError);
}

// Live updates --------------------------------------------------------------------------------

const stateChangeWaiters = new Set();

function apply(event) {
  if (event.type === 'state') {
    state = event.state;
    skew = state.now - Date.now() / 1000;
    if (!state.hosted && !$('out').value) $('out').value = store.get('out') || state.output_dir;
  } else if (event.type === 'warmup') {
    state.warmup = event.warmup;
  } else if (event.type === 'job') {
    const index = state.jobs.findIndex((job) => job.id === event.job.id);
    if (index < 0) state.jobs.push(event.job);
    else state.jobs[index] = event.job;
  } else if (event.type === 'remove') {
    state.jobs = state.jobs.filter((job) => job.id !== event.id);
  }
  render();
  for (const notify of [...stateChangeWaiters]) {
    try { notify(); } catch { /* ignore waiter error */ }
  }
}

const HOSTED_SESSION_KEY = 'autodrum_hosted_session';
let sessionReadyPromise = null;
let sessionResolving = false;
let activeEventSource = null;
let stateSyncTimer = null;
let stateSyncInflight = null;

function readSavedHostedSessions() {
  const out = [];
  const seen = new Set();
  const storages = [
    typeof sessionStorage !== 'undefined' ? sessionStorage : null,
    typeof localStorage !== 'undefined' ? localStorage : null,
  ];
  for (const st of storages) {
    if (!st) continue;
    try {
      const item = JSON.parse(st.getItem(HOSTED_SESSION_KEY) || 'null');
      if (item && typeof item.sid === 'string' && item.sid && typeof item.token === 'string' && item.token) {
        if (!seen.has(item.sid)) {
          seen.add(item.sid);
          out.push({ sid: item.sid, token: item.token });
        }
      }
    } catch {
      /* storage unavailable */
    }
  }
  return out;
}

function writeSavedHostedSession(sid, token) {
  if (!sid || !token) return;
  const payload = JSON.stringify({ sid, token });
  for (const st of [
    typeof sessionStorage !== 'undefined' ? sessionStorage : null,
    typeof localStorage !== 'undefined' ? localStorage : null,
  ]) {
    if (!st) continue;
    try {
      st.setItem(HOSTED_SESSION_KEY, payload);
    } catch {
      /* storage unavailable */
    }
  }
}

function syncStateFromServer() {
  if (stateSyncInflight) return stateSyncInflight;
  const url = activeSid ? `/api/state?sid=${encodeURIComponent(activeSid)}` : '/api/state';
  const task = (async () => {
    try {
      const res = await fetch(url, { cache: 'no-store' });
      const data = await res.json().catch(() => null);
      if (
        res.ok
        && data
        && typeof data === 'object'
        && Array.isArray(data.jobs)
        && (!activeSid || data.session_ok !== false)
      ) {
        apply({ type: 'state', state: data });
        return data;
      }
      return null;
    } catch {
      return null;
    } finally {
      stateSyncInflight = null;
    }
  })();
  stateSyncInflight = task;
  return task;
}

function scheduleStateSync(delayMs = 1500) {
  if (typeof setTimeout !== 'function') {
    void syncStateFromServer();
    return;
  }
  if (stateSyncTimer !== null) return;
  stateSyncTimer = setTimeout(() => {
    stateSyncTimer = null;
    void syncStateFromServer();
  }, delayMs);
}

async function waitForSessionReady() {
  if (!sessionReadyPromise) return;
  try {
    await sessionReadyPromise;
  } catch {
    /* session recovery fallback already handled */
  }
}

function attachEventStream(url) {
  if (activeEventSource && typeof activeEventSource.close === 'function') {
    try { activeEventSource.close(); } catch { /* ignore */ }
  }
  const es = new EventSource(url);
  es.onmessage = (m) => {
    try {
      apply(JSON.parse(m.data));
    } catch {
      /* ignore malformed frame */
    }
  };
  es.onerror = () => scheduleStateSync(1500);
  activeEventSource = es;
}

async function startEvents() {
  if (!activeSid) {
    sessionReadyPromise = Promise.resolve();
    attachEventStream('/api/events');
    return sessionReadyPromise;
  }
  const run = (async () => {
    sessionResolving = true;
    if (typeof renderStart === 'function') renderStart();
    try {
      const hasCurrentJobs = Array.isArray(state.jobs) && state.jobs.length > 0;
      if (!hasCurrentJobs) {
        const savedList = readSavedHostedSessions();
        for (const saved of savedList) {
          if (saved.sid === activeSid) break;
          try {
            const res = await fetch(`/api/state?sid=${encodeURIComponent(saved.sid)}`, { cache: 'no-store' });
            const data = await res.json().catch(() => null);
            if (res.ok && data && data.session_ok === true) {
              activeSid = saved.sid;
              activeToken = saved.token;
              apply({ type: 'state', state: data });
              break;
            }
          } catch {
            /* ignore network hiccup and try next candidate or current page session */
          }
        }
      }
      writeSavedHostedSession(activeSid, activeToken);
    } finally {
      sessionResolving = false;
      if (typeof renderStart === 'function') renderStart();
    }
    attachEventStream(`/api/events?sid=${encodeURIComponent(activeSid)}`);
  })();
  sessionReadyPromise = run;
  return run;
}

startEvents();
if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    const hasActiveJob = (state.jobs || []).some(
      (j) => j.status === 'queued' || j.status === 'downloading' || j.status === 'running',
    );
    if (activeEventSource?.readyState === 2 || hasActiveJob) {
      void syncStateFromServer();
    }
    if (isFeedbackEnabled()) {
      void checkFeedbackReplies();
    }
  });
}

// Choosing files ------------------------------------------------------------------------------

function probeLocalMediaDuration(file, timeoutMs = 2500) {
  if (
    typeof URL === 'undefined' ||
    typeof URL.createObjectURL !== 'function' ||
    typeof document === 'undefined' ||
    typeof document.createElement !== 'function'
  ) {
    return Promise.resolve(null);
  }
  if (/\.(wma|mkv)$/i.test(file?.name || '')) {
    return Promise.resolve(null);
  }
  const isVideo = VIDEO_EXT.test(file?.name || '') || /^video\//i.test(file?.type || '');
  const media = document.createElement(isVideo ? 'video' : 'audio');
  if (!media) return Promise.resolve(null);
  media.preload = 'metadata';
  media.muted = true;
  let objectUrl;
  try {
    objectUrl = URL.createObjectURL(file);
  } catch {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    let done = false;
    let timer = null;
    const finish = (val) => {
      if (done) return;
      done = true;
      if (timer !== null) clearTimeout(timer);
      media.onloadedmetadata = null;
      media.ondurationchange = null;
      media.onerror = null;
      try {
        if (typeof media.removeAttribute === 'function') media.removeAttribute('src');
        if (typeof media.load === 'function') media.load();
      } catch {
        /* ignore cleanup errors */
      }
      try {
        if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(objectUrl);
      } catch {
        /* ignore revoke errors */
      }
      resolve(Number.isFinite(val) && val > 0 ? val : null);
    };
    const readDuration = () => {
      if (Number.isFinite(media.duration) && media.duration > 0) finish(media.duration);
    };
    media.onloadedmetadata = readDuration;
    media.ondurationchange = readDuration;
    media.onerror = () => finish(null);
    timer = setTimeout(() => finish(null), timeoutMs);
    media.src = objectUrl;
    if (typeof media.load === 'function') media.load();
  });
}

function formatExceededMinutes(durationSec, maxSec) {
  const maxMin = Math.round((maxSec / 60) * 10) / 10;
  const rawMin = (durationSec / 60).toFixed(1);
  const actualMin = Number(rawMin) <= maxMin
    ? (Math.ceil((durationSec / 60) * 10) / 10).toFixed(1)
    : rawMin;
  return { actualMin, maxMin };
}

async function addFiles(items) {
  const known = new Set(pending.map((item) => item.path));
  const skipped = [];
  const candidates = [];
  let limitErr = '';
  for (const item of items) {
    const base = item.path.split('/').pop();
    if (base.startsWith('.') || known.has(item.path)) continue;
    if (!AUDIO.test(base)) {
      skipped.push(base);
      continue;
    }
    if (state.hosted && state.max_upload_bytes && item.file.size > state.max_upload_bytes) {
      limitErr = t('tooLarge', megabytes(item.file.size), megabytes(state.max_upload_bytes));
      continue;
    }
    known.add(item.path);
    candidates.push({ item, base });
  }
  const durations = (state.hosted && state.max_duration_seconds > 0 && candidates.length)
    ? await Promise.all(candidates.map(({ item }) => probeLocalMediaDuration(item.file)))
    : null;
  for (let idx = 0; idx < candidates.length; idx += 1) {
    const { item, base } = candidates[idx];
    const duration = durations ? durations[idx] : null;
    if (duration !== null && duration > state.max_duration_seconds) {
      const { actualMin, maxMin } = formatExceededMinutes(duration, state.max_duration_seconds);
      limitErr = t('tooLong', actualMin, maxMin);
      continue;
    }
    if (pending.some((p) => p.path === item.path)) continue;
    item.type = 'file';
    item.stem = base.replace(/\.[^.]+$/, '');
    item.title = item.stem;
    pending.push(item);
  }
  if (limitErr) say(limitErr, true);
  else say(skipped.length ? t('skippedFiles', skipped) : '');
  renderPending();
}

async function addUrl() {
  const raw = $('url').value.trim();
  if (!raw || resolving || uploading || !urlDownloadsAllowed()) return false;
  resolving = true;
  renderAddUrl();
  renderStart();
  say(t('resolving'));
  try {
    const data = await api(
      'POST', '/api/resolve', JSON.stringify({ url: raw }),
      { 'Content-Type': 'application/json' },
      { context: 'resolve' },
    );
    if (!pending.some((item) => item.type === 'url' && item.url === data.url)) {
      const title = data.title || data.url;
      pending.push({
        type: 'url',
        url: data.url,
        path: data.url,
        stem: title,
        title,
        duration: data.duration,
        source: data.source,
      });
    }
    $('url').value = '';
    say('');
    renderPending();
    return true;
  } catch (err) {
    say(err.message, true);
    return false;
  } finally {
    resolving = false;
    renderAddUrl();
    renderStart();
  }
}

async function droppedFiles(transfer) {
  const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...transfer.files].map((file) => ({ file, path: file.name }));
  const found = [];
  const walk = async (entry) => {
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      found.push({ file, path: entry.fullPath.replace(/^\//, '') });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const entry of entries) await walk(entry);
  return found;
}

const drop = $('drop');
window.addEventListener('dragover', (event) => event.preventDefault());
window.addEventListener('drop', (event) => event.preventDefault());
drop.addEventListener('dragover', () => drop.classList.add('over'));
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', async (event) => {
  drop.classList.remove('over');
  void addFiles(await droppedFiles(event.dataTransfer));
});

$('files').accept = EXTENSIONS.map((ext) => `.${ext}`).join(',');
$('pick-files').addEventListener('click', () => $('files').click());
$('pick-dir').addEventListener('click', () => $('dir').click());
$('files').addEventListener('change', (event) => {
  void addFiles([...event.target.files].map((file) => ({ file, path: file.name })));
  event.target.value = '';
});
$('dir').addEventListener('change', (event) => {
  void addFiles(
    [...event.target.files].map((file) => ({ file, path: file.webkitRelativePath || file.name })),
  );
  event.target.value = '';
});

// Options -------------------------------------------------------------------------------------

const kindInputs = [...document.querySelectorAll('input[name=kind]')];
const savedKind = store.get('kind');
for (const input of kindInputs) {
  input.checked = input.value === (savedKind || 'song');
  input.addEventListener('change', () => store.set('kind', input.value));
}
function chosenPurposes() {
  return [...document.querySelectorAll('input[name=purpose]:checked')].map((input) => input.value);
}

const savedPurposes = (store.get('purposes') ?? 'read').split(',');
for (const input of document.querySelectorAll('input[name=purpose]')) {
  input.checked = savedPurposes.includes(input.value);
  input.addEventListener('change', () => { store.set('purposes', chosenPurposes().join(',')); render(); });
}
$('out').addEventListener('change', () => store.set('out', $('out').value.trim()));
if (!state.hosted && !$('out').value) $('out').value = store.get('out') || state.output_dir || '';
$('byline').value = store.get('byline') || '';
$('byline').addEventListener('change', () => store.set('byline', $('byline').value.trim()));

$('pick-out').addEventListener('click', async () => {
  try {
    const result = await api('POST', '/api/pick-folder', JSON.stringify({ initial: $('out').value.trim() }));
    if (result.status === 'ok') {
      $('out').value = result.path;
      store.set('out', result.path);
    } else if (result.status === 'unsupported') {
      say(t('pickUnsupported'));
      $('out').focus();
    }
  } catch (err) {
    say(err.message, true);
  }
});

$('add-url').addEventListener('click', () => { addUrl(); });
$('url').addEventListener('input', () => { renderAddUrl(); renderStart(); });
$('url').addEventListener('keydown', (event) => {
  if (event.key === 'Enter') {
    event.preventDefault();
    addUrl();
  }
});

$('lang').addEventListener('click', () => {
  lang = lang === 'zh' ? 'en' : 'zh';
  store.set('lang', lang);
  render();
  renderPending();
});
$('theme-btn').addEventListener('click', toggleTheme);
$('donate-btn')?.addEventListener('click', openDonateModal);
$('donate-close')?.addEventListener('click', closeDonateModal);
$('donate-thanks-close')?.addEventListener('click', () => {
  hideDonateThanks();
  maybeShowNextFeedbackToast();
});
$('donate-modal')?.addEventListener('click', (event) => {
  if (event.target === $('donate-modal')) closeDonateModal();
});
$('feedback-btn')?.addEventListener('click', openFeedbackModal);
$('feedback-close')?.addEventListener('click', closeFeedbackModal);
$('feedback-modal')?.addEventListener('click', (event) => {
  if (event.target === $('feedback-modal')) closeFeedbackModal();
});
$('feedback-submit')?.addEventListener('click', () => { void submitFeedback(); });
$('feedback-input')?.addEventListener('input', updateFeedbackFormState);
$('feedback-input')?.addEventListener('keydown', (event) => {
  if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
    event.preventDefault();
    void submitFeedback();
  }
});
$('feedback-toast-close')?.addEventListener('click', dismissFeedbackToast);
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Escape') return;
  if ($('feedback-modal') && !$('feedback-modal').hidden) {
    closeFeedbackModal();
  } else if ($('donate-modal') && !$('donate-modal').hidden) {
    closeDonateModal();
  } else if ($('feedback-toast') && !$('feedback-toast').hidden) {
    dismissFeedbackToast();
  } else if ($('donate-thanks') && !$('donate-thanks').hidden) {
    hideDonateThanks();
    maybeShowNextFeedbackToast();
  }
});
window.addEventListener('storage', (event) => {
  if (event.key === 'theme') {
    applyTheme(event.newValue === 'light' || event.newValue === 'dark' ? event.newValue : null);
  }
});
themeQuery?.addEventListener?.('change', () => {
  if (!themePref) renderThemeBtn();
});

function createCancelSignal() {
  const listeners = new Set();
  const signal = {
    aborted: false,
    abort() {
      if (signal.aborted) return;
      signal.aborted = true;
      for (const fn of [...listeners]) {
        try { fn(); } catch { /* ignore abort listener error */ }
      }
      listeners.clear();
    },
    addEventListener(ev, fn) {
      if (ev === 'abort' && typeof fn === 'function') listeners.add(fn);
    },
    removeEventListener(ev, fn) {
      if (ev === 'abort') listeners.delete(fn);
    },
  };
  return signal;
}

function countActiveSessionJobs() {
  return (state.jobs || []).filter(
    (j) => j.status === 'queued' || j.status === 'downloading' || j.status === 'running',
  ).length;
}

function hostedMaxActiveJobs() {
  if (!state.hosted) return Infinity;
  const n = Number(state.max_active_jobs);
  return Number.isFinite(n) && n > 0 ? Math.floor(n) : 3;
}

function classifyQuotaWait(err) {
  if (!state.hosted || !err) return null;
  const status = Number(err.status);
  const code = String(err.code || '');
  const text = String(err.rawError || err.message || '');
  const retry = Number.isFinite(err.retryAfter) && err.retryAfter > 0 ? Math.ceil(err.retryAfter) : null;
  if (status === 429 && (code === 'session_active_limit' || /too many active jobs/i.test(text))) {
    return { kind: 'slot', retryAfter: retry || 10 };
  }
  if (status === 429 && (code === 'rate_limit' || /rate limit/i.test(text))) {
    return { kind: 'rate_limit', retryAfter: retry || 60 };
  }
  if (status === 503 && (code === 'server_busy' || /server is busy/i.test(text))) {
    return { kind: 'busy', retryAfter: retry || 15 };
  }
  return null;
}

async function reconcileUncertainUpload(item, beforeIds) {
  const fresh = await syncStateFromServer();
  const jobs = Array.isArray(fresh?.jobs) ? fresh.jobs : (Array.isArray(state.jobs) ? state.jobs : []);
  const baseName = String(item?.path || '').split('/').pop();
  const title = String(item?.title || '').trim();
  for (const job of jobs) {
    if (!job || !job.id || beforeIds.has(job.id)) continue;
    if (
      (item.path && job.filename === item.path)
      || (baseName && job.filename === baseName)
      || (title && job.filename === title)
      || (item.url && job.source_url === item.url)
    ) {
      return job;
    }
  }
  return null;
}

function waitInterruptible(ms, signal, { wakeOnState = false } = {}) {
  if (signal?.aborted) return Promise.resolve('abort');
  return new Promise((resolve) => {
    let done = false;
    let timer = null;
    const finish = (reason) => {
      if (done) return;
      done = true;
      if (timer !== null && typeof clearTimeout === 'function') clearTimeout(timer);
      if (signal && typeof signal.removeEventListener === 'function') {
        signal.removeEventListener('abort', onAbort);
      }
      if (wakeOnState) stateChangeWaiters.delete(onState);
      resolve(reason);
    };
    const onAbort = () => finish('abort');
    const onState = () => finish('state');
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener('abort', onAbort);
    }
    if (wakeOnState) stateChangeWaiters.add(onState);
    if (typeof setTimeout === 'function') {
      timer = setTimeout(() => finish('timer'), Math.max(0, ms));
    } else {
      finish('timer');
    }
  });
}

async function waitForActiveSlot(
  maxActive,
  getInFlight,
  signal,
  { onWait, pollMs = 4000, hasWork = () => true } = {},
) {
  while (!signal.aborted && hasWork() && (countActiveSessionJobs() + getInFlight()) >= maxActive) {
    if (typeof onWait === 'function') onWait();
    const why = await waitInterruptible(pollMs, signal, { wakeOnState: true });
    if (why === 'abort' || signal.aborted) return false;
    if (why === 'timer') {
      await syncStateFromServer();
    }
  }
  return !signal.aborted;
}

async function waitWithCountdown(waitSeconds, signal, { onTick, tickMs = 1000 } = {}) {
  let remaining = Math.max(1, Math.ceil(waitSeconds));
  while (remaining > 0 && !signal.aborted) {
    if (typeof onTick === 'function') onTick(remaining);
    const why = await waitInterruptible(tickMs, signal);
    if (why === 'abort' || signal.aborted) return false;
    remaining -= 1;
  }
  return !signal.aborted;
}

let activeUploadCancel = null;

$('cancel-upload')?.addEventListener('click', () => {
  activeUploadCancel?.abort();
});

async function runUploadBatch(batch, opts = {}) {
  const {
    kind = 'song',
    chosen = [],
    purposes = '',
    byline = '',
    out = '',
    signal = createCancelSignal(),
    uploadOpts = {},
    pollMs = 4000,
    tickMs = 1000,
  } = opts;
  const hasFiles = batch.some((item) => item.type !== 'url');
  const maxActive = hostedMaxActiveJobs();
  const trackers = batch.map((item) => ({
    loaded: 0,
    total: item.type === 'url' ? 0 : (Number(item.file?.size) || 0),
    phase: item.type === 'url' ? 'submitting' : 'queued',
    done: false,
  }));
  const queue = batch.map((item, idx) => ({ item, idx }));
  let inFlight = 0;
  let completed = 0;
  let fatalAborted = false;
  let firstError = null;
  let recoveredNote = false;
  let sharedWaitPromise = null;
  const submittedIds = [];

  const renderUploadProgress = () => {
    const idxShown = Math.min(batch.length, completed + 1);
    if (!hasFiles) {
      say(t('submitting', idxShown, batch.length));
      return;
    }
    const fileTrackers = trackers.filter((_, idx) => batch[idx].type !== 'url');
    const loadedBytes = fileTrackers.reduce((sum, tr) => sum + (tr.done ? tr.total : tr.loaded), 0);
    const totalBytes = fileTrackers.reduce((sum, tr) => sum + tr.total, 0);
    const activeFiles = fileTrackers.filter((tr) => !tr.done && tr.phase !== 'queued');
    const allVerifying = (
      (activeFiles.length > 0 && activeFiles.every((tr) => tr.phase === 'verifying')
        && (totalBytes === 0 || loadedBytes >= totalBytes))
      || (totalBytes > 0 && loadedBytes >= totalBytes && completed < batch.length)
    );
    if (allVerifying) {
      say(t('uploadingVerifying', idxShown, batch.length));
    } else if (totalBytes > 0) {
      const pct = Math.min(99, Math.round((loadedBytes / totalBytes) * 100));
      say(t('uploadingProgress', idxShown, batch.length, pct, megabytes(loadedBytes), megabytes(totalBytes)));
    } else {
      say(t('uploading', idxShown, batch.length));
    }
  };

  const runSharedWait = (quota) => {
    if (sharedWaitPromise) return sharedWaitPromise;
    const task = (async () => {
      if (quota.kind === 'slot') {
        await syncStateFromServer();
        if (signal.aborted) return;
        if (countActiveSessionJobs() + inFlight >= maxActive) {
          await waitForActiveSlot(maxActive, () => inFlight, signal, {
            onWait: () => say(t('uploadWaitingSlot', completed, batch.length)),
            pollMs,
            hasWork: () => queue.length > 0,
          });
        } else {
          await waitWithCountdown(quota.retryAfter, signal, {
            onTick: () => say(t('uploadWaitingSlot', completed, batch.length)),
            tickMs,
          });
        }
        return;
      }
      const msgKey = quota.kind === 'rate_limit' ? 'uploadRateLimitWait' : 'uploadBusyWait';
      await waitWithCountdown(quota.retryAfter, signal, {
        onTick: (rem) => say(t(msgKey, rem, Math.max(1, batch.length - completed))),
        tickMs,
      });
    })().finally(() => {
      sharedWaitPromise = null;
    });
    sharedWaitPromise = task;
    return task;
  };

  const runWorker = async () => {
    while (!fatalAborted && !signal.aborted) {
      if (sharedWaitPromise) {
        await sharedWaitPromise;
        continue;
      }
      if (!queue.length) return;
      if (state.hosted && (countActiveSessionJobs() + inFlight) >= maxActive) {
        const ok = await waitForActiveSlot(maxActive, () => inFlight, signal, {
          onWait: () => say(t('uploadWaitingSlot', completed, batch.length)),
          pollMs,
          hasWork: () => queue.length > 0,
        });
        if (!ok) return;
        continue;
      }
      if (!queue.length) return;
      if (state.hosted && (countActiveSessionJobs() + inFlight) >= maxActive) {
        continue;
      }
      const entry = queue.shift();
      if (!queue.length) {
        for (const notify of [...stateChangeWaiters]) {
          try { notify(); } catch { /* ignore waiter error */ }
        }
      }
      const { item, idx } = entry;
      const tr = trackers[idx];
      const beforeIds = new Set((state.jobs || []).map((j) => j.id));
      inFlight += 1;
      let created = null;
      let deferQuota = null;
      let recoveredJob = null;
      let workerErr = null;
      try {
        if (item.type === 'url') {
          tr.phase = 'submitting';
          renderUploadProgress();
          created = await api('POST', '/api/jobs/url', JSON.stringify({
            url: item.url,
            kind,
            purposes: chosen,
            title: item.title.trim() || item.stem,
            byline,
            out_dir: out,
          }), { 'Content-Type': 'application/json' }, { context: 'upload' });
        } else {
          tr.phase = 'uploading';
          renderUploadProgress();
          created = await uploadFileWithProgress('/api/jobs', item.file, {
            'Content-Type': 'application/octet-stream',
            'X-File-Name': encodeURIComponent(item.path),
            'X-Kind': kind,
            'X-Purposes': purposes,
            'X-Title': encodeURIComponent(item.title.trim() || item.stem),
            'X-Byline': encodeURIComponent(byline),
            'X-Out-Dir': encodeURIComponent(out),
          }, (ev) => {
            tr.loaded = ev.loaded;
            if (ev.total > 0) tr.total = ev.total;
            tr.phase = ev.phase;
            if (!fatalAborted && !signal.aborted && !sharedWaitPromise) renderUploadProgress();
          }, { signal, ...uploadOpts });
        }
      } catch (err) {
        workerErr = err;
      } finally {
        inFlight -= 1;
      }

      if (workerErr) {
        if (signal.aborted || workerErr?.cancelled) return;
        deferQuota = classifyQuotaWait(workerErr);
        if (deferQuota) {
          tr.phase = 'queued';
          tr.loaded = 0;
          queue.unshift(entry);
          await runSharedWait(deferQuota);
          continue;
        }
        if (workerErr?.uncertain) {
          recoveredJob = await reconcileUncertainUpload(item, beforeIds);
          if (recoveredJob) {
            created = recoveredJob;
            recoveredNote = true;
          } else {
            fatalAborted = true;
            if (!firstError) firstError = workerErr;
            signal.abort();
            return;
          }
        } else {
          fatalAborted = true;
          if (!firstError) firstError = workerErr;
          signal.abort();
          return;
        }
      }

      if (created && created.id) {
        submittedIds.push(created.id);
        const hasJob = (state.jobs || []).some((j) => j.id === created.id);
        if (!hasJob && activeEventSource?.readyState !== 1) {
          void syncStateFromServer();
        }
      }
      tr.done = true;
      tr.loaded = tr.total;
      completed += 1;
      pending = pending.filter((p) => p !== item);
      renderPending();
      if (!fatalAborted && !signal.aborted && !sharedWaitPromise && completed < batch.length) {
        renderUploadProgress();
      }
    }
  };

  const concurrency = hasFiles && batch.length > 1 ? Math.min(2, maxActive) : 1;
  await Promise.all(Array.from({ length: concurrency }, () => runWorker()));
  if (submittedIds.some((id) => !(state.jobs || []).some((j) => j.id === id))) {
    await syncStateFromServer();
  }
  if (firstError) throw firstError;
  if (signal.aborted) {
    say(pending.length ? t('uploadCancelledRemaining', pending.length) : t('uploadCancelled'));
    return;
  }
  if (recoveredNote) {
    say(t('uploadRecoveredAfterDrop'));
    return;
  }
  say('');
}

$('start').addEventListener('click', async () => {
  await waitForSessionReady();
  if (urlDownloadsAllowed() && $('url').value.trim()) {
    const ok = await addUrl();
    if (!ok) return;
  }
  if (!pending.length) return;
  const kind = kindInputs.find((input) => input.checked).value;
  const chosen = chosenPurposes();
  const purposes = chosen.join(',');
  const byline = chosen.includes('read') || chosen.includes('edit') ? $('byline').value.trim() : '';
  const out = state.hosted ? '' : $('out').value.trim();
  if (!state.hosted) store.set('out', out);
  store.set('byline', $('byline').value.trim());
  const signal = createCancelSignal();
  activeUploadCancel = signal;
  uploading = true;
  renderAddUrl();
  renderPending();
  const batch = [...pending];
  try {
    await runUploadBatch(batch, { kind, chosen, purposes, byline, out, signal });
  } catch (err) {
    say(err.message, true);
  } finally {
    activeUploadCancel = null;
    uploading = false;
    renderAddUrl();
    renderPending();
  }
});

applyTheme(themePref);
initFeedback(state);
render();
setInterval(tick, 250);

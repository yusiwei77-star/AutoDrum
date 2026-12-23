'use strict';

(function initAutoDrumErrors(root) {
  const CJK_RE = /[\u4e00-\u9fff]/;
  const RAW_TECH_RE = /(\[SSL:|_ssl\.c|\[(?:Win)?Error\s+\d+\]|\[Errno\s+\d+\]|Traceback|TypeError:|NetworkError|Failed to fetch|Load failed|\b[A-Za-z]+Error:)/i;
  const SSL_LINE_RE = /\s*\(_ssl\.c:\d+\)/g;

  const CONTEXT_LABELS = {
    zh: {
      contrib: '上传贡献包失败',
      engrave: '生成乐谱失败',
      video: '生成动态鼓谱失败',
      draft: '保存修订失败',
      resolve: '解析链接失败',
      upload: '提交任务失败',
      load: '加载修订页失败',
      reveal: '打开文件夹失败',
      remove: '移除记录失败',
      clear: '清空历史失败',
      warmup: '模型加载失败',
      job: '处理失败',
      AudioPrep: '音频预处理失败',
      BarDecoder: '拍号与小节识别失败',
      DrumUNet: '鼓点识别失败',
      RhythmQuant: '节奏量化失败',
      ScoreCraft: '制谱排版失败',
    },
    en: {
      contrib: 'Contribution upload failed',
      engrave: 'Score export failed',
      video: 'Dynamic video export failed',
      draft: 'Failed to save revision',
      resolve: 'Could not check link',
      upload: 'Submission failed',
      load: 'Failed to load revision',
      reveal: 'Could not open folder',
      remove: 'Failed to remove entry',
      clear: 'Failed to clear history',
      warmup: 'Failed to load models',
      job: 'Processing failed',
      AudioPrep: 'Audio preparation failed',
      BarDecoder: 'Bar detection failed',
      DrumUNet: 'Drum transcription failed',
      RhythmQuant: 'Rhythm quantization failed',
      ScoreCraft: 'Score engraving failed',
    },
  };

  function cleanRawText(input) {
    let text = '';
    if (input instanceof Error) {
      text = input.message || input.name || '';
    } else if (input !== null && input !== undefined) {
      text = String(input);
    }
    return text.replace(SSL_LINE_RE, '').replace(/\s+/g, ' ').trim();
  }

  function contextPrefix(lang, context) {
    const table = CONTEXT_LABELS[lang] || CONTEXT_LABELS.en;
    return context && table[context] ? table[context] : '';
  }

  function withContext(lang, context, zhMsg, enMsg) {
    const body = lang === 'zh' ? zhMsg : enMsg;
    if (!context) return body;
    const prefix = contextPrefix(lang, context);
    if (!prefix) return body;
    if (lang === 'zh') {
      return body.startsWith(prefix) || body.startsWith('贡献') || body.startsWith('生成乐谱')
        ? body
        : `${prefix}：${body}`;
    }
    return body.toLowerCase().startsWith(prefix.toLowerCase()) ? body : `${prefix}: ${body}`;
  }

  function statusReason(lang, status, context) {
    const isContrib = context === 'contrib';
    if (status === 400) {
      return lang === 'zh'
        ? '请求参数有误或输入内容不受支持（HTTP 400），请检查后重试'
        : 'Invalid request or unsupported input (HTTP 400)';
    }
    if (status === 403) {
      return lang === 'zh'
        ? '页面会话已过期或权限不足（HTTP 403），请刷新页面后重试'
        : 'Session expired or access denied (HTTP 403); reload the page and try again';
    }
    if (status === 404) {
      return lang === 'zh'
        ? '请求的资源或任务不存在，可能已被清理或已过期（HTTP 404）'
        : 'Requested resource or job was not found or has expired (HTTP 404)';
    }
    if (status === 413) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包体积超过服务器接收上限（HTTP 413）'
          : 'Contribution package exceeds server size limit (HTTP 413)')
        : (lang === 'zh'
          ? '文件过大，超过服务器允许的上传上限（HTTP 413）'
          : 'File is too large for server upload limits (HTTP 413)');
    }
    if (status === 429) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包上传过于频繁（HTTP 429），请稍等几分钟后再试'
          : 'Too many contribution uploads (HTTP 429); wait a few minutes and try again')
        : (lang === 'zh'
          ? '请求过于频繁，触发了速率限制（HTTP 429），请稍后再试'
          : 'Too many requests (HTTP 429); please wait a moment and try again');
    }
    if (status === 502 || status === 503 || status === 504) {
      return isContrib
        ? (lang === 'zh'
          ? `贡献接收服务暂时不可用或网络网关异常（HTTP ${status}），本地乐谱仍可正常保存`
          : `Contribution server or gateway temporarily unavailable (HTTP ${status})`)
        : (lang === 'zh'
          ? `服务器或上游服务暂时不可用（HTTP ${status}），请稍后重试`
          : `Server or upstream gateway temporarily unavailable (HTTP ${status})`);
    }
    if (status >= 500) {
      return isContrib
        ? (lang === 'zh'
          ? `贡献接收服务器内部处理出错（HTTP ${status}），本地乐谱导出不受影响`
          : `Contribution server encountered an error (HTTP ${status})`)
        : (lang === 'zh'
          ? `服务器内部处理出错（HTTP ${status}），请稍后重试`
          : `Server encountered an internal error (HTTP ${status})`);
    }
    return '';
  }

  function formatError(rawInput, opts = {}) {
    const lang = opts.lang === 'en' ? 'en' : 'zh';
    const status = Number(opts.status) || 0;
    const context = opts.context || '';
    const cleaned = cleanRawText(rawInput);

    if (!cleaned) {
      const fromStatus = statusReason(lang, status, context);
      if (fromStatus) return fromStatus;
      return withContext(
        lang,
        context,
        '发生未知错误，请稍后重试',
        'An unexpected error occurred; please try again',
      );
    }

    const lower = cleaned.toLowerCase();
    const hasCleanZh = lang === 'zh' && CJK_RE.test(cleaned) && !RAW_TECH_RE.test(cleaned);
    const isContrib = context === 'contrib' || lower.includes('contribution');

    // 0. Outer wrapper prefixes unwrap first so inner TLS/network/DNS details preserve outer framing
    const modelsMatch = cleaned.match(/^models failed to load:\s*(.+)$/i);
    if (modelsMatch) {
      const inner = formatError(modelsMatch[1], { lang, context: '' });
      return lang === 'zh'
        ? `依赖模型加载失败，原因：${inner}`
        : `Models failed to load: ${inner}`;
    }

    const msRenderMatch = cleaned.match(/^MuseScore rendering failed:\s*(.+)$/i);
    if (msRenderMatch) {
      let detail = msRenderMatch[1];
      const keptXml = /musicxml was kept instead/i.test(detail);
      detail = detail.replace(/;\s*the MusicXML was kept instead\.?$/i, '').trim();
      const inner = formatError(detail, { lang, context: '' });
      return lang === 'zh'
        ? `MuseScore 排版渲染失败（${inner}）${keptXml ? '；已为你保留 MusicXML 文件' : ''}`
        : `MuseScore rendering failed (${inner})${keptXml ? '; kept the MusicXML file instead' : ''}`;
    }

    const msPreviewMatch = cleaned.match(/^MuseScore preview unavailable:\s*(.+)$/i);
    if (msPreviewMatch) {
      const inner = formatError(msPreviewMatch[1], { lang, context: '' });
      return lang === 'zh'
        ? `乐谱预览生成失败：MuseScore 渲染异常（${inner}）`
        : `Score preview unavailable: MuseScore render error (${inner})`;
    }

    // 1. Browser-level fetch / offline network failures
    if (
      /^(typeerror:\s*)?(failed to fetch|load failed|networkerror|fetch failed|the internet connection appears to be offline)/i.test(cleaned)
      || lower.includes('failed to fetch')
      || lower.includes('networkerror when attempting')
    ) {
      return withContext(
        lang,
        context,
        '无法连接到 AutoDrum 服务（服务可能已停止/正在重启，或当前网络/代理已断开）',
        'Could not reach AutoDrum server (the server may be restarting/stopped, or your network/proxy is offline)',
      );
    }

    if (lower.includes('aborterror') || lower === 'the user aborted a request.' || lower.includes('signal is aborted')) {
      return withContext(
        lang,
        context,
        '请求已取消或等待响应超时，请重试',
        'Request was cancelled or timed out; please try again',
      );
    }

    // 2. TLS certificate & transport / proxy drops
    if (
      lower.includes('certificate_verify_failed')
      || lower.includes('certificate verify failed')
      || lower.includes('tls certificate verification failed')
      || lower.includes('self signed certificate')
    ) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包上传失败：HTTPS 证书校验未通过（请检查系统时间或本地代理根证书设置）'
          : 'Contribution upload failed: HTTPS certificate verification failed (check system clock or proxy certificate)')
        : (lang === 'zh'
          ? 'HTTPS 证书校验未通过，请检查网络代理证书或系统时间'
          : 'HTTPS certificate verification failed; check your proxy certificate or system clock');
    }

    if (
      lower.includes('unexpected_eof')
      || lower.includes('eof occurred in violation of protocol')
      || lower.includes('tls connection was closed unexpectedly')
      || lower.includes('sslzero')
      || lower.includes('remotedisconnected')
      || lower.includes('remote end closed')
    ) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包上传失败：TLS 安全连接在传输途中意外中断（通常是网络波动或代理临时断开，本地乐谱导出不受影响，可稍后重试）'
          : 'Contribution upload failed: TLS connection dropped unexpectedly mid-transfer (usually a transient network or proxy hiccup; local score export is unaffected)')
        : (lang === 'zh'
          ? 'TLS 安全连接在传输途中意外中断，通常是网络波动或代理断开所致，请重试'
          : 'TLS connection closed unexpectedly mid-transfer; check your network or proxy and try again');
    }

    if (
      lower.includes('connection was reset')
      || lower.includes('connection was aborted')
      || lower.includes('connectionreseterror')
      || lower.includes('connectionabortederror')
      || lower.includes('errno 10053')
      || lower.includes('errno 10054')
      || lower.includes('winerror 10053')
      || lower.includes('winerror 10054')
      || lower.includes('software in your host machine')
      || lower.includes('你的主机中的软件中止')
      || lower.includes('远程主机强迫关闭')
      || lower.includes('broken pipe')
      || lower.includes('brokenpipeerror')
    ) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包上传失败：网络连接在传输途中被本地/代理或远端中断（请检查网络/代理稳定性后重试）'
          : 'Contribution upload failed: connection was reset or aborted by the network or proxy (please retry)')
        : (lang === 'zh'
          ? '网络连接被重置或中断，请检查网络或代理后重试'
          : 'Network connection was reset or interrupted; check your network/proxy and try again');
    }

    if (
      !lower.includes('audio decode timed out')
      && (lower.includes('timed out') || lower.includes('timeouterror') || /\btimeout\b/.test(lower))
    ) {
      return isContrib
        ? (lang === 'zh'
          ? '贡献包上传超时：连接贡献服务器时间过长（请检查联网与代理状态后重试）'
          : 'Contribution upload timed out while reaching the server (check network/proxy and retry)')
        : (lang === 'zh'
          ? '网络请求超时：对方服务响应过慢或无法连通，请检查网络或代理'
          : 'Request timed out: server took too long to respond or is unreachable');
    }

    if (lower.includes('could not resolve contribution server hostname')) {
      return lang === 'zh'
        ? '贡献包上传失败：无法解析贡献服务器域名（请检查当前是否联网或 DNS/代理设置）'
        : 'Contribution upload failed: could not resolve server hostname (check internet or DNS)';
    }

    const hostMatch = cleaned.match(/could not resolve host:\s*([^\s]+)/i);
    if (hostMatch) {
      const host = hostMatch[1];
      return lang === 'zh'
        ? `无法解析域名 ${host}，请检查链接拼写、DNS 或代理设置`
        : `Could not resolve host ${host}; check the URL, DNS, or proxy settings`;
    }

    if (
      lower.includes('nodename nor servname')
      || lower.includes('name or service not known')
      || lower.includes('getaddrinfo failed')
    ) {
      return withContext(
        lang,
        context,
        '域名解析失败，请检查网络连接、DNS 或代理设置',
        'DNS hostname lookup failed; check internet connection or proxy settings',
      );
    }

    if (lower.includes('connection refused') || lower.includes('errno 61') || lower.includes('errno 111')) {
      return withContext(
        lang,
        context,
        '连接被拒绝，目标服务或本地代理未启动或端口不可达',
        'Connection refused; target service or local proxy is not running or unreachable',
      );
    }

    if (lower.includes('could not reach this url') || lower.includes('could not reach url')) {
      return lang === 'zh'
        ? '无法访问该链接，请检查网络连接、代理设置或确认网址是否有效'
        : 'Could not reach this URL; check network/proxy settings or verify the link';
    }

    // 3. Contribution-specific errors
    if (lower.includes('offline mode') || lower.includes('disabled in offline')) {
      return lang === 'zh'
        ? '当前为离线模式，已禁用贡献包上传（本地乐谱仍已正常保存）'
        : 'Contribution upload is disabled in offline mode (local score export still works)';
    }

    if (lower.includes('too many uploads')) {
      return lang === 'zh'
        ? '贡献包上传过于频繁，已触发限流，请稍等几分钟后再试'
        : 'Too many contribution uploads recently; wait a few minutes and try again';
    }

    if (lower.includes('invalid response from contribution server') || lower.includes('did not confirm receipt')) {
      return lang === 'zh'
        ? '贡献包上传失败：服务器返回了异常响应（可能正在维护或被代理拦截），本地乐谱仍已导出'
        : 'Contribution upload failed: unexpected response from contribution server (maintenance or proxy interception)';
    }

    const contribHttpMatch = cleaned.match(/contribution upload failed\s*\(HTTP\s*(\d+)\)/i);
    if (contribHttpMatch) {
      const code = Number(contribHttpMatch[1]);
      return statusReason(lang, code, 'contrib') || cleaned;
    }

    // 4. Session, auth, and hosted quota errors
    if (lower.includes('host not allowed')) {
      return lang === 'zh'
        ? '请求 Host 不在服务允许列表中，已被安全策略拒绝'
        : 'Request host header is not in the server allowed-hosts list';
    }

    if (lower.includes('folder picker is disabled in hosted mode') || lower.includes('local file reveal is disabled in hosted mode')) {
      return lang === 'zh'
        ? '在线试用环境无法直接打开本机文件夹，请使用下载按钮保存结果'
        : 'Hosted demo cannot open local folders; use the Download button instead';
    }

    if (lower.includes('batch layout approval is disabled in hosted mode')) {
      return lang === 'zh'
        ? '在线试用环境不支持批量排版确认'
        : 'Batch layout approval is disabled in hosted mode';
    }

    if (
      lower.includes('reload the page')
      || lower.includes('page is out of date')
      || lower.includes('session expired')
      || (!hasCleanZh && status === 403 && !lower.includes('not a result file'))
    ) {
      return lang === 'zh'
        ? '页面会话已失效（服务端可能已重启或页面停留过久），请刷新页面后重试'
        : 'Session expired (the server may have restarted or this tab timed out); reload the page';
    }

    if (lower.includes('server is busy')) {
      return lang === 'zh'
        ? '服务器当前排队任务已满，请等约 1 分钟后再提交'
        : 'Server queue is full right now; please try again in a minute';
    }

    const activeJobsMatch = cleaned.match(/too many active jobs.*max\s*(\d+)/i);
    if (activeJobsMatch) {
      const maxJobs = activeJobsMatch[1];
      return lang === 'zh'
        ? `当前会话同时进行的任务已达上限（最多 ${maxJobs} 个），请等现有任务完成后再添加`
        : `Active job limit reached for this session (max ${maxJobs}); wait for one to finish`;
    }

    if (lower.includes('upload rate limit exceeded')) {
      return lang === 'zh'
        ? '提交任务过于频繁（触发速率限制），请稍等几分钟后再试'
        : 'Submission rate limit reached; wait a few minutes and try again';
    }

    if (lower.includes('too many score renders')) {
      return lang === 'zh'
        ? '乐谱重排请求过于频繁，请稍等几秒再继续编辑'
        : 'Too many score renders in a short window; wait a few seconds';
    }

    if (lower.includes('too many video exports')) {
      return lang === 'zh'
        ? '动态鼓谱视频导出过于频繁，请稍等几分钟后再试'
        : 'Too many video exports recently; wait a few minutes and try again';
    }

    if (lower.includes('no source video available')) {
      return lang === 'zh'
        ? '当前曲目没有可用的原视频，请改选“全谱面动态鼓谱”或重新上传视频文件'
        : 'No source video is available for this track; use Full-score video or upload a video file';
    }

    if (lower.includes('ffmpeg is required')) {
      return lang === 'zh'
        ? '未检测到 ffmpeg，无法合成动态鼓谱视频'
        : 'ffmpeg is required to export dynamic score videos';
    }

    if (lower.includes('revision session not available')) {
      return lang === 'zh'
        ? '修订会话不存在或已过期（公开试用结果保留 1 小时，服务器重启后也会清理）'
        : 'Revision session is unavailable or expired (hosted results are kept for 1 hour)';
    }

    if (lower.includes('job results not available') || lower.includes('no result files available') || lower === 'file not found') {
      return lang === 'zh'
        ? '结果文件不存在或已过期清理'
        : 'Result files are missing or have expired';
    }

    if (lower.includes('audio track not cached')) {
      return lang === 'zh'
        ? '未找到该音轨的缓存文件，无法播放'
        : 'Audio track is not cached, so playback is unavailable';
    }

    if (
      lower.includes('only waiting songs can be removed')
      || lower.includes('running songs cannot be removed')
      || lower.includes('cannot remove a running')
    ) {
      return lang === 'zh'
        ? '该歌曲正在下载或处理中，请等待完成后再移除'
        : 'Cannot remove a song while it is downloading or running';
    }

    // 5. File / audio / URL validation errors
    const sizeMatch = cleaned.match(/file (?:is )?too large\s*\(max(?:imum is)?\s*([\d.]+)\s*MB\)/i);
    if (sizeMatch || (!hasCleanZh && status === 413)) {
      const limit = sizeMatch ? `${sizeMatch[1]} MB` : '';
      return lang === 'zh'
        ? `音频文件过大${limit ? `（当前上限 ${limit}）` : ''}，建议转为压缩 MP3 或裁短后重试`
        : `File is too large${limit ? ` (max ${limit})` : ''}; convert to MP3 or trim the track and retry`;
    }

    const durSecMatch = cleaned.match(/audio too long\s*\((\d+)s;\s*max\s*(\d+)s\)/i);
    if (durSecMatch) {
      const actualMin = (Number(durSecMatch[1]) / 60).toFixed(1);
      const maxMin = Math.round(Number(durSecMatch[2]) / 60);
      return lang === 'zh'
        ? `音频时长超出限制（约 ${actualMin} 分钟，单曲上限 ${maxMin} 分钟），建议截取片段后重试`
        : `Audio is too long (${actualMin} min; max ${maxMin} min); trim to a shorter clip and retry`;
    }

    const durMinMatch = cleaned.match(/audio is too long\s*\(([\d.]+)\s*min\);\s*maximum is\s*([\d.]+)\s*min/i);
    if (durMinMatch) {
      return lang === 'zh'
        ? `链接音频过长（${durMinMatch[1]} 分钟，上限 ${durMinMatch[2]} 分钟），暂不支持超长音频`
        : `Audio is too long (${durMinMatch[1]} min; max ${durMinMatch[2]} min)`;
    }

    const durMaxMatch = cleaned.match(/audio too long\s*\(max\s*(\d+)s\)/i);
    if (durMaxMatch) {
      const maxMin = Math.round(Number(durMaxMatch[1]) / 60);
      return lang === 'zh'
        ? `音频时长超出限制（单曲上限 ${maxMin} 分钟），建议截取片段后重试`
        : `Audio is too long (max ${maxMin} min); trim to a shorter clip and retry`;
    }

    if (lower.includes('could not read audio duration')) {
      return lang === 'zh'
        ? '无法识别音频时长或编码，文件可能已损坏或格式不支持，请更换有效音频/视频文件'
        : 'Could not read audio duration or codec; the file may be corrupt or unsupported';
    }

    if (lower.includes('audio decode timed out')) {
      return lang === 'zh'
        ? '音频解码超时，文件可能已损坏或编码异常，建议转为标准 MP3 / WAV 后重试'
        : 'Audio decoding timed out; the file may be corrupt or use an unusual codec. Try converting to MP3/WAV.';
    }

    if (
      lower.includes('ffmpeg produced zero audio samples')
      || lower.includes('does not contain any stream')
    ) {
      return lang === 'zh'
        ? '文件中未检测到有效音轨（或音频为空），请确认上传包含声音的音频/视频文件'
        : 'No playable audio stream found in this file; upload an audio or video file with sound';
    }

    if (lower.includes('decoded audio truncated')) {
      return lang === 'zh'
        ? '音频文件不完整或中途损坏，解码在结束前中断，请重新导出标准 MP3 / WAV 后重试'
        : 'Audio file appears incomplete or corrupted mid-stream; re-export as MP3/WAV and retry';
    }

    if (
      lower.includes('audio decode failed')
      || (lower.includes("command '") && lower.includes('pcm_f32le'))
    ) {
      return lang === 'zh'
        ? '音频解码失败，文件可能已损坏、受加密/DRM 保护或编码不受支持，建议转为标准 MP3 / WAV / MP4 后重试'
        : 'Could not decode this audio file (it may be corrupt, DRM-protected, or use an unsupported codec); convert to standard MP3/WAV/MP4 and retry';
    }

    if (lower.includes('upload was cut off')) {
      return lang === 'zh'
        ? '文件上传在完成前被中断（网络不稳定或页面切换），请重新提交'
        : 'Upload was interrupted before completion; check your connection and try again';
    }

    if (lower.includes('youtube blocked automated access') || lower.includes("confirm you're not a bot")) {
      return lang === 'zh'
        ? 'YouTube 触发了人机验证拦截了自动下载；建议改用 B站链接、更新 yt-dlp，或下载到本地后直接上传文件'
        : 'YouTube blocked automated download ("not a bot" check); try a Bilibili link, update yt-dlp, or upload a local file';
    }

    if (lower.includes('unavailable or private')) {
      return lang === 'zh'
        ? '该视频已被删除、设为私密或仅限会员观看，无法读取音频'
        : 'This video is private, removed, or unavailable';
    }

    if (lower.includes('region-restricted')) {
      return lang === 'zh'
        ? '该视频存在地区访问限制，当前服务器网络环境无法访问'
        : 'This video is region-restricted from the server network';
    }

    if (lower.includes('not a playlist')) {
      return lang === 'zh'
        ? '暂不支持播放列表或合集链接，请粘贴单曲视频链接'
        : 'Playlists are not supported; please paste a single song or video link';
    }

    if (lower.includes('live streams are not supported')) {
      return lang === 'zh'
        ? '不支持直播间链接，请使用已录制的单曲或视频链接'
        : 'Live streams are not supported; use a recorded video link';
    }

    if (lower.includes('local or private network urls are not allowed')) {
      return lang === 'zh'
        ? '出于安全限制，不允许抓取本机或内网地址链接'
        : 'Local or private network URLs are blocked for security';
    }

    if (
      lower.includes('please enter a url')
      || lower.includes('only http:// and https://')
      || lower.includes('valid http:// or https://')
      || lower.includes('invalid characters')
      || lower.includes('invalid url hostname')
    ) {
      return lang === 'zh'
        ? '链接格式不正确，请输入完整有效的 http:// 或 https:// 网址'
        : 'Invalid link format; enter a valid http:// or https:// URL';
    }

    if (lower.includes('does not point to a supported audio file') || lower.includes('this url is not supported')) {
      return lang === 'zh'
        ? '该链接暂不支持或不是受支持的音频资源，目前支持 B站、YouTube 或音频直链'
        : 'This URL or media format is not supported (supports Bilibili, YouTube, or direct audio links)';
    }

    const notFoundUrl = cleaned.match(/audio url not found\s*\(HTTP\s*(\d+)\)/i);
    if (notFoundUrl) {
      return lang === 'zh'
        ? `音频链接访问失败（HTTP ${notFoundUrl[1]}），资源可能已被删除或已失效`
        : `Audio URL not found (HTTP ${notFoundUrl[1]}); link may have expired or been removed`;
    }

    if (
      lower.includes('downloaded audio file is empty')
      || lower.includes('audio download produced no file')
      || lower.includes('could not download audio from url')
      || lower.includes('could not read media info')
      || lower.includes('could not parse media metadata')
    ) {
      return lang === 'zh'
        ? '无法从该链接提取音频（对方站点可能需要登录、限流或页面改版），建议改传本地音频文件'
        : 'Could not extract audio from this link (site may require login or rate-limit requests); try uploading a local file';
    }

    if (lower.includes('out of memory')) {
      return lang === 'zh'
        ? 'GPU 或系统内存不足（可能是音频过长或显卡显存被占用），请稍后重试或裁短音频'
        : 'Out of GPU or system memory (track may be too long or memory busy); try again shortly or trim the audio';
    }

    if (lower.includes('choose at least one export purpose')) {
      return lang === 'zh'
        ? '请至少选择一种乐谱用途后再导出'
        : 'Choose at least one score output before exporting';
    }

    // 7. Already-localized Chinese message without raw technical markers passes through cleanly
    if (hasCleanZh) {
      return cleaned;
    }

    // 8. Generic HTTP status wording from fetch/backend without specific text
    if (
      status > 0
      && (
        /^(bad request|forbidden|not found|payload too large|too many requests|internal server error|bad gateway|service unavailable|gateway timeout|http \d+)$/i.test(cleaned)
      )
    ) {
      return statusReason(lang, status, context) || cleaned;
    }

    const httpCodeMatch = cleaned.match(/HTTP error\s*(\d+)(?::\s*(.+))?/i);
    if (httpCodeMatch) {
      const code = Number(httpCodeMatch[1]);
      const extra = httpCodeMatch[2] ? ` (${httpCodeMatch[2].trim()})` : '';
      return lang === 'zh'
        ? `远端请求返回 HTTP ${code}${extra}，请检查链接权限或稍后重试`
        : `Remote server returned HTTP ${code}${extra}`;
    }

    // 8. Transparent fallback: preserve exact detail + attach context prefix
    if (status === 429 || status === 502 || status === 503 || status === 504) {
      const reason = statusReason(lang, status, context);
      return lang === 'zh' ? `${reason}（详情：${cleaned}）` : `${reason} (${cleaned})`;
    }
    return withContext(lang, context, cleaned, cleaned);
  }

  const exported = { formatError };
  if (root && typeof root === 'object') {
    root.AutoDrumErrors = exported;
  }
  if (typeof window !== 'undefined' && window !== root) {
    window.AutoDrumErrors = exported;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  }
}(typeof globalThis !== 'undefined' ? globalThis : this));

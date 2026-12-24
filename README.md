<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/icon-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="images/icon-light.svg">
    <img src="images/icon-light.svg" alt="" width="34" height="34" align="absmiddle">
  </picture>
  AutoDrum
</h1>

🌐 简体中文 | [English](README.en.md)

开源免费的本地**架子鼓自动扒谱**工具，将完整歌曲里的鼓自动转成可直接看谱的 PDF/PNG、可继续微调的 MuseScore/MusicXML 工程、对齐原曲速度的 MIDI 以及动态鼓谱视频 MP4。

全程在**本地运行**，**无需注册**、不上传文件、不限时长和曲数，支持通过网页链接下载音频。

📖 技术文档：<https://www.siweiyu.com/posts/drumunet/>

🚀 在线试用：<https://autodrum.siweiyu.com/>（免安装体验；共享算力，速度可能波动，仅支持上传音视频，输出结果 1 小时后自动清理）

## 扒谱示例

以下 5 首均为 AutoDrum 直接生成的原始鼓谱（未经人工修改），点击缩略图查看完整 PDF：

<table>
  <tr>
    <td align="center" valign="top" width="20%">
      <a href="examples/chen-xing.pdf">
        <img src="images/examples/chen-xing.png" width="180" alt="尘星 鼓谱"><br>
        <sub><b>尘星</b></sub>
      </a><br>
      <sub>独立摇滚 · ♩=78 · 2 页</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/stay-with-me.pdf">
        <img src="images/examples/stay-with-me.png" width="180" alt="真夜中のドア Stay With Me 鼓谱"><br>
        <sub><b>真夜中のドア Stay With Me</b></sub>
      </a><br>
      <sub>City Pop · ♩=108 · 3 页</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/guang-yin-de-gu-shi.pdf">
        <img src="images/examples/guang-yin-de-gu-shi.png" width="180" alt="光阴的故事 鼓谱"><br>
        <sub><b>光阴的故事</b></sub>
      </a><br>
      <sub>民谣摇滚 · ♩=69 · 2 页</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/man-in-the-mirror.pdf">
        <img src="images/examples/man-in-the-mirror.png" width="180" alt="Man in the Mirror 鼓谱"><br>
        <sub><b>Man in the Mirror</b></sub>
      </a><br>
      <sub>流行 · ♩=100 · 3 页</sub>
    </td>
    <td align="center" valign="top" width="20%">
      <a href="examples/the-ghost-thats-haunting-you.pdf">
        <img src="images/examples/the-ghost-thats-haunting-you.png" width="180" alt="The Ghost That's Haunting You 鼓谱"><br>
        <sub><b>The Ghost That's Haunting You</b></sub>
      </a><br>
      <sub>金属 · ♩=140 · 4 页</sub>
    </td>
  </tr>
</table>

## 能做什么，不能做什么

| 项目                                                      | 支持 | 项目                 | 支持 |
| --------------------------------------------------------- | :--: | -------------------- | :--: |
| 摇摆、复合拍、变速                                        |  ✓   | 变拍                 |  ✗   |
| 底鼓、军鼓、边击、高/中嗵鼓、落地嗵、开闭镲、吊镲、叮叮镲 |  ✓   | 踩镲踏板、牛铃、沙锤 |  ✗   |
| 装饰音（flam）                                            |  ✓   | 鬼音、重音           |  ✗   |

## 支持的输入

<table>
  <tr>
    <td align="center" valign="top" width="33%">
      <img src="images/io/input-audio.png" width="240" alt="音频输入"><br>
      <b>音频</b><br>
      <sub>MP3 · WAV · FLAC · M4A · AAC<br>OGG · Opus · AIFF · WMA · CAF</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="images/io/input-video.png" width="240" alt="视频输入"><br>
      <b>视频</b><br>
      <sub>MP4 · MOV · MKV · WebM</sub>
    </td>
    <td align="center" valign="top" width="33%">
      <img src="images/io/input-link.png" width="240" alt="链接输入"><br>
      <b>链接</b><br>
      <sub>B站 · YouTube</sub>
    </td>
  </tr>
</table>

## 输出

<table>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="images/io/output-score.png" width="190" alt="看谱输出"><br>
      <b>看谱</b><br>
      <sub>PDF · PNG</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="images/io/output-edit.png" width="190" alt="改谱输出"><br>
      <b>改谱</b><br>
      <sub>MuseScore · MusicXML</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="images/io/output-midi.png" width="190" alt="编曲输出"><br>
      <b>编曲</b><br>
      <sub>MIDI</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="images/io/output-json.png" width="190" alt="开发输出"><br>
      <b>开发</b><br>
      <sub>JSON</sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" colspan="2">
      <img src="images/io/output-video-full.png" width="290" alt="全谱面动态鼓谱"><br>
      <b>全谱面动态鼓谱</b><br>
      <sub>MP4</sub>
    </td>
    <td align="center" valign="top" colspan="2">
      <img src="images/io/output-video-strip.png" width="290" alt="视频 + 单行鼓谱"><br>
      <b>视频 + 单行鼓谱</b><br>
      <sub>MP4</sub>
    </td>
  </tr>
</table>

## 工作流程

![工作流程](images/flow.png)

## 速度参考

以一首约 4 分钟的歌曲为例（默认参数，模型已预热，输出 MusicXML + MIDI）：

| 硬件平台 | 完整歌曲 | 纯鼓轨 (`--drums-only`) |
| --- | --- | --- |
| NVIDIA RTX 5090 D v2 (CUDA) | 约 4.4 秒 | 约 0.9 秒 |
| NVIDIA RTX 4090 (CUDA) | 约 5.3 秒 | 约 1.5 秒 |
| Apple M4 10 核 GPU (MPS) | 约 1 分 51 秒 | 约 10 秒 |
| Intel Core Ultra 9 285K (24 核 CPU) | 约 2 分 52 秒 | 约 13 秒 |

- 完整歌曲的绝大部分耗时在 AudioPrep（准备音频）的鼓轨分离阶段，其余四个阶段在各平台上通常只需数秒；输入已是独立鼓轨时可用 `--drums-only` 跳过分轨。
- 若同时导出 PDF / PNG（`--pdf` 或网页版「看谱」），调用 MuseScore 4 排版渲染约另需 2–3 秒；首次启动另需数秒加载模型。

## 安装

### 首次使用

1. 安装 uv。

   macOS / Linux 打开「终端」，运行：

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Windows 打开 PowerShell，运行：

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. 关掉终端再重新打开，安装 AutoDrum：

   ```bash
   uv tool install --torch-backend=auto "autodrum[all] @ https://github.com/yusiwei77-star/AutoDrum/archive/refs/heads/main.zip"
   ```

   （`--torch-backend=auto` 会在检测到 NVIDIA 显卡时自动安装 CUDA 版 PyTorch，macOS 与无独显电脑自动选择对应版本。）

3. 下载用于扒谱的模型权重和便携版 MuseScore 4：
   ```bash
   autodrum --setup
   ```

装好后就可以使用下面的 `autodrum-web` 和 `autodrum` 命令。

### 更新

```bash
uv tool install --force --reinstall-package autodrum --torch-backend=auto "autodrum[all] @ https://github.com/yusiwei77-star/AutoDrum/archive/refs/heads/main.zip"
```

（只更新 AutoDrum 代码，已下载的模型权重、MuseScore 和 PyTorch 缓存会保留，无需重新运行 `autodrum --setup`。）

## 使用

### 网页（推荐）

```bash
autodrum-web
```

![AutoDrum 网页](images/web.png)

### 命令行

```bash
autodrum 歌曲.mp3
```

结果默认保存在 `autodrum_output` 文件夹里，包括 MusicXML 和 MIDI。常用选项：

| 选项           | 作用                                |
| -------------- | ----------------------------------- |
| `-o 文件夹`    | 保存到指定的文件夹                  |
| `--pdf`        | 另外生成 PDF、PNG 和 MuseScore 工程 |
| `--drums-only` | 输入已经是单独的鼓轨                |
| `--offline`    | 不联网，模型需要已经下载好          |

更多选项见 `autodrum --help`。

PDF、PNG 和 MuseScore 工程需要用 MuseScore 4 生成，若检测没装会自动下载。

## 修订鼓谱

如果自动扒谱结果有少量错漏，或想微调版面，可以在 `autodrum-web` 完成扒谱后点击结果中的 **「修订鼓谱」** 进入内置校对编辑器，边听边改并实时重排：

![AutoDrum 修订鼓谱](images/revise.png)

- **听音与跟谱**：支持 **原曲 / 纯鼓轨** 切换与 `0.5× / 0.75× / 1×` 倍速播放，播放时实时高亮当前拍位与对应鼓件；**双击谱面**可从该拍起播，也支持缩放与 **全览** 查看整曲排版。
- **修改音符**：支持 `16分 / 32分 / 三连 / 六连` 细分网格；点击选格或框选多音符后，可通过顶部鼓件栏增删鼓件、开关 **装饰音（Flam）** 或 **清空**，并支持 **撤销 / 重做**。
  - 常用快捷键：`Space` 播放/暂停，`← / →`（或 `,` / `.`）按网格步进，`Ctrl/Cmd + ← / →` 跳转相邻音符，`Shift + 单击 / ← / →` 多选与连选，`Alt/Option + ← / →` 按网格平移音符，`1–9 / 0` 切换鼓件，`F` 装饰音，`Delete` 清空，`Ctrl/Cmd + Z` 撤销。
- **调整排版与标题**：点击首页顶部虚线框修改**标题与署名**；点击每行右侧虚线数字框调整该行小节数（`Enter` 仅改本行，`Shift + Enter` 将后续行按每行 4 小节重排），或点击 **「恢复自动换行」** 还原默认断行。
- **重新导出**：改完后点击右上角 **「导出」**，可重新生成修订后的乐谱与 MIDI / JSON，或导出 **动态鼓谱视频（MP4）**——支持 **全谱面动态鼓谱** 与 **视频 + 单行鼓谱**（输入为视频文件或 B站 / YouTube 链接时可用），可选 **原曲 / 纯鼓轨** 及 `720p / 1080p`。

## 参与贡献

除了提交代码（Pull Request）或反馈问题（Issue），你也可以在修订鼓谱导出时分享**人工修订后的鼓谱**，帮助 AutoDrum 的识别模型变得更准：

在「修订鼓谱」界面改完谱面后，点击右上角 **「导出」**，勾选 **「同时上传贡献包以改进 AutoDrum（需联网）」**（如已逐小节校对完成，可一并勾选 **「我确定所有小节均修订无误」**），如需署名可填写你的 **昵称或 GitHub 账号**，点击 **「开始导出」** 即可在导出本地乐谱的同时一键上传贡献包。

<img src="images/export.png" width="480" alt="AutoDrum 导出与上传贡献包">

说明：

- 上传的贡献包**仅包含纯鼓轨与修订后的鼓谱数据**，直接上传至 AutoDrum 私有存储，**仅用于改进模型，绝不公开分发原曲或个人数据**，仅开源训练后的模型权重；未勾选上传时全程仅在本地运行。
- 署名项填写的 **昵称或 GitHub 账号**（可选，未填则默认匿名）在修正谱**经核验并纳入模型训练**后，会随对应版本更新列入项目的**校谱贡献者致谢名单与发布说明**中。

## 许可证

MIT
